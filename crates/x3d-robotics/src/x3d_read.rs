//! X3D → robot model: read back the semantic metadata [`crate::x3d`] writes
//! (schema [`crate::x3d::SCHEMA`]), so an `.x3d` file alone is a complete robot
//! description. Only the `org.x3d.robotics.*` MetadataSets are consulted; the
//! rendering nodes around them may be restyled, re-lit or re-tessellated freely.

use std::collections::BTreeMap;

use glam::{Quat, Vec3, Vec4};
use roxmltree::{Document, Node};

use crate::{
    error::{BridgeError, Result},
    model::{
        Collision, Geometry, InertiaTensor, Inertial, Joint, JointDynamics, JointKind, JointLimit, Link, Mimic,
        RobotModel, SafetyController, Transform3, UrdfMaterial, Visual,
    },
};

impl RobotModel {
    /// Rebuild a robot from X3D written by [`RobotModel::to_x3d`]. The result is
    /// validated exactly as a parsed URDF is.
    pub fn from_x3d(xml: &str) -> Result<Self> {
        let document = Document::parse(xml)?;
        let robot = sets(&document, "org.x3d.robotics.robot")
            .next()
            .ok_or_else(|| BridgeError::model("/X3D", "no org.x3d.robotics.robot MetadataSet"))?;
        let schema = string(robot, "robot.schema").unwrap_or_default();
        if schema != crate::x3d::SCHEMA {
            return Err(BridgeError::model("/X3D", format!("robot schema `{schema}` is not {}", crate::x3d::SCHEMA)));
        }
        let name = string(robot, "robot.name").unwrap_or_else(|| "robot".into());
        let extensions = strings(robot, "urdf.extensions");

        let mut links = BTreeMap::new();
        for set in sets(&document, "org.x3d.robotics.link") {
            let link_name = required_string(set, "urdf.link_name")?;
            let path = format!("/X3D/link[{link_name}]");
            let inertial = child_set(set, "urdf.inertial")
                .map(|i| -> Result<Inertial> {
                    let t = doubles(i, "inertia", &path)?;
                    let [ixx, ixy, ixz, iyy, iyz, izz] =
                        <[f64; 6]>::try_from(t).map_err(|_| BridgeError::model(&path, "inertia needs six values"))?;
                    Ok(Inertial {
                        mass: one_double(i, "mass", &path)?,
                        origin: transform(i, "origin", &path)?,
                        inertia: InertiaTensor { ixx, ixy, ixz, iyy, iyz, izz },
                    })
                })
                .transpose()?;
            // Visuals and collisions belong to the nearest enclosing link Transform.
            let owner = set.parent().filter(|n| n.has_tag_name("Transform"));
            let mut visuals = Vec::new();
            let mut collisions = Vec::new();
            for part in sets(&document, "org.x3d.robotics.visual").chain(sets(&document, "org.x3d.robotics.collision"))
            {
                if owning_link(part) != owner {
                    continue;
                }
                let origin = transform(part, "urdf.origin", &path)?;
                let geometry = geometry(part, &path)?;
                let part_name = string(part, "urdf.name");
                if part.attribute("name") == Some("org.x3d.robotics.visual") {
                    let material = child_set(part, "urdf.material")
                        .map(|m| -> Result<UrdfMaterial> {
                            Ok(UrdfMaterial {
                                name: string(m, "name"),
                                color: optional_floats(m, "rgba", &path)?
                                    .map(|v| <[f32; 4]>::try_from(v).map(Vec4::from_array))
                                    .transpose()
                                    .map_err(|_| BridgeError::model(&path, "rgba needs four values"))?,
                                texture: string(m, "texture"),
                            })
                        })
                        .transpose()?;
                    visuals.push((part.range().start, Visual { name: part_name, origin, geometry, material }));
                } else {
                    collisions.push((part.range().start, Collision { name: part_name, origin, geometry }));
                }
            }
            visuals.sort_by_key(|(at, _)| *at);
            collisions.sort_by_key(|(at, _)| *at);
            let link = Link {
                name: link_name.clone(),
                visuals: visuals.into_iter().map(|(_, v)| v).collect(),
                collisions: collisions.into_iter().map(|(_, c)| c).collect(),
                inertial,
                extensions: strings(set, "urdf.extensions"),
            };
            if links.insert(link_name, link).is_some() {
                return Err(BridgeError::model(path, "duplicate link"));
            }
        }

        let mut joints = Vec::new();
        for set in sets(&document, "org.x3d.robotics.joint") {
            let joint_name = required_string(set, "urdf.joint_name")?;
            let path = format!("/X3D/joint[{joint_name}]");
            let kind = match required_string(set, "urdf.joint_type")?.as_str() {
                "fixed" => JointKind::Fixed,
                "revolute" => JointKind::Revolute,
                "continuous" => JointKind::Continuous,
                "prismatic" => JointKind::Prismatic,
                "planar" => JointKind::Planar,
                "floating" => JointKind::Floating,
                other => JointKind::Unsupported(other.to_owned()),
            };
            let limit = child_set(set, "urdf.limit")
                .map(|l| -> Result<JointLimit> {
                    Ok(JointLimit {
                        lower: optional_double(l, "lower", &path)?,
                        upper: optional_double(l, "upper", &path)?,
                        effort: optional_double(l, "effort", &path)?,
                        velocity: optional_double(l, "velocity", &path)?,
                    })
                })
                .transpose()?
                .unwrap_or_default();
            let mimic = child_set(set, "urdf.mimic")
                .map(|m| -> Result<Mimic> {
                    Ok(Mimic {
                        joint: required_string(m, "joint")?,
                        multiplier: one_double(m, "multiplier", &path)?,
                        offset: one_double(m, "offset", &path)?,
                    })
                })
                .transpose()?;
            let dynamics = child_set(set, "urdf.dynamics")
                .map(|d| -> Result<JointDynamics> {
                    let extra = strings(d, "extra")
                        .into_iter()
                        .filter_map(|pair| pair.split_once('=').map(|(k, v)| (k.to_owned(), v.to_owned())))
                        .collect();
                    Ok(JointDynamics {
                        damping: optional_double(d, "damping", &path)?,
                        friction: optional_double(d, "friction", &path)?,
                        extra,
                    })
                })
                .transpose()?;
            let safety = child_set(set, "urdf.safety_controller")
                .map(|s| -> Result<SafetyController> {
                    Ok(SafetyController {
                        soft_lower_limit: optional_double(s, "soft_lower_limit", &path)?,
                        soft_upper_limit: optional_double(s, "soft_upper_limit", &path)?,
                        k_position: optional_double(s, "k_position", &path)?,
                        k_velocity: optional_double(s, "k_velocity", &path)?,
                    })
                })
                .transpose()?;
            let axis = floats(set, "urdf.axis", &path)?;
            let axis = <[f32; 3]>::try_from(axis).map_err(|_| BridgeError::model(&path, "axis needs three values"))?;
            let index = numbers::<usize>(set, "MetadataInteger", "urdf.index", &path)?
                .and_then(|v| v.first().copied())
                .unwrap_or(usize::MAX);
            joints.push((
                index,
                Joint {
                    name: joint_name,
                    kind,
                    parent: required_string(set, "urdf.parent_link")?,
                    child: required_string(set, "urdf.child_link")?,
                    origin: transform(set, "urdf.origin", &path)?,
                    axis: Vec3::from_array(axis),
                    limit,
                    mimic,
                    dynamics,
                    safety,
                    extensions: strings(set, "urdf.extensions"),
                },
            ));
        }
        joints.sort_by_key(|(index, _)| *index);
        let joints: Vec<Joint> = joints.into_iter().map(|(_, joint)| joint).collect();
        // Raw extension XML goes verbatim into to_urdf(): from an untrusted X3D, accept only
        // one well-formed element per entry, with no declaration or processing instruction,
        // and never a tag the URDF reader interprets at that level.
        let check = |raw: &str, reserved: &[&str]| -> Result<()> {
            let ok = !raw.trim_start().starts_with("<?")
                && Document::parse(raw).is_ok_and(|d| {
                    let top: Vec<_> = d.root().children().filter(|n| !n.is_text()).collect();
                    top.len() == 1 && top[0].is_element() && !reserved.contains(&top[0].tag_name().name())
                });
            if ok {
                Ok(())
            } else {
                Err(BridgeError::model("/X3D", "urdf.extensions entry is not one plain, uninterpreted XML element"))
            }
        };
        for raw in &extensions {
            check(raw, &["robot", "material", "link", "joint"])?;
        }
        for raw in links.values().flat_map(|l: &Link| l.extensions.iter()) {
            check(raw, &["visual", "collision", "inertial"])?;
        }
        for raw in joints.iter().flat_map(|j: &Joint| j.extensions.iter()) {
            check(raw, &["origin", "parent", "child", "axis", "limit", "mimic", "dynamics", "safety_controller"])?;
        }
        let model = RobotModel::from_parts(name, links, joints, extensions)?;
        // Closing guard: the URDF this model writes must read back as the same model, so
        // nothing in the X3D can mean one thing here and another to a URDF consumer.
        if RobotModel::parse(&model.to_urdf()).ok().as_ref() != Some(&model) {
            return Err(BridgeError::model("/X3D", "model does not survive URDF regeneration unchanged"));
        }
        Ok(model)
    }
}

/// Every MetadataSet called `name`, in document order.
fn sets<'a, 'i>(document: &'a Document<'i>, name: &'a str) -> impl Iterator<Item = Node<'a, 'i>> + 'a {
    document.descendants().filter(move |n| n.has_tag_name("MetadataSet") && n.attribute("name") == Some(name))
}

/// The Transform that carries the link metadata enclosing this visual/collision set.
fn owning_link<'a, 'i>(part: Node<'a, 'i>) -> Option<Node<'a, 'i>> {
    part.ancestors().skip(1).filter(|n| n.has_tag_name("Transform")).find(|t| {
        t.children().any(|c| c.has_tag_name("MetadataSet") && c.attribute("name") == Some("org.x3d.robotics.link"))
    })
}

fn value<'a, 'i>(set: Node<'a, 'i>, tag: &str, name: &str) -> Option<Node<'a, 'i>> {
    set.children().find(|n| n.has_tag_name(tag) && n.attribute("name") == Some(name))
}

fn child_set<'a, 'i>(set: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    value(set, "MetadataSet", name)
}

/// The values of an MFString attribute: `"a" "b \"c\""` → `[a, b "c"]`.
fn mfstring(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '"' {
            continue;
        }
        let mut item = String::new();
        while let Some(ch) = chars.next() {
            match ch {
                '\\' => match chars.next() {
                    Some('n') => item.push('\n'),
                    Some('r') => item.push('\r'),
                    Some(other) => item.push(other),
                    None => break,
                },
                '"' => break,
                other => item.push(other),
            }
        }
        out.push(item);
    }
    out
}

fn strings(set: Node<'_, '_>, name: &str) -> Vec<String> {
    value(set, "MetadataString", name).and_then(|n| n.attribute("value")).map(mfstring).unwrap_or_default()
}

fn string(set: Node<'_, '_>, name: &str) -> Option<String> {
    strings(set, name).into_iter().next()
}

fn required_string(set: Node<'_, '_>, name: &str) -> Result<String> {
    string(set, name).ok_or_else(|| BridgeError::model("/X3D", format!("missing MetadataString `{name}`")))
}

fn numbers<T: std::str::FromStr>(set: Node<'_, '_>, tag: &str, name: &str, path: &str) -> Result<Option<Vec<T>>> {
    let Some(text) = value(set, tag, name).and_then(|n| n.attribute("value")) else { return Ok(None) };
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|w| !w.is_empty())
        .map(|w| w.parse::<T>().map_err(|_| BridgeError::model(path, format!("{name}: `{w}` is not a number"))))
        .collect::<Result<Vec<_>>>()
        .map(Some)
}

fn optional_double(set: Node<'_, '_>, name: &str, path: &str) -> Result<Option<f64>> {
    Ok(numbers::<f64>(set, "MetadataDouble", name, path)?.and_then(|v| v.first().copied()))
}

fn one_double(set: Node<'_, '_>, name: &str, path: &str) -> Result<f64> {
    optional_double(set, name, path)?.ok_or_else(|| BridgeError::model(path, format!("missing `{name}`")))
}

fn doubles(set: Node<'_, '_>, name: &str, path: &str) -> Result<Vec<f64>> {
    numbers(set, "MetadataDouble", name, path)?.ok_or_else(|| BridgeError::model(path, format!("missing `{name}`")))
}

fn optional_floats(set: Node<'_, '_>, name: &str, path: &str) -> Result<Option<Vec<f32>>> {
    numbers(set, "MetadataFloat", name, path)
}

fn floats(set: Node<'_, '_>, name: &str, path: &str) -> Result<Vec<f32>> {
    optional_floats(set, name, path)?.ok_or_else(|| BridgeError::model(path, format!("missing `{name}`")))
}

fn one_float(set: Node<'_, '_>, name: &str, path: &str) -> Result<f32> {
    floats(set, name, path)?.first().copied().ok_or_else(|| BridgeError::model(path, format!("empty `{name}`")))
}

/// Translation + quaternion (x y z w), taken bit-for-bit (no renormalisation).
fn transform(set: Node<'_, '_>, name: &str, path: &str) -> Result<Transform3> {
    let v = floats(set, name, path)?;
    let [x, y, z, qx, qy, qz, qw] =
        <[f32; 7]>::try_from(v).map_err(|_| BridgeError::model(path, format!("{name} needs seven values")))?;
    Ok(Transform3 { translation: Vec3::new(x, y, z), rotation: Quat::from_xyzw(qx, qy, qz, qw) })
}

fn geometry(set: Node<'_, '_>, path: &str) -> Result<Geometry> {
    let vec3 = |name: &str| -> Result<Vec3> {
        let v = floats(set, name, path)?;
        <[f32; 3]>::try_from(v)
            .map(Vec3::from_array)
            .map_err(|_| BridgeError::model(path, format!("{name}: three values")))
    };
    Ok(match required_string(set, "urdf.geometry")?.as_str() {
        "box" => Geometry::Box { size: vec3("urdf.size")? },
        "sphere" => Geometry::Sphere { radius: one_float(set, "urdf.radius", path)? },
        "cylinder" => Geometry::Cylinder {
            radius: one_float(set, "urdf.radius", path)?,
            length: one_float(set, "urdf.length", path)?,
        },
        "mesh" => Geometry::Mesh { filename: required_string(set, "urdf.filename")?, scale: vec3("urdf.scale")? },
        other => return Err(BridgeError::model(path, format!("unknown geometry `{other}`"))),
    })
}

#[cfg(test)]
mod tests {
    use super::mfstring;

    #[test]
    fn mfstring_unescapes() {
        assert_eq!(mfstring(r#""a" "b \"c\" \\d""#), vec!["a".to_owned(), "b \"c\" \\d".to_owned()]);
    }
}

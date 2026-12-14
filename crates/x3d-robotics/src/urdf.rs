use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs,
    path::Path,
};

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
    /// Parse the intentionally bounded, documented URDF subset.
    ///
    /// Parsed source records include visual/collision geometry, inertial data,
    /// scalar limits and mimic relations. Unknown joint kinds are preserved in the
    /// model and produce an explicit error when scalar FK is requested.
    pub fn parse(xml: &str) -> Result<Self> {
        parse_urdf(xml)
    }

    /// Read and parse a URDF file.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let xml = fs::read_to_string(path).map_err(|source| BridgeError::Io { path: path.to_owned(), source })?;
        Self::parse(&xml)
    }
}

fn parse_urdf(xml: &str) -> Result<RobotModel> {
    let document = Document::parse(xml)?;
    let robot = document.root_element();
    if !robot.has_tag_name("robot") {
        return Err(BridgeError::model("/", "root element must be <robot>"));
    }

    let name = attr(robot, "name").unwrap_or("robot").to_owned();
    let mut materials = BTreeMap::new();
    for node in robot.children().filter(|node| node.has_tag_name("material")) {
        let material = parse_material(node, "/robot/material")?;
        let Some(material_name) = material.name.clone() else {
            return Err(BridgeError::model("/robot/material", "global material is missing `name`"));
        };
        if materials.insert(material_name.clone(), material).is_some() {
            return Err(BridgeError::model(
                format!("/robot/material[{material_name}]"),
                "duplicate global material name",
            ));
        }
    }

    let mut links = BTreeMap::new();
    for node in robot.children().filter(|node| node.has_tag_name("link")) {
        let link_name = required(node, "name", "/robot/link")?.to_owned();
        let path = format!("/robot/link[{link_name}]");
        let visuals = node
            .children()
            .filter(|child| child.has_tag_name("visual"))
            .map(|visual| parse_visual(visual, &path, &materials))
            .collect::<Result<Vec<_>>>()?;
        let collisions = node
            .children()
            .filter(|child| child.has_tag_name("collision"))
            .map(|collision| parse_collision(collision, &path))
            .collect::<Result<Vec<_>>>()?;
        let inertial = child(node, "inertial").map(|element| parse_inertial(element, &path)).transpose()?;
        let extensions = raw_extensions(xml, node, &["visual", "collision", "inertial"]);
        let link = Link { name: link_name.clone(), visuals, collisions, inertial, extensions };
        if links.insert(link_name.clone(), link).is_some() {
            return Err(BridgeError::model(path, "duplicate link name"));
        }
    }

    if links.is_empty() {
        return Err(BridgeError::model("/robot", "robot has no <link> elements"));
    }

    let mut joints = Vec::new();
    let mut joint_names = BTreeSet::new();
    for node in robot.children().filter(|node| node.has_tag_name("joint")) {
        let joint_name = required(node, "name", "/robot/joint")?.to_owned();
        let path = format!("/robot/joint[{joint_name}]");
        if !joint_names.insert(joint_name.clone()) {
            return Err(BridgeError::model(path, "duplicate joint name"));
        }

        let type_name = required(node, "type", &path)?;
        let kind = match type_name {
            "fixed" => JointKind::Fixed,
            "revolute" => JointKind::Revolute,
            "continuous" => JointKind::Continuous,
            "prismatic" => JointKind::Prismatic,
            "planar" => JointKind::Planar,
            "floating" => JointKind::Floating,
            other => JointKind::Unsupported(other.to_owned()),
        };

        let parent_node = child(node, "parent").ok_or_else(|| BridgeError::model(&path, "missing <parent>"))?;
        let child_node = child(node, "child").ok_or_else(|| BridgeError::model(&path, "missing <child>"))?;
        let parent = required(parent_node, "link", &format!("{path}/parent"))?.to_owned();
        let child_link = required(child_node, "link", &format!("{path}/child"))?.to_owned();
        if parent == child_link {
            return Err(BridgeError::model(&path, "parent and child must be different links"));
        }
        if !links.contains_key(&parent) {
            return Err(BridgeError::model(&path, format!("unknown parent link `{parent}`")));
        }
        if !links.contains_key(&child_link) {
            return Err(BridgeError::model(&path, format!("unknown child link `{child_link}`")));
        }

        let origin = parse_origin(node, &path)?;
        let axis = parse_axis(node, &kind, &path)?;
        let limit = parse_limit(node, &path)?;
        let mimic = child(node, "mimic").map(|element| parse_mimic(element, &path)).transpose()?;
        let dynamics = child(node, "dynamics").map(|element| parse_dynamics(element, &path)).transpose()?;
        let safety = child(node, "safety_controller").map(|element| parse_safety(element, &path)).transpose()?;
        let extensions = raw_extensions(
            xml,
            node,
            &["origin", "parent", "child", "axis", "limit", "mimic", "dynamics", "safety_controller"],
        );
        joints.push(Joint {
            name: joint_name,
            kind,
            parent,
            child: child_link,
            origin,
            axis,
            limit,
            mimic,
            dynamics,
            safety,
            extensions,
        });
    }

    let extensions = raw_extensions(xml, robot, &["material", "link", "joint"]);
    assemble(name, links, joints, extensions)
}

/// Validate a tree of links and joints and index it (shared by the URDF and X3D readers).
pub(crate) fn assemble(
    name: String,
    links: BTreeMap<String, Link>,
    joints: Vec<Joint>,
    extensions: Vec<String>,
) -> Result<RobotModel> {
    if links.is_empty() {
        return Err(BridgeError::model("/robot", "robot has no links"));
    }
    for link in links.values() {
        validate_link(link)?;
    }
    let mut names = BTreeSet::new();
    for joint in &joints {
        if !names.insert(joint.name.as_str()) {
            return Err(BridgeError::model(format!("/robot/joint[{}]", joint.name), "duplicate joint name"));
        }
        validate_joint(joint)?;
    }
    let (root, children, parent_joints) = validate_tree(&links, &joints)?;
    validate_mimics(&joints)?;
    Ok(RobotModel { name, links, joints, extensions, root, children, parent_joints })
}

/// The value checks the URDF parser applies while reading, re-run on assembled parts
/// so a model rebuilt from another source (X3D) meets the same invariants.
fn validate_link(link: &Link) -> Result<()> {
    let path = format!("/robot/link[{}]", link.name);
    let finite_tf = |t: &Transform3| {
        t.translation.is_finite() && t.rotation.is_finite() && (t.rotation.length() - 1.0).abs() < 1.0e-4
    };
    for (origin, geometry) in link
        .visuals
        .iter()
        .map(|v| (&v.origin, &v.geometry))
        .chain(link.collisions.iter().map(|c| (&c.origin, &c.geometry)))
    {
        if !finite_tf(origin) {
            return Err(BridgeError::model(&path, "origin must be finite with a unit quaternion"));
        }
        let ok = match geometry {
            Geometry::Box { size } => size.is_finite() && size.min_element() > 0.0,
            Geometry::Sphere { radius } => radius.is_finite() && *radius > 0.0,
            Geometry::Cylinder { radius, length } => {
                radius.is_finite() && length.is_finite() && *radius > 0.0 && *length > 0.0
            }
            Geometry::Mesh { scale, .. } => scale.is_finite() && scale.abs().min_element() > 1.0e-8,
        };
        if !ok {
            return Err(BridgeError::model(&path, "geometry dimensions must be finite and positive"));
        }
    }
    for visual in &link.visuals {
        if let Some(color) = visual.material.as_ref().and_then(|m| m.color) {
            if !color.is_finite() || color.min_element() < 0.0 || color.max_element() > 1.0 {
                return Err(BridgeError::model(&path, "material rgba components must be in 0..=1"));
            }
        }
    }
    if let Some(inertial) = &link.inertial {
        let t = inertial.inertia;
        let values = [inertial.mass, t.ixx, t.ixy, t.ixz, t.iyy, t.iyz, t.izz];
        if !values.iter().all(|v| v.is_finite()) || inertial.mass <= 0.0 || !finite_tf(&inertial.origin) {
            return Err(BridgeError::model(&path, "inertial must be finite with positive mass"));
        }
        if t.ixx < 0.0 || t.iyy < 0.0 || t.izz < 0.0 {
            return Err(BridgeError::model(&path, "inertia diagonal must be nonnegative"));
        }
    }
    Ok(())
}

fn validate_joint(joint: &Joint) -> Result<()> {
    let path = format!("/robot/joint[{}]", joint.name);
    let o = joint.origin;
    if !o.translation.is_finite() || !o.rotation.is_finite() || (o.rotation.length() - 1.0).abs() > 1.0e-4 {
        return Err(BridgeError::model(&path, "origin must be finite with a unit quaternion"));
    }
    if joint.kind.is_scalar() && (!joint.axis.is_finite() || (joint.axis.length() - 1.0).abs() > 1.0e-4) {
        return Err(BridgeError::model(&path, "scalar joint axis must be a finite unit vector"));
    }
    let l = joint.limit;
    if [l.lower, l.upper, l.effort, l.velocity].into_iter().flatten().any(|v| !v.is_finite()) {
        return Err(BridgeError::model(&path, "joint limits must be finite"));
    }
    if l.lower.zip(l.upper).is_some_and(|(lower, upper)| lower > upper) {
        return Err(BridgeError::model(&path, "joint lower limit is greater than upper limit"));
    }
    if l.effort.is_some_and(|v| v <= 0.0) || l.velocity.is_some_and(|v| v <= 0.0) {
        return Err(BridgeError::model(&path, "effort and velocity limits must be positive"));
    }
    if joint.parent == joint.child {
        return Err(BridgeError::model(&path, "parent and child must be different links"));
    }
    Ok(())
}

/// Child elements of `node` not named in `known`, as the exact source text.
fn raw_extensions(xml: &str, node: Node<'_, '_>, known: &[&str]) -> Vec<String> {
    node.children()
        .filter(|child| child.is_element() && !known.contains(&child.tag_name().name()))
        .map(|child| xml[child.range()].to_owned())
        .collect()
}

fn parse_dynamics(node: Node<'_, '_>, path: &str) -> Result<JointDynamics> {
    let path = format!("{path}/dynamics");
    let mut dynamics = JointDynamics::default();
    for attribute in node.attributes() {
        match attribute.name() {
            "damping" => dynamics.damping = Some(parse_number(attribute.value(), "damping", &path)?),
            "friction" => dynamics.friction = Some(parse_number(attribute.value(), "friction", &path)?),
            other => {
                dynamics.extra.insert(other.to_owned(), attribute.value().to_owned());
            }
        }
    }
    Ok(dynamics)
}

fn parse_safety(node: Node<'_, '_>, path: &str) -> Result<SafetyController> {
    let path = format!("{path}/safety_controller");
    let optional =
        |key: &str| -> Result<Option<f64>> { attr(node, key).map(|value| parse_number(value, key, &path)).transpose() };
    Ok(SafetyController {
        soft_lower_limit: optional("soft_lower_limit")?,
        soft_upper_limit: optional("soft_upper_limit")?,
        k_position: optional("k_position")?,
        k_velocity: optional("k_velocity")?,
    })
}

/// Root link, parent link → child joint indices, child link → parent joint index.
type TreeIndex = (String, BTreeMap<String, Vec<usize>>, BTreeMap<String, usize>);

fn validate_tree(links: &BTreeMap<String, Link>, joints: &[Joint]) -> Result<TreeIndex> {
    let mut children: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut parent_joints = BTreeMap::new();
    let mut has_parent = BTreeSet::new();

    for (index, joint) in joints.iter().enumerate() {
        if !has_parent.insert(joint.child.clone()) {
            return Err(BridgeError::model(
                format!("/robot/joint[{}]", joint.name),
                format!("link `{}` has more than one parent joint", joint.child),
            ));
        }
        children.entry(joint.parent.clone()).or_default().push(index);
        parent_joints.insert(joint.child.clone(), index);
    }

    let roots: Vec<_> = links.keys().filter(|name| !has_parent.contains(*name)).cloned().collect();
    if roots.len() != 1 {
        return Err(BridgeError::model("/robot", format!("expected one root link, found {}", roots.len())));
    }

    let root = roots[0].clone();
    let mut visited = BTreeSet::from([root.clone()]);
    let mut pending = VecDeque::from([root.clone()]);
    while let Some(link) = pending.pop_front() {
        for &index in children.get(&link).into_iter().flatten() {
            let child_link = &joints[index].child;
            if !visited.insert(child_link.clone()) {
                return Err(BridgeError::model(
                    format!("/robot/joint[{}]", joints[index].name),
                    "cycle in the kinematic tree",
                ));
            }
            pending.push_back(child_link.clone());
        }
    }
    if visited.len() != links.len() {
        let unreachable: Vec<_> = links.keys().filter(|name| !visited.contains(*name)).cloned().collect();
        return Err(BridgeError::model("/robot", format!("disconnected or cyclic links: {}", unreachable.join(", "))));
    }

    Ok((root, children, parent_joints))
}

/// Longest mimic chain accepted (real robots use one or two links).
const MAX_MIMIC_CHAIN: usize = 64;

fn validate_mimics(joints: &[Joint]) -> Result<()> {
    let by_name: BTreeMap<_, _> = joints.iter().map(|joint| (joint.name.as_str(), joint)).collect();
    for joint in joints {
        let Some(mimic) = &joint.mimic else { continue };
        let path = format!("/robot/joint[{}]/mimic", joint.name);
        let Some(source) = by_name.get(mimic.joint.as_str()) else {
            return Err(BridgeError::model(&path, format!("unknown source joint `{}`", mimic.joint)));
        };
        if !joint.kind.is_scalar() {
            return Err(BridgeError::model(&path, "mimic is only supported on scalar joints"));
        }
        if !source.kind.is_scalar() {
            return Err(BridgeError::model(&path, "mimic source must be a scalar joint"));
        }
        if !mimic.multiplier.is_finite() || !mimic.offset.is_finite() {
            return Err(BridgeError::model(&path, "multiplier and offset must be finite"));
        }

        let mut seen = BTreeSet::new();
        let mut current = joint.name.as_str();
        while let Some(next) = by_name.get(current).and_then(|current| current.mimic.as_ref()) {
            if !seen.insert(current) {
                return Err(BridgeError::model(&path, "mimic cycle"));
            }
            // Resolution recurses along the chain: bound it so a hostile file cannot exhaust the stack.
            if seen.len() > MAX_MIMIC_CHAIN {
                return Err(BridgeError::model(&path, format!("mimic chain longer than {MAX_MIMIC_CHAIN}")));
            }
            current = next.joint.as_str();
        }
        if !seen.insert(current) {
            return Err(BridgeError::model(&path, "mimic cycle"));
        }
    }
    Ok(())
}

fn parse_visual(node: Node<'_, '_>, link_path: &str, materials: &BTreeMap<String, UrdfMaterial>) -> Result<Visual> {
    let name = attr(node, "name").map(str::to_owned);
    let path =
        name.as_ref().map_or_else(|| format!("{link_path}/visual"), |name| format!("{link_path}/visual[{name}]"));
    let origin = parse_origin(node, &path)?;
    let geometry = parse_geometry(node, &path)?;
    let material = child(node, "material")
        .map(|element| parse_material(element, &format!("{path}/material")))
        .transpose()?
        .map(|material| resolve_material(material, materials));
    Ok(Visual { name, origin, geometry, material })
}

fn parse_collision(node: Node<'_, '_>, link_path: &str) -> Result<Collision> {
    let name = attr(node, "name").map(str::to_owned);
    let path =
        name.as_ref().map_or_else(|| format!("{link_path}/collision"), |name| format!("{link_path}/collision[{name}]"));
    Ok(Collision { name, origin: parse_origin(node, &path)?, geometry: parse_geometry(node, &path)? })
}

fn parse_geometry(node: Node<'_, '_>, path: &str) -> Result<Geometry> {
    let geometry = child(node, "geometry").ok_or_else(|| BridgeError::model(path, "missing <geometry>"))?;
    let shape = geometry
        .children()
        .find(Node::is_element)
        .ok_or_else(|| BridgeError::model(path, "<geometry> has no shape"))?;

    match shape.tag_name().name() {
        "box" => {
            let size = parse_vec3(required(shape, "size", &format!("{path}/geometry/box"))?, "box size", path)?;
            if size.min_element() <= 0.0 {
                return Err(BridgeError::model(path, "box dimensions must be positive"));
            }
            Ok(Geometry::Box { size })
        }
        "sphere" => Ok(Geometry::Sphere { radius: positive(shape, "radius", path)? }),
        "cylinder" => Ok(Geometry::Cylinder {
            radius: positive(shape, "radius", path)?,
            length: positive(shape, "length", path)?,
        }),
        "mesh" => {
            let filename = required(shape, "filename", &format!("{path}/geometry/mesh"))?.to_owned();
            let scale = attr(shape, "scale")
                .map(|value| parse_vec3(value, "mesh scale", path))
                .transpose()?
                .unwrap_or(Vec3::ONE);
            if scale.abs().min_element() <= 1.0e-8 {
                return Err(BridgeError::model(path, "mesh scale components must be non-zero"));
            }
            Ok(Geometry::Mesh { filename, scale })
        }
        other => Err(BridgeError::model(path, format!("unsupported geometry <{other}>"))),
    }
}

fn parse_material(node: Node<'_, '_>, path: &str) -> Result<UrdfMaterial> {
    let name = attr(node, "name").map(str::to_owned);
    let color = child(node, "color")
        .map(|element| {
            let value = required(element, "rgba", &format!("{path}/color"))?;
            let rgba = parse_vec4(value, "material rgba", path)?;
            if rgba.min_element() < 0.0 || rgba.max_element() > 1.0 {
                return Err(BridgeError::model(path, "material rgba components must be in 0..=1"));
            }
            Ok(rgba)
        })
        .transpose()?;
    let texture = child(node, "texture")
        .map(|element| required(element, "filename", &format!("{path}/texture")).map(str::to_owned))
        .transpose()?;
    Ok(UrdfMaterial { name, color, texture })
}

fn resolve_material(inline: UrdfMaterial, materials: &BTreeMap<String, UrdfMaterial>) -> UrdfMaterial {
    if inline.color.is_some() || inline.texture.is_some() {
        return inline;
    }
    inline
        .name
        .as_ref()
        .and_then(|name| materials.get(name))
        .cloned()
        .map(|mut material| {
            if material.name.is_none() {
                material.name.clone_from(&inline.name);
            }
            material
        })
        .unwrap_or(inline)
}

fn parse_inertial(node: Node<'_, '_>, link_path: &str) -> Result<Inertial> {
    let path = format!("{link_path}/inertial");
    let origin = parse_origin(node, &path)?;
    let mass_node = child(node, "mass").ok_or_else(|| BridgeError::model(&path, "missing <mass>"))?;
    let mass = parse_number(required(mass_node, "value", &format!("{path}/mass"))?, "mass", &path)?;
    if mass <= 0.0 {
        return Err(BridgeError::model(&path, "mass must be positive"));
    }
    let inertia_node = child(node, "inertia").ok_or_else(|| BridgeError::model(&path, "missing <inertia>"))?;
    let inertia_path = format!("{path}/inertia");
    let inertia = InertiaTensor {
        ixx: required_number(inertia_node, "ixx", &inertia_path)?,
        ixy: required_number(inertia_node, "ixy", &inertia_path)?,
        ixz: required_number(inertia_node, "ixz", &inertia_path)?,
        iyy: required_number(inertia_node, "iyy", &inertia_path)?,
        iyz: required_number(inertia_node, "iyz", &inertia_path)?,
        izz: required_number(inertia_node, "izz", &inertia_path)?,
    };
    if inertia.ixx < 0.0 || inertia.iyy < 0.0 || inertia.izz < 0.0 {
        return Err(BridgeError::model(&inertia_path, "inertia diagonal must be nonnegative"));
    }
    Ok(Inertial { origin, mass, inertia })
}

fn parse_limit(node: Node<'_, '_>, path: &str) -> Result<JointLimit> {
    let Some(limit) = child(node, "limit") else { return Ok(JointLimit::default()) };
    let optional =
        |key: &str| -> Result<Option<f64>> { attr(limit, key).map(|value| parse_number(value, key, path)).transpose() };
    let result = JointLimit {
        lower: optional("lower")?,
        upper: optional("upper")?,
        effort: optional("effort")?,
        velocity: optional("velocity")?,
    };
    if result.lower.zip(result.upper).is_some_and(|(lower, upper)| lower > upper) {
        return Err(BridgeError::model(path, "joint lower limit is greater than upper limit"));
    }
    if result.effort.is_some_and(|value| value <= 0.0) || result.velocity.is_some_and(|value| value <= 0.0) {
        return Err(BridgeError::model(path, "effort and velocity limits must be positive"));
    }
    Ok(result)
}

fn parse_mimic(node: Node<'_, '_>, path: &str) -> Result<Mimic> {
    let source = required(node, "joint", &format!("{path}/mimic"))?.to_owned();
    let multiplier =
        attr(node, "multiplier").map(|value| parse_number(value, "mimic multiplier", path)).transpose()?.unwrap_or(1.0);
    let offset =
        attr(node, "offset").map(|value| parse_number(value, "mimic offset", path)).transpose()?.unwrap_or(0.0);
    Ok(Mimic { joint: source, multiplier, offset })
}

fn parse_origin(node: Node<'_, '_>, path: &str) -> Result<Transform3> {
    let Some(origin) = child(node, "origin") else { return Ok(Transform3::IDENTITY) };
    let translation =
        attr(origin, "xyz").map(|value| parse_vec3(value, "origin xyz", path)).transpose()?.unwrap_or(Vec3::ZERO);
    // URDF written by this crate also carries the exact quaternion (x y z w); prefer it.
    if let Some(quat) = origin.attribute(("urn:x3d-robotics", "quat")) {
        let values = parse_float_list(quat, "origin quat", path)?;
        let [x, y, z, w] = <[f32; 4]>::try_from(values)
            .map_err(|_| BridgeError::model(path, "origin quat must contain four values"))?;
        let rotation = Quat::from_xyzw(x, y, z, w);
        if (rotation.length() - 1.0).abs() > 1.0e-4 {
            return Err(BridgeError::model(path, "origin quat must be a unit quaternion"));
        }
        return Ok(Transform3 { translation, rotation });
    }
    let rpy = attr(origin, "rpy").map(|value| parse_vec3(value, "origin rpy", path)).transpose()?.unwrap_or(Vec3::ZERO);
    let rotation = Quat::from_rotation_z(rpy.z) * Quat::from_rotation_y(rpy.y) * Quat::from_rotation_x(rpy.x);
    Ok(Transform3::new(translation, rotation))
}

fn parse_axis(node: Node<'_, '_>, kind: &JointKind, path: &str) -> Result<Vec3> {
    let axis = child(node, "axis")
        .and_then(|element| attr(element, "xyz"))
        .map(|value| parse_vec3(value, "joint axis", path))
        .transpose()?
        .unwrap_or(Vec3::X);
    if kind.is_scalar() {
        let length_squared = axis.length_squared();
        if !length_squared.is_finite() || length_squared < 1.0e-12 {
            return Err(BridgeError::model(path, "scalar joint axis must be finite and non-zero"));
        }
        Ok(axis.normalize())
    } else {
        Ok(axis.normalize_or_zero())
    }
}

fn positive(node: Node<'_, '_>, key: &str, path: &str) -> Result<f32> {
    let value = parse_number(required(node, key, path)?, key, path)?;
    if value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(BridgeError::model(path, format!("{key} must be positive and representable as f32")));
    }
    Ok(value as f32)
}

fn parse_vec3(value: &str, what: &str, path: &str) -> Result<Vec3> {
    let values = parse_float_list(value, what, path)?;
    let [x, y, z] = <[f32; 3]>::try_from(values)
        .map_err(|_| BridgeError::model(path, format!("{what} must contain three finite values")))?;
    Ok(Vec3::new(x, y, z))
}

fn parse_vec4(value: &str, what: &str, path: &str) -> Result<Vec4> {
    let values = parse_float_list(value, what, path)?;
    let [x, y, z, w] = <[f32; 4]>::try_from(values)
        .map_err(|_| BridgeError::model(path, format!("{what} must contain four finite values")))?;
    Ok(Vec4::new(x, y, z, w))
}

fn parse_float_list(value: &str, what: &str, path: &str) -> Result<Vec<f32>> {
    let parsed = value
        .split_whitespace()
        .map(|word| {
            let parsed = word
                .parse::<f64>()
                .map_err(|_| BridgeError::model(path, format!("{what} contains non-number `{word}`")))?;
            if !parsed.is_finite() || parsed.abs() > f64::from(f32::MAX) {
                return Err(BridgeError::model(path, format!("{what} contains non-finite or out-of-range `{word}`")));
            }
            Ok(parsed as f32)
        })
        .collect::<Result<Vec<_>>>()?;
    if parsed.is_empty() {
        return Err(BridgeError::model(path, format!("{what} is empty")));
    }
    Ok(parsed)
}

fn parse_number(value: &str, what: &str, path: &str) -> Result<f64> {
    let parsed =
        value.parse::<f64>().map_err(|_| BridgeError::model(path, format!("{what} is not a number: `{value}`")))?;
    if !parsed.is_finite() {
        return Err(BridgeError::model(path, format!("{what} must be finite")));
    }
    Ok(parsed)
}

fn required_number(node: Node<'_, '_>, key: &str, path: &str) -> Result<f64> {
    parse_number(required(node, key, path)?, key, path)
}

fn required<'a, 'input: 'a>(node: Node<'a, 'input>, key: &str, path: &str) -> Result<&'a str> {
    attr(node, key).ok_or_else(|| BridgeError::model(path, format!("missing `{key}`")))
}

fn attr<'a, 'input: 'a>(node: Node<'a, 'input>, key: &str) -> Option<&'a str> {
    node.attribute(key)
}

fn child<'a, 'input>(node: Node<'a, 'input>, tag: &str) -> Option<Node<'a, 'input>> {
    node.children().find(|child| child.has_tag_name(tag))
}

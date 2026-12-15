//! Robot model → USD (`.usda` text) with the UsdPhysics schemas, the format
//! Omniverse and Isaac Sim simulate. The X3D hub and this exporter read the same
//! [`RobotModel`], so the two files describe one robot.
//!
//! Mapping decisions (each is a place where URDF, X3D and USD genuinely differ):
//! - **Axes.** UsdPhysics joints rotate or slide about a principal token (`X`, `Y`,
//!   `Z`) of the joint frame; URDF allows any unit axis. The exporter rotates both
//!   joint frames by `align` (taking the token axis onto the URDF axis), so motion is
//!   identical for every axis.
//! - **Units.** UsdPhysics angular limits are **degrees**; URDF uses radians. Linear
//!   limits stay in metres (`metersPerUnit = 1`).
//! - **Frames.** `localPos0/localRot0` is the URDF joint origin in the parent body;
//!   `localPos1/localRot1` is identity (times `align`) in the child body, because a URDF
//!   child link frame *is* the joint frame after motion.
//! - **Mass.** URDF's full inertia tensor becomes `physics:diagonalInertia` plus
//!   `physics:principalAxes` (eigen-decomposition), composed with the inertial origin.
//! - **Mimic.** Written as `PhysxMimicJointAPI` attributes (PhysX convention:
//!   `q_follower + gearing·q_ref + offset = 0`, so `gearing = −multiplier`,
//!   `offset = −offset`). usd-core does not define that schema; Isaac Sim 4.5+ does.

use std::fmt::Write as _;

use glam::{DMat3, DQuat, DVec3, Quat, Vec3};

use crate::{
    assets::AssetResolver,
    dynamics::symmetric_eigen,
    error::{BridgeError, Result},
    kinematics::JointLimitPolicy,
    model::{Geometry, Joint, JointKind, Pose, RobotModel, Transform3},
    x3d::usd_identifier,
};

/// How visual and collision meshes reach the USD stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UsdMeshes {
    /// Read through the resolver and write `UsdGeom.Mesh` prims (self-contained stage).
    #[default]
    Inline,
    /// Keep the mesh URI as `x3drobotics:source` on an empty Xform (structure only).
    Reference,
}

#[derive(Clone, Debug)]
pub struct UsdExportOptions {
    pub meshes: UsdMeshes,
    /// Add a fixed joint from the world to the root link (a bolted-down arm).
    pub fix_base: bool,
    /// Drive gains written on every revolute/prismatic joint's DriveAPI.
    pub drive_stiffness: f64,
    pub drive_damping: f64,
}

impl Default for UsdExportOptions {
    fn default() -> Self {
        Self { meshes: UsdMeshes::Inline, fix_base: true, drive_stiffness: 1.0e4, drive_damping: 1.0e2 }
    }
}

/// The principal-axis token and the rotation taking it onto `axis`.
pub fn axis_alignment(axis: Vec3) -> (&'static str, Quat) {
    let a = axis.normalize_or_zero();
    let (token, base) = [("X", Vec3::X), ("Y", Vec3::Y), ("Z", Vec3::Z)]
        .into_iter()
        .max_by(|x, y| x.1.dot(a).abs().total_cmp(&y.1.dot(a).abs()))
        .expect("three candidates");
    (token, Quat::from_rotation_arc(base, a))
}

impl RobotModel {
    /// Write a USD stage (usda) for `pose`. Bodies are placed at their FK pose, so the
    /// joint constraints are satisfied exactly at the joint values in `pose`.
    pub fn to_usda(
        &self,
        pose: &Pose,
        options: &UsdExportOptions,
        resolver: Option<&dyn AssetResolver>,
    ) -> Result<String> {
        let fk = self.forward_with_limits(pose, JointLimitPolicy::Reject)?;
        let values = self.resolve_joint_positions(pose, JointLimitPolicy::Reject)?;
        let root = usd_identifier(&self.name);
        let mut out = String::with_capacity(1 << 20);
        let _ = writeln!(out, "#usda 1.0");
        let _ = writeln!(out, "(");
        let _ = writeln!(out, "    defaultPrim = \"{root}\"");
        let _ = writeln!(out, "    metersPerUnit = 1");
        let _ = writeln!(out, "    kilogramsPerUnit = 1");
        let _ = writeln!(out, "    upAxis = \"Z\"");
        let _ = writeln!(
            out,
            "    doc = \"x3d-robotics {}: robot `{}` from the same model as its X3D hub\"",
            crate::x3d::SCHEMA,
            esc(&self.name)
        );
        let _ = writeln!(out, ")\n");
        let _ =
            writeln!(out, "def Xform \"{root}\" (\n    prepend apiSchemas = [\"PhysicsArticulationRootAPI\"]\n)\n{{");
        let _ = writeln!(out, "    custom string x3drobotics:schema = \"{}\"", crate::x3d::SCHEMA);
        let _ = writeln!(out, "    custom string x3drobotics:urdf_name = \"{}\"", esc(&self.name));

        let mut total_mass = 0.0;
        for link_name in self.links_in_tree_order() {
            let link = &self.links[link_name];
            let id = usd_identifier(link_name);
            let t = fk[link_name];
            let mass = link.inertial.as_ref().map(|i| i.mass);
            let schemas =
                if mass.is_some() { "\"PhysicsRigidBodyAPI\", \"PhysicsMassAPI\"" } else { "\"PhysicsRigidBodyAPI\"" };
            let _ =
                writeln!(out, "\n    def Xform \"{id}\" (\n        prepend apiSchemas = [{schemas}]\n    )\n    {{");
            xform_ops(&mut out, "        ", t, None);
            let _ = writeln!(out, "        custom string x3drobotics:urdf_link = \"{}\"", esc(link_name));
            if let Some(inertial) = &link.inertial {
                total_mass += inertial.mass;
                let i = inertial.inertia;
                let tensor = DMat3::from_cols_array(&[i.ixx, i.ixy, i.ixz, i.ixy, i.iyy, i.iyz, i.ixz, i.iyz, i.izz]);
                let (diag, axes) = symmetric_eigen(tensor);
                let (mut x, y, mut z) = (axes[0], axes[1], axes[2]);
                if x.cross(y).dot(z) < 0.0 {
                    z = -z;
                }
                if !x.is_finite() {
                    x = DVec3::X;
                }
                let principal = DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize();
                let frame = inertial.origin.rotation.as_dquat() * principal;
                let c = inertial.origin.translation;
                let _ = writeln!(out, "        float physics:mass = {}", inertial.mass);
                let _ = writeln!(out, "        point3f physics:centerOfMass = ({}, {}, {})", c.x, c.y, c.z);
                let _ = writeln!(
                    out,
                    "        float3 physics:diagonalInertia = ({}, {}, {})",
                    diag[0].max(0.0),
                    diag[1].max(0.0),
                    diag[2].max(0.0)
                );
                let _ = writeln!(
                    out,
                    "        quatf physics:principalAxes = ({}, {}, {}, {})",
                    frame.w, frame.x, frame.y, frame.z
                );
            }
            if !link.visuals.is_empty() {
                let _ = writeln!(out, "\n        def Xform \"visuals\"\n        {{");
                for (k, visual) in link.visuals.iter().enumerate() {
                    let color = visual.material.as_ref().and_then(|m| m.color).map(glam::Vec4::truncate);
                    geometry_prim(
                        &mut out,
                        &format!("visual_{k}"),
                        visual.origin,
                        &visual.geometry,
                        color,
                        false,
                        options,
                        resolver,
                    )?;
                }
                let _ = writeln!(out, "        }}");
            }
            if !link.collisions.is_empty() {
                let _ = writeln!(out, "\n        def Xform \"collisions\"\n        {{");
                for (k, collision) in link.collisions.iter().enumerate() {
                    geometry_prim(
                        &mut out,
                        &format!("collision_{k}"),
                        collision.origin,
                        &collision.geometry,
                        None,
                        true,
                        options,
                        resolver,
                    )?;
                }
                let _ = writeln!(out, "        }}");
            }
            let _ = writeln!(out, "    }}");
        }

        let _ = writeln!(out, "\n    def Scope \"joints\"\n    {{");
        if options.fix_base {
            let _ = writeln!(out, "        def PhysicsFixedJoint \"world_anchor\"\n        {{");
            let _ = writeln!(out, "            rel physics:body1 = </{root}/{}>", usd_identifier(&self.root));
            let _ = writeln!(out, "        }}");
        }
        for joint in &self.joints {
            joint_prim(&mut out, &root, joint, values.get(&joint.name).copied(), options);
        }
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out, "    custom float x3drobotics:total_mass = {total_mass}");
        let _ = writeln!(out, "}}");
        Ok(out)
    }
}

fn joint_prim(out: &mut String, root: &str, joint: &Joint, value: Option<f64>, options: &UsdExportOptions) {
    let id = usd_identifier(&joint.name);
    let (kind, drive) = match joint.kind {
        JointKind::Revolute | JointKind::Continuous => ("PhysicsRevoluteJoint", Some("angular")),
        JointKind::Prismatic => ("PhysicsPrismaticJoint", Some("linear")),
        JointKind::Fixed => ("PhysicsFixedJoint", None),
        // UsdPhysics has no planar/floating joint; keep the record, constrain nothing.
        _ => ("PhysicsJoint", None),
    };
    let (token, align) = axis_alignment(joint.axis);
    let mut schemas: Vec<String> = Vec::new();
    if let Some(drive) = drive {
        schemas.push(format!("\"PhysicsDriveAPI:{drive}\""));
    }
    if joint.mimic.is_some() {
        schemas.push(format!("\"PhysxMimicJointAPI:rot{token}\""));
    }
    if schemas.is_empty() {
        let _ = writeln!(out, "        def {kind} \"{id}\"\n        {{");
    } else {
        let _ = writeln!(
            out,
            "        def {kind} \"{id}\" (\n            prepend apiSchemas = [{}]\n        )\n        {{",
            schemas.join(", ")
        );
    }
    let _ = writeln!(out, "            rel physics:body0 = </{root}/{}>", usd_identifier(&joint.parent));
    let _ = writeln!(out, "            rel physics:body1 = </{root}/{}>", usd_identifier(&joint.child));
    let p = joint.origin.translation;
    let (r0, r1) =
        if drive.is_some() { (joint.origin.rotation * align, align) } else { (joint.origin.rotation, Quat::IDENTITY) };
    let _ = writeln!(out, "            point3f physics:localPos0 = ({}, {}, {})", p.x, p.y, p.z);
    let _ = writeln!(out, "            quatf physics:localRot0 = ({}, {}, {}, {})", r0.w, r0.x, r0.y, r0.z);
    let _ = writeln!(out, "            point3f physics:localPos1 = (0, 0, 0)");
    let _ = writeln!(out, "            quatf physics:localRot1 = ({}, {}, {}, {})", r1.w, r1.x, r1.y, r1.z);
    let _ = writeln!(out, "            custom string x3drobotics:urdf_joint = \"{}\"", esc(&joint.name));
    let _ = writeln!(out, "            custom string x3drobotics:urdf_type = \"{}\"", joint.kind.urdf_name());
    if let Some(value) = value {
        let _ = writeln!(out, "            custom double x3drobotics:position = {value}");
    }
    if let Some(drive) = drive {
        let angular = drive == "angular";
        let unit = |v: f64| if angular { v.to_degrees() } else { v };
        let _ = writeln!(out, "            uniform token physics:axis = \"{token}\"");
        if joint.kind != JointKind::Continuous {
            if let Some(lower) = joint.limit.lower {
                let _ = writeln!(out, "            float physics:lowerLimit = {}", unit(lower));
            }
            if let Some(upper) = joint.limit.upper {
                let _ = writeln!(out, "            float physics:upperLimit = {}", unit(upper));
            }
        }
        if let Some(effort) = joint.limit.effort {
            let _ = writeln!(out, "            float drive:{drive}:physics:maxForce = {effort}");
        }
        let _ = writeln!(out, "            uniform token drive:{drive}:physics:type = \"force\"");
        let _ = writeln!(out, "            float drive:{drive}:physics:stiffness = {}", options.drive_stiffness);
        let _ = writeln!(out, "            float drive:{drive}:physics:damping = {}", options.drive_damping);
        if let Some(value) = value {
            let _ = writeln!(out, "            float drive:{drive}:physics:targetPosition = {}", unit(value));
        }
        if let Some(velocity) = joint.limit.velocity {
            let _ = writeln!(out, "            float physxJoint:maxJointVelocity = {}", unit(velocity));
        }
        if let Some(dynamics) = &joint.dynamics {
            if let Some(friction) = dynamics.friction {
                let _ = writeln!(out, "            float physxJoint:jointFriction = {friction}");
            }
            if let Some(damping) = dynamics.damping {
                let _ = writeln!(out, "            custom float x3drobotics:urdf_damping = {damping}");
            }
        }
    }
    if let Some(mimic) = &joint.mimic {
        let source = usd_identifier(&mimic.joint);
        let _ = writeln!(out, "            rel physxMimicJoint:rot{token}:referenceJoint = </{root}/joints/{source}>");
        let _ = writeln!(out, "            float physxMimicJoint:rot{token}:gearing = {}", -mimic.multiplier);
        let _ = writeln!(out, "            float physxMimicJoint:rot{token}:offset = {}", -mimic.offset);
    }
    let _ = writeln!(out, "        }}");
}

#[allow(clippy::too_many_arguments)]
fn geometry_prim(
    out: &mut String,
    name: &str,
    origin: Transform3,
    geometry: &Geometry,
    color: Option<Vec3>,
    collision: bool,
    options: &UsdExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<()> {
    let ind = "            ";
    let schemas = if collision {
        match geometry {
            Geometry::Mesh { .. } => {
                "(\n                prepend apiSchemas = [\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\"]\n            )"
            }
            _ => "(\n                prepend apiSchemas = [\"PhysicsCollisionAPI\"]\n            )",
        }
    } else {
        ""
    };
    let scale = match geometry {
        Geometry::Box { size } => Some(*size),
        Geometry::Mesh { scale, .. } if *scale != Vec3::ONE => Some(*scale),
        _ => None,
    };
    let (prim, body): (&str, String) = match geometry {
        Geometry::Box { .. } => ("Cube", format!("{ind}    double size = 1\n")),
        Geometry::Sphere { radius } => ("Sphere", format!("{ind}    double radius = {radius}\n")),
        Geometry::Cylinder { radius, length } => (
            "Cylinder",
            format!(
                "{ind}    uniform token axis = \"Z\"\n{ind}    double height = {length}\n{ind}    double radius = {radius}\n"
            ),
        ),
        Geometry::Mesh { filename, .. } => match (options.meshes, resolver) {
            (UsdMeshes::Inline, Some(resolver)) => {
                let bytes = resolver.read(filename)?;
                let format = x3d_scene::meshfile::Format::sniff(&bytes, filename)
                    .ok_or_else(|| BridgeError::asset(filename, "not a mesh format USD export can read"))?;
                let polys = x3d_scene::meshfile::read(&bytes, format).map_err(|e| BridgeError::asset(filename, e))?;
                ("Mesh", mesh_body(&polys, ind, &asset_literal(filename)?))
            }
            _ => ("Xform", format!("{ind}    custom asset x3drobotics:source = {}\n", asset_literal(filename)?)),
        },
    };
    let _ = writeln!(out, "{ind}def {prim} \"{name}\" {schemas}\n{ind}{{");
    xform_ops(out, &format!("{ind}    "), origin, scale);
    out.push_str(&body);
    if collision {
        let _ = writeln!(out, "{ind}    uniform token purpose = \"guide\"");
        if matches!(geometry, Geometry::Mesh { .. }) {
            let _ = writeln!(out, "{ind}    uniform token physics:approximation = \"convexHull\"");
        }
    } else if let Some(c) = color {
        let _ = writeln!(out, "{ind}    color3f[] primvars:displayColor = [({}, {}, {})]", c.x, c.y, c.z);
    }
    let _ = writeln!(out, "{ind}}}");
    Ok(())
}

fn mesh_body(polys: &x3d_scene::geometry::Polygons, ind: &str, source: &str) -> String {
    let mut s = String::with_capacity(polys.points.len() * 40);
    let _ = write!(s, "{ind}    point3f[] points = [");
    for (i, p) in polys.points.iter().enumerate() {
        let _ = write!(s, "{}({}, {}, {})", if i > 0 { ", " } else { "" }, p.x, p.y, p.z);
    }
    s.push_str("]\n");
    let faces: Vec<&Vec<u32>> = polys.faces.iter().filter(|f| f.len() >= 3).collect();
    let _ = write!(s, "{ind}    int[] faceVertexCounts = [");
    for (i, f) in faces.iter().enumerate() {
        let _ = write!(s, "{}{}", if i > 0 { ", " } else { "" }, f.len());
    }
    s.push_str("]\n");
    let _ = write!(s, "{ind}    int[] faceVertexIndices = [");
    let mut first = true;
    for f in &faces {
        for v in f.iter() {
            let _ = write!(s, "{}{v}", if first { "" } else { ", " });
            first = false;
        }
    }
    s.push_str("]\n");
    let _ = writeln!(
        s,
        "{ind}    uniform token orientation = \"{}\"",
        if polys.ccw { "rightHanded" } else { "leftHanded" }
    );
    let _ = writeln!(s, "{ind}    uniform token subdivisionScheme = \"none\"");
    let _ = writeln!(s, "{ind}    custom asset x3drobotics:source = {source}");
    s
}

fn xform_ops(out: &mut String, ind: &str, t: Transform3, scale: Option<Vec3>) {
    let p = t.translation;
    let q = t.rotation;
    let _ = writeln!(out, "{ind}double3 xformOp:translate = ({}, {}, {})", p.x, p.y, p.z);
    let _ = writeln!(out, "{ind}quatf xformOp:orient = ({}, {}, {}, {})", q.w, q.x, q.y, q.z);
    if let Some(s) = scale {
        let _ = writeln!(out, "{ind}float3 xformOp:scale = ({}, {}, {})", s.x, s.y, s.z);
        let _ = writeln!(
            out,
            "{ind}uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\", \"xformOp:scale\"]"
        );
    } else {
        let _ = writeln!(out, "{ind}uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:orient\"]");
    }
}

fn esc(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\r', "\\r")
}

/// A USD asset path literal `@…@`: refuse what would end it early or break the line.
fn asset_literal(path: &str) -> Result<String> {
    if path.contains('@') || path.chars().any(char::is_control) {
        return Err(BridgeError::asset(path, "asset path contains `@` or a control character"));
    }
    Ok(format!("@{path}@"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_takes_the_token_axis_onto_any_urdf_axis() {
        for axis in [Vec3::Z, -Vec3::Y, Vec3::new(0.0, 0.6, 0.8), Vec3::new(-1.0, 1.0, 1.0).normalize()] {
            let (token, align) = axis_alignment(axis);
            let base = match token {
                "X" => Vec3::X,
                "Y" => Vec3::Y,
                _ => Vec3::Z,
            };
            assert!((align * base - axis).length() < 1e-6, "{axis}");
        }
    }
}

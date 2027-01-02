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
//! - **State.** Each driven joint carries `PhysicsJointStateAPI` with its value in `pose`, so a reader that measures
//!   the two bodies against the joint frames knows the angle between them is meant.
//! - **Looks.** URDF gives a colour and nothing else; it becomes a `UsdPreviewSurface` of that colour.
//! - **Mimic.** A follower has no drive of its own. Written as `PhysxMimicJointAPI` attributes (PhysX convention:
//!   `q_follower + gearing·q_ref + offset = 0`, so `gearing = −multiplier`,
//!   `offset = −offset`). usd-core does not define that schema; Isaac Sim 4.5+ does.

use std::fmt::Write as _;

use glam::{DMat3, DQuat, DVec3, Quat, Vec3, Vec4};
use x3d_scene::geometry::Binding;

use crate::{
    assets::AssetResolver,
    dynamics::symmetric_eigen,
    error::{BridgeError, Result},
    kinematics::JointLimitPolicy,
    model::{Geometry, Joint, JointKind, Pose, RobotModel, Transform3, Visual},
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
        let _ = writeln!(
            out,
            "def Xform \"{root}\" (\n    prepend apiSchemas = [\"PhysicsArticulationRootAPI\"]\n    kind = \"component\"\n)\n{{"
        );
        let _ = writeln!(out, "    custom string x3drobotics:schema = \"{}\"", crate::x3d::SCHEMA);
        let _ = writeln!(out, "    custom string x3drobotics:urdf_name = \"{}\"", esc(&self.name));

        let looks = Looks::of(self, &root);
        looks.write(&mut out);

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
                    geometry_prim(
                        &mut out,
                        &format!("visual_{k}"),
                        visual.origin,
                        &visual.geometry,
                        &Surface::Visual(looks.path(visual)),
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
                        &Surface::Collision(&looks.contact),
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
        if joint.mimic.is_none() {
            schemas.push(format!("\"PhysicsDriveAPI:{drive}\""));
        }
        schemas.push(format!("\"PhysicsJointStateAPI:{drive}\""));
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
        if joint.mimic.is_none() {
            if let Some(effort) = joint.limit.effort {
                let _ = writeln!(out, "            float drive:{drive}:physics:maxForce = {effort}");
            }
            let _ = writeln!(out, "            uniform token drive:{drive}:physics:type = \"force\"");
            let _ = writeln!(out, "            float drive:{drive}:physics:stiffness = {}", options.drive_stiffness);
            let _ = writeln!(out, "            float drive:{drive}:physics:damping = {}", options.drive_damping);
            if let Some(value) = value {
                let _ = writeln!(out, "            float drive:{drive}:physics:targetPosition = {}", unit(value));
            }
        }
        if let Some(value) = value {
            let _ = writeln!(out, "            float state:{drive}:physics:position = {}", unit(value));
            let _ = writeln!(out, "            float state:{drive}:physics:velocity = 0");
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

/// The materials of a stage: one per colour the URDF names, and one for contact.
struct Looks {
    scope: String,
    colors: Vec<(String, Vec4)>,
    contact: String,
}

impl Looks {
    fn of(model: &RobotModel, root: &str) -> Self {
        let mut colors: Vec<(String, Vec4)> = Vec::new();
        for visual in model.links.values().flat_map(|l| &l.visuals) {
            if let Some((name, color)) = look(visual)
                && !colors.iter().any(|(n, _)| *n == name)
            {
                colors.push((name, color));
            }
        }
        let scope = format!("/{root}/Looks");
        Self { contact: format!("{scope}/contact"), scope, colors }
    }

    fn path(&self, visual: &Visual) -> Option<(String, Vec4)> {
        look(visual).map(|(name, color)| (format!("{}/{name}", self.scope), color))
    }

    fn write(&self, out: &mut String) {
        let _ = writeln!(out, "\n    def Scope \"Looks\"\n    {{");
        for (name, color) in &self.colors {
            let path = format!("{}/{name}", self.scope);
            // URDF colours are display colours; UsdPreviewSurface takes linear ones.
            let c = linear(color.truncate());
            let _ = writeln!(
                out,
                "        def Material \"{name}\"\n        {{\n            token outputs:surface.connect = <{path}/surface.outputs:surface>\n            \
                 def Shader \"surface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                \
                 color3f inputs:diffuseColor = ({}, {}, {})\n                float inputs:opacity = {}\n                \
                 float inputs:roughness = 0.5\n                token outputs:surface\n            }}\n        }}",
                c.x, c.y, c.z, color.w
            );
        }
        let _ = writeln!(
            out,
            "        def Material \"contact\" (\n            prepend apiSchemas = [\"PhysicsMaterialAPI\"]\n        )\n        {{\n            \
             float physics:staticFriction = 0.8\n            float physics:dynamicFriction = 0.6\n            float physics:restitution = 0\n        }}\n    }}"
        );
    }
}

/// The USD name and colour of a visual's material. A colour given without a name is named by its value.
fn look(visual: &Visual) -> Option<(String, Vec4)> {
    let material = visual.material.as_ref()?;
    let color = material.color?;
    let [r, g, b, a] = color.to_array().map(|v| (v * 255.0).round() as u8);
    let name = match material.name.as_deref() {
        Some(name) if !name.is_empty() => usd_identifier(name),
        _ => format!("rgba_{r:02x}{g:02x}{b:02x}{a:02x}"),
    };
    Some((if name == "contact" { "contact_look".to_owned() } else { name }, color))
}

fn linear(c: Vec3) -> Vec3 {
    Vec3::from_array(c.to_array().map(|v| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }))
}

/// What a geometry prim is for, with the material it is bound to.
enum Surface<'a> {
    Visual(Option<(String, Vec4)>),
    Collision(&'a str),
}

#[allow(clippy::too_many_arguments)]
fn geometry_prim(
    out: &mut String,
    name: &str,
    origin: Transform3,
    geometry: &Geometry,
    surface: &Surface<'_>,
    options: &UsdExportOptions,
    resolver: Option<&dyn AssetResolver>,
) -> Result<()> {
    let ind = "            ";
    let schemas = match (surface, geometry) {
        (Surface::Collision(_), Geometry::Mesh { .. }) => {
            "\"PhysicsCollisionAPI\", \"PhysicsMeshCollisionAPI\", \"MaterialBindingAPI\""
        }
        (Surface::Collision(_), _) => "\"PhysicsCollisionAPI\", \"MaterialBindingAPI\"",
        (Surface::Visual(Some(_)), _) => "\"MaterialBindingAPI\"",
        (Surface::Visual(None), _) => "",
    };
    let schemas = if schemas.is_empty() {
        String::new()
    } else {
        format!("(\n                prepend apiSchemas = [{schemas}]\n            )")
    };
    let scale = match geometry {
        Geometry::Box { size } => Some(*size),
        Geometry::Mesh { scale, .. } if *scale != Vec3::ONE => Some(*scale),
        _ => None,
    };
    let (prim, body): (&str, String) = match geometry {
        Geometry::Box { .. } => {
            ("Cube", format!("{ind}    double size = 1\n{}", extent(ind, Vec3::splat(-0.5), Vec3::splat(0.5))))
        }
        Geometry::Sphere { radius } => (
            "Sphere",
            format!("{ind}    double radius = {radius}\n{}", extent(ind, Vec3::splat(-*radius), Vec3::splat(*radius))),
        ),
        Geometry::Cylinder { radius, length } => (
            "Cylinder",
            format!(
                "{ind}    uniform token axis = \"Z\"\n{ind}    double height = {length}\n{ind}    double radius = {radius}\n{}",
                extent(ind, -Vec3::new(*radius, *radius, length / 2.0), Vec3::new(*radius, *radius, length / 2.0))
            ),
        ),
        Geometry::Mesh { filename, .. } => match (options.meshes, resolver) {
            (UsdMeshes::Inline, Some(resolver)) => {
                let bytes = resolver.read(filename)?;
                let format = x3d_scene::meshfile::Format::sniff(&bytes, filename)
                    .ok_or_else(|| BridgeError::asset(filename, "not a mesh format USD export can read"))?;
                let polys = x3d_scene::meshfile::read(&bytes, format).map_err(|e| BridgeError::asset(filename, e))?;
                ("Mesh", mesh_body(&polys, ind, filename))
            }
            _ => ("Xform", format!("{ind}    custom asset x3drobotics:source = {}\n", asset_literal(filename)?)),
        },
    };
    let _ = writeln!(out, "{ind}def {prim} \"{name}\" {schemas}\n{ind}{{");
    xform_ops(out, &format!("{ind}    "), origin, scale);
    out.push_str(&body);
    match surface {
        Surface::Collision(contact) => {
            let _ = writeln!(out, "{ind}    uniform token purpose = \"guide\"");
            if matches!(geometry, Geometry::Mesh { .. }) {
                let _ = writeln!(out, "{ind}    uniform token physics:approximation = \"convexHull\"");
            }
            let _ = writeln!(out, "{ind}    rel material:binding:physics = <{contact}>");
        }
        Surface::Visual(Some((path, c))) => {
            let _ = writeln!(out, "{ind}    color3f[] primvars:displayColor = [({}, {}, {})]", c.x, c.y, c.z);
            let _ = writeln!(out, "{ind}    rel material:binding = <{path}>");
        }
        Surface::Visual(None) => {}
    }
    let _ = writeln!(out, "{ind}}}");
    Ok(())
}

fn extent(ind: &str, low: Vec3, high: Vec3) -> String {
    format!("{ind}    float3[] extent = [({}, {}, {}), ({}, {}, {})]\n", low.x, low.y, low.z, high.x, high.y, high.z)
}

/// One normal per face corner: the file's own, or the face's.
fn corner_normals(polys: &x3d_scene::geometry::Polygons) -> Vec<Vec3> {
    let mut out = Vec::new();
    for (f, face) in polys.faces.iter().enumerate().filter(|(_, face)| face.len() >= 3) {
        let flat = || {
            // Newell's sum over the edges: the face's area vector, whatever its shape.
            let sum: Vec3 = (0..face.len())
                .map(|k| polys.points[face[k] as usize].cross(polys.points[face[(k + 1) % face.len()] as usize]))
                .sum();
            if polys.ccw { sum.normalize_or_zero() } else { -sum.normalize_or_zero() }
        };
        match &polys.normals {
            Binding::PerCorner(n) if n[f].len() == face.len() => out.extend(n[f].iter().map(|n| n.normalize_or_zero())),
            Binding::PerFace(n) => out.extend(std::iter::repeat_n(n[f].normalize_or_zero(), face.len())),
            _ => out.extend(std::iter::repeat_n(flat(), face.len())),
        }
    }
    out
}

fn mesh_body(polys: &x3d_scene::geometry::Polygons, ind: &str, source: &str) -> String {
    let mut s = String::with_capacity(polys.points.len() * 40);
    let _ = write!(s, "{ind}    point3f[] points = [");
    for (i, p) in polys.points.iter().enumerate() {
        let _ = write!(s, "{}({}, {}, {})", if i > 0 { ", " } else { "" }, p.x, p.y, p.z);
    }
    s.push_str("]\n");
    let (low, high) =
        polys.points.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(l, h), p| (l.min(*p), h.max(*p)));
    if !polys.points.is_empty() {
        s.push_str(&extent(ind, low, high));
    }
    let _ = write!(s, "{ind}    normal3f[] normals = [");
    for (i, n) in corner_normals(polys).iter().enumerate() {
        let _ = write!(s, "{}({}, {}, {})", if i > 0 { ", " } else { "" }, n.x, n.y, n.z);
    }
    let _ = writeln!(s, "] (\n{ind}        interpolation = \"faceVarying\"\n{ind}    )");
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
    let _ = writeln!(s, "{ind}    custom string x3drobotics:source = \"{}\"", esc(source));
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

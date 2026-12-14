//! Robot model → URDF text. Together with [`RobotModel::parse`] and the X3D
//! reader this closes the loop URDF → X3D → URDF; numbers use shortest
//! round-trip formatting so the model survives bit-for-bit.

use glam::{EulerRot, Quat};

use crate::model::{Geometry, RobotModel, Transform3, UrdfMaterial};

impl RobotModel {
    /// Write the model as URDF. Rotations are written as fixed-axis roll-pitch-yaw,
    /// and additionally as an exact quaternion in an `x3d_robotics:quat` attribute,
    /// which this crate's parser prefers when present so the round trip is exact.
    pub fn to_urdf(&self) -> String {
        let mut out = String::with_capacity(16_384);
        out.push_str("<?xml version=\"1.0\"?>\n");
        out.push_str(&format!("<robot name=\"{}\" xmlns:x3d_robotics=\"urn:x3d-robotics\">\n", esc(&self.name)));
        for link in self.links_in_tree_order() {
            let link = &self.links[link];
            out.push_str(&format!("  <link name=\"{}\">\n", esc(&link.name)));
            for visual in &link.visuals {
                let name = visual.name.as_ref().map_or_else(String::new, |n| format!(" name=\"{}\"", esc(n)));
                out.push_str(&format!("    <visual{name}>\n"));
                origin(&mut out, visual.origin, "      ");
                geometry(&mut out, &visual.geometry);
                if let Some(material) = &visual.material {
                    material_xml(&mut out, material);
                }
                out.push_str("    </visual>\n");
            }
            for collision in &link.collisions {
                let name = collision.name.as_ref().map_or_else(String::new, |n| format!(" name=\"{}\"", esc(n)));
                out.push_str(&format!("    <collision{name}>\n"));
                origin(&mut out, collision.origin, "      ");
                geometry(&mut out, &collision.geometry);
                out.push_str("    </collision>\n");
            }
            if let Some(inertial) = &link.inertial {
                out.push_str("    <inertial>\n");
                origin(&mut out, inertial.origin, "      ");
                out.push_str(&format!("      <mass value=\"{}\"/>\n", inertial.mass));
                let t = inertial.inertia;
                out.push_str(&format!(
                    "      <inertia ixx=\"{}\" ixy=\"{}\" ixz=\"{}\" iyy=\"{}\" iyz=\"{}\" izz=\"{}\"/>\n",
                    t.ixx, t.ixy, t.ixz, t.iyy, t.iyz, t.izz
                ));
                out.push_str("    </inertial>\n");
            }
            for raw in &link.extensions {
                out.push_str(&format!("    {raw}\n"));
            }
            out.push_str("  </link>\n");
        }
        for joint in &self.joints {
            out.push_str(&format!(
                "  <joint name=\"{}\" type=\"{}\">\n",
                esc(&joint.name),
                esc(joint.kind.urdf_name())
            ));
            origin(&mut out, joint.origin, "    ");
            out.push_str(&format!("    <parent link=\"{}\"/>\n", esc(&joint.parent)));
            out.push_str(&format!("    <child link=\"{}\"/>\n", esc(&joint.child)));
            let a = joint.axis;
            out.push_str(&format!("    <axis xyz=\"{} {} {}\"/>\n", a.x, a.y, a.z));
            let l = joint.limit;
            if l != Default::default() {
                out.push_str("    <limit");
                for (key, value) in
                    [("lower", l.lower), ("upper", l.upper), ("effort", l.effort), ("velocity", l.velocity)]
                {
                    if let Some(value) = value {
                        out.push_str(&format!(" {key}=\"{value}\""));
                    }
                }
                out.push_str("/>\n");
            }
            if let Some(mimic) = &joint.mimic {
                out.push_str(&format!(
                    "    <mimic joint=\"{}\" multiplier=\"{}\" offset=\"{}\"/>\n",
                    esc(&mimic.joint),
                    mimic.multiplier,
                    mimic.offset
                ));
            }
            if let Some(d) = &joint.dynamics {
                out.push_str("    <dynamics");
                if let Some(v) = d.damping {
                    out.push_str(&format!(" damping=\"{v}\""));
                }
                if let Some(v) = d.friction {
                    out.push_str(&format!(" friction=\"{v}\""));
                }
                for (key, value) in &d.extra {
                    out.push_str(&format!(" {}=\"{}\"", esc(key), esc(value)));
                }
                out.push_str("/>\n");
            }
            if let Some(s) = &joint.safety {
                out.push_str("    <safety_controller");
                for (key, value) in [
                    ("soft_lower_limit", s.soft_lower_limit),
                    ("soft_upper_limit", s.soft_upper_limit),
                    ("k_position", s.k_position),
                    ("k_velocity", s.k_velocity),
                ] {
                    if let Some(value) = value {
                        out.push_str(&format!(" {key}=\"{value}\""));
                    }
                }
                out.push_str("/>\n");
            }
            for raw in &joint.extensions {
                out.push_str(&format!("    {raw}\n"));
            }
            out.push_str("  </joint>\n");
        }
        for raw in &self.extensions {
            out.push_str(&format!("  {raw}\n"));
        }
        out.push_str("</robot>\n");
        out
    }
}

fn origin(out: &mut String, t: Transform3, indent: &str) {
    if t == Transform3::IDENTITY {
        return;
    }
    let p = t.translation;
    let (yaw, pitch, roll) = t.rotation.to_euler(EulerRot::ZYX);
    let q: Quat = t.rotation;
    out.push_str(&format!(
        "{indent}<origin xyz=\"{} {} {}\" rpy=\"{roll} {pitch} {yaw}\" x3d_robotics:quat=\"{} {} {} {}\"/>\n",
        p.x, p.y, p.z, q.x, q.y, q.z, q.w
    ));
}

fn geometry(out: &mut String, geometry: &Geometry) {
    out.push_str("      <geometry>");
    match geometry {
        Geometry::Box { size } => out.push_str(&format!("<box size=\"{} {} {}\"/>", size.x, size.y, size.z)),
        Geometry::Sphere { radius } => out.push_str(&format!("<sphere radius=\"{radius}\"/>")),
        Geometry::Cylinder { radius, length } => {
            out.push_str(&format!("<cylinder radius=\"{radius}\" length=\"{length}\"/>"));
        }
        Geometry::Mesh { filename, scale } => out.push_str(&format!(
            "<mesh filename=\"{}\" scale=\"{} {} {}\"/>",
            esc(filename),
            scale.x,
            scale.y,
            scale.z
        )),
    }
    out.push_str("</geometry>\n");
}

fn material_xml(out: &mut String, material: &UrdfMaterial) {
    let name = material.name.as_ref().map_or_else(String::new, |n| format!(" name=\"{}\"", esc(n)));
    out.push_str(&format!("      <material{name}>"));
    if let Some(c) = material.color {
        out.push_str(&format!("<color rgba=\"{} {} {} {}\"/>", c.x, c.y, c.z, c.w));
    }
    if let Some(texture) = &material.texture {
        out.push_str(&format!("<texture filename=\"{}\"/>", esc(texture)));
    }
    out.push_str("</material>\n");
}

fn esc(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

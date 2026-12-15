//! What a Script sees of another node through an SFNode field: its fields, their X3D types, and
//! their values now. Writes go back through the cascade like any event (see [`EventCtx::direct`]).
//!
//! [`EventCtx::direct`]: crate::runtime::EventCtx::direct

use glam::Vec3;

use crate::runtime::{AnimNode, Behaviour, List, Local, Target, Value};
use crate::scene::{LightKind, Scene};

/// A field value as a Script reads it.
#[derive(Debug, Clone, PartialEq)]
pub enum Field {
    Value(Value),
    Text(String),
    List(List),
}

/// The fields a Script can read on event-graph node `node`: (name, X3D type).
pub fn fields_of(nodes: &[AnimNode], node: u32) -> &'static [(&'static str, &'static str)] {
    match nodes.get(node as usize) {
        Some(AnimNode::Target(t)) => match t {
            Target::Transform { .. } => &[
                ("translation", "SFVec3f"),
                ("rotation", "SFRotation"),
                ("scale", "SFVec3f"),
                ("center", "SFVec3f"),
                ("scaleOrientation", "SFRotation"),
            ],
            Target::Material(_) => &[
                ("diffuseColor", "SFColor"),
                ("baseColor", "SFColor"),
                ("emissiveColor", "SFColor"),
                ("specularColor", "SFColor"),
                ("transparency", "SFFloat"),
                ("shininess", "SFFloat"),
                ("ambientIntensity", "SFFloat"),
                ("metallic", "SFFloat"),
                ("roughness", "SFFloat"),
                ("separateBackColor", "SFBool"),
                ("backDiffuseColor", "SFColor"),
                ("backEmissiveColor", "SFColor"),
                ("backSpecularColor", "SFColor"),
                ("backShininess", "SFFloat"),
                ("backAmbientIntensity", "SFFloat"),
                ("backTransparency", "SFFloat"),
            ],
            Target::Light(_) => &[
                ("color", "SFColor"),
                ("intensity", "SFFloat"),
                ("ambientIntensity", "SFFloat"),
                ("on", "SFBool"),
                ("location", "SFVec3f"),
                ("direction", "SFVec3f"),
            ],
            Target::Switch(_) => &[("whichChoice", "SFInt32")],
            Target::TextureTransform { .. } => {
                &[("translation", "SFVec2f"), ("scale", "SFVec2f"), ("center", "SFVec2f"), ("rotation", "SFFloat")]
            }
            Target::TextureTransform3D { .. } => {
                &[("translation", "SFVec3f"), ("scale", "SFVec3f"), ("center", "SFVec3f"), ("rotation", "SFRotation")]
            }
            Target::Coordinate(_) | Target::PickGeometry { .. } => &[("point", "MFVec3f")],
            Target::Pickable { .. } => &[("pickable", "SFBool")],
            Target::Text { .. } => &[
                ("string", "MFString"),
                ("maxExtent", "SFFloat"),
                ("textBounds", "SFVec2f"),
                ("lineBounds", "MFVec2f"),
            ],
            Target::Displacer { .. } => &[("weight", "SFFloat")],
            Target::GeoLocation { .. } => &[("geoCoords", "SFVec3d")],
            Target::Movie(_) => {
                &[("loop", "SFBool"), ("speed", "SFFloat"), ("startTime", "SFTime"), ("stopTime", "SFTime")]
            }
            Target::Motion(_) => &[("enabled", "SFBool"), ("loop", "SFBool"), ("frameIndex", "SFInt32")],
            Target::Pose(_) => &[("enabled", "SFBool"), ("transitionDuration", "SFTime"), ("isActive", "SFBool")],
            Target::Espdu(_) => &[
                ("translation", "SFVec3f"),
                ("rotation", "SFRotation"),
                ("marking", "SFString"),
                ("siteID", "SFInt32"),
                ("applicationID", "SFInt32"),
                ("entityID", "SFInt32"),
                ("networkMode", "SFString"),
                ("isActive", "SFBool"),
                ("geoCoords", "SFVec3d"),
                ("linearVelocity", "SFVec3f"),
            ],
            Target::Sound(_) => crate::sound::LIVE_FIELDS,
            Target::Visible(_) | Target::Shader(_) | Target::DisRadio(_) | Target::DisManager(_) => &[],
        },
        Some(AnimNode::Behaviour(Behaviour::TimeSensor { .. })) => &[
            ("startTime", "SFTime"),
            ("stopTime", "SFTime"),
            ("cycleInterval", "SFTime"),
            ("loop", "SFBool"),
            ("enabled", "SFBool"),
            ("isActive", "SFBool"),
            ("pauseTime", "SFTime"),
            ("resumeTime", "SFTime"),
            ("isPaused", "SFBool"),
        ],
        _ => &[],
    }
}

impl Scene {
    /// Field `field` of event-graph node `node` as it is now (the first instance of a DEF used twice).
    pub fn read_field(&self, nodes: &[AnimNode], node: u32, field: &str) -> Option<Field> {
        let v = |x: Value| Some(Field::Value(x));
        match nodes.get(node as usize)? {
            AnimNode::Target(t) => match t {
                Target::Transform { nodes: ids, .. } => {
                    let Local::Trs(trs) = self.nodes.get(*ids.first()? as usize)?.local else { return None };
                    match field {
                        "translation" => v(Value::Vec3(trs.translation)),
                        "rotation" => v(Value::Rotation(trs.rotation)),
                        "scale" => v(Value::Vec3(trs.scale)),
                        "center" => v(Value::Vec3(trs.center)),
                        "scaleOrientation" => v(Value::Rotation(trs.scale_orientation)),
                        _ => None,
                    }
                }
                Target::Material(ids) => {
                    let m = self.materials.get(*ids.first()? as usize)?;
                    match field {
                        "diffuseColor" | "baseColor" => v(Value::Vec3(m.diffuse)),
                        "emissiveColor" => v(Value::Vec3(m.emissive)),
                        "specularColor" => v(Value::Vec3(m.specular)),
                        "transparency" => v(Value::Float(m.transparency)),
                        "shininess" => v(Value::Float(m.shininess)),
                        "ambientIntensity" => v(Value::Float(m.ambient_intensity)),
                        "metallic" => v(Value::Float(m.pbr.as_ref()?.metallic)),
                        "roughness" => v(Value::Float(m.pbr.as_ref()?.roughness)),
                        "separateBackColor" => v(Value::Bool(m.back?.separate)),
                        "backDiffuseColor" => v(Value::Vec3(m.back?.diffuse)),
                        "backEmissiveColor" => v(Value::Vec3(m.back?.emissive)),
                        "backSpecularColor" => v(Value::Vec3(m.back?.specular)),
                        "backShininess" => v(Value::Float(m.back?.shininess)),
                        "backAmbientIntensity" => v(Value::Float(m.back?.ambient_intensity)),
                        "backTransparency" => v(Value::Float(m.back?.transparency)),
                        _ => None,
                    }
                }
                Target::Light(ids) => {
                    let l = self.lights.get(*ids.first()? as usize)?;
                    match field {
                        "color" => v(Value::Vec3(l.color)),
                        "intensity" => v(Value::Float(l.intensity)),
                        "ambientIntensity" => v(Value::Float(l.ambient_intensity)),
                        "on" => v(Value::Bool(l.on)),
                        "location" => match l.local {
                            LightKind::Point { location, .. } | LightKind::Spot { location, .. } => {
                                v(Value::Vec3(location))
                            }
                            LightKind::Directional { .. } => v(Value::Vec3(Vec3::ZERO)),
                        },
                        "direction" => match l.local {
                            LightKind::Directional { direction } | LightKind::Spot { direction, .. } => {
                                v(Value::Vec3(direction))
                            }
                            LightKind::Point { .. } => v(Value::Vec3(Vec3::NEG_Z)),
                        },
                        _ => None,
                    }
                }
                Target::Switch(ids) if field == "whichChoice" => {
                    v(Value::Int(*self.switches.get(*ids.first()? as usize)?))
                }
                Target::TextureTransform { fields, .. } => match field {
                    "translation" => v(Value::Vec2(fields.translation)),
                    "scale" => v(Value::Vec2(fields.scale)),
                    "center" => v(Value::Vec2(fields.center)),
                    "rotation" => v(Value::Float(fields.rotation)),
                    _ => None,
                },
                Target::TextureTransform3D { fields, .. } => match field {
                    "translation" => v(Value::Vec3(fields.translation)),
                    "scale" => v(Value::Vec3(fields.scale)),
                    "center" => v(Value::Vec3(fields.center)),
                    "rotation" => v(Value::Rotation(fields.rotation)),
                    _ => None,
                },
                Target::Coordinate(m) if field == "point" => {
                    let m = self.morphs.get(*m as usize)?;
                    let points = if m.points.is_empty() { m.polys.points.clone() } else { m.points.clone() };
                    Some(Field::List(List::Vec3(points)))
                }
                Target::Displacer { skin, index } if field == "weight" => {
                    v(Value::Float(self.skins.get(*skin as usize)?.displacers.get(*index as usize)?.weight))
                }
                Target::GeoLocation { coords, .. } if field == "geoCoords" => v(Value::Vec3d(*coords)),
                Target::Movie(m) => {
                    let m = self.movies.get(*m as usize)?;
                    match field {
                        "loop" => v(Value::Bool(m.looping)),
                        "speed" => v(Value::Float(m.speed as f32)),
                        "startTime" => v(Value::Time(m.start)),
                        "stopTime" => v(Value::Time(m.stop)),
                        _ => None,
                    }
                }
                Target::Pose(p) => {
                    let p = self.poses.get(*p as usize)?;
                    match field {
                        "enabled" => v(Value::Bool(p.enabled)),
                        "transitionDuration" => v(Value::Time(p.duration)),
                        "isActive" => v(Value::Bool(p.active)),
                        _ => None,
                    }
                }
                Target::Espdu(i) => out_field(self.dis.espdus.get(*i as usize)?.get(field)?),
                Target::DisRadio(i) => out_field(self.dis.radios.get(*i as usize)?.get(field)?),
                Target::DisManager(_) => None,
                Target::Sound(def) => {
                    let text = crate::sound::find(&self.sounds, def)?.fields.get(field)?.clone();
                    let ty = crate::sound::LIVE_FIELDS.iter().find(|(n, _)| *n == field)?.1;
                    Some(match ty {
                        "SFBool" => Field::Value(Value::Bool(text.trim() == "true")),
                        "SFTime" => Field::Value(Value::Time(crate::fields::double(text.trim()).unwrap_or(0.0))),
                        "SFVec3f" => {
                            let p: Vec<f32> = crate::fields::floats(&text).filter_map(Result::ok).collect();
                            Field::Value(Value::Vec3(glam::Vec3::new(
                                *p.first().unwrap_or(&0.0),
                                *p.get(1).unwrap_or(&0.0),
                                *p.get(2).unwrap_or(&0.0),
                            )))
                        }
                        "SFString" => Field::Text(text.trim().trim_matches('"').to_owned()),
                        _ => Field::Value(Value::Float(crate::fields::float(text.trim()).unwrap_or(0.0))),
                    })
                }
                Target::Motion(m) => {
                    let m = self.motions.get(*m as usize)?;
                    match field {
                        "enabled" => v(Value::Bool(m.enabled)),
                        "loop" => v(Value::Bool(m.looping)),
                        "frameIndex" => v(Value::Int(m.shown.unwrap_or(m.start_frame) as i32)),
                        _ => None,
                    }
                }
                Target::Text { layout, .. } => match field {
                    "string" => Some(Field::List(List::Str(layout.strings.clone()))),
                    "maxExtent" => v(Value::Float(layout.max_extent)),
                    "textBounds" => v(Value::Vec2(layout.bounds().0)),
                    "lineBounds" => Some(Field::List(List::Vec2(layout.bounds().1))),
                    _ => None,
                },
                _ => None,
            },
            AnimNode::Behaviour(Behaviour::TimeSensor {
                cycle, looping, start, stop, enabled, active, timing, ..
            }) => match field {
                "pauseTime" => v(Value::Time(timing.pause)),
                "resumeTime" => v(Value::Time(timing.resume)),
                "isPaused" => v(Value::Bool(timing.paused)),
                "startTime" => v(Value::Time(*start)),
                "stopTime" => v(Value::Time(*stop)),
                "cycleInterval" => v(Value::Time(*cycle)),
                "loop" => v(Value::Bool(*looping)),
                "enabled" => v(Value::Bool(*enabled)),
                "isActive" => v(Value::Bool(*active)),
                _ => None,
            },
            AnimNode::Behaviour(_) => None,
        }
    }
}

fn out_field(o: crate::dis::runtime::Out) -> Option<Field> {
    use crate::dis::runtime::Out;
    Some(match o {
        Out::V(v) => Field::Value(v),
        Out::S(s) => Field::Text(s),
        Out::L(l) => Field::List(l),
    })
}

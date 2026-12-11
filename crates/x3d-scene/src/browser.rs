//! Script Browser services that change the scene graph: `Browser.createX3DFromString`, `addChildren`,
//! `removeChildren`, `children` and `Browser.currentScene.addRootNode` / `removeRootNode`.
//!
//! 🎨 **Adding to a flattened scene.** The loader flattens X3D into draws, transform nodes and an event graph;
//! nothing keeps the X3D node tree. So a Script's `createX3DFromString(text)` is parsed into a scene of its own,
//! kept in [`Scene::created`], and adding it under a Transform *splices* it in the way an Inline is: its draws,
//! lights, transform nodes and ROUTEs join the scene under that Transform's node, and the renderer uploads the
//! scene again ([`crate::runtime::Changes::scene`]). Each splice sits behind a switch of its own, so removing
//! it hides it (and adding it back shows it) without uploading anything.
//!
//! What is not done: the `rootNodes` of a created scene go in and out together (one node stands for all of
//! them); only children that a Script added can be removed (a loaded child can be hidden with X3D 4
//! `visible`); the parent must be a Transform (or another node with Transform's fields: HAnimJoint,
//! HAnimSite, HAnimHumanoid) or the scene root; the Scripts of a created scene do not run.

use crate::Scene;
use crate::runtime::{AnimNode, Animation, Changes, Target};
use crate::scene::SwitchGuard;

/// What a Script asked: add, remove or replace (`children = …`) created scenes under a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Add,
    Remove,
    /// Remove every created scene under the node, then add these.
    Replace,
}

/// One change to the scene graph a Script asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct StructEdit {
    /// The event-graph node of the parent (a Transform), or `None` for the scene's root.
    pub parent: Option<u32>,
    pub op: Op,
    /// Indices into [`Scene::created`].
    pub created: Vec<u32>,
}

/// A scene a Script created, and where it was spliced in: (transform node, its switch).
#[derive(Debug, Clone, Default)]
pub struct Created {
    /// `None` when the text did not parse (the Script was told in the log).
    pub scene: Option<Scene>,
    pub under: Vec<(u32, u32)>,
}

/// `text` as a whole X3D document: a bare node list or a bare `<Scene>` is wrapped.
fn document(text: &str) -> String {
    if text.contains("<X3D") {
        text.to_owned()
    } else if text.contains("<Scene") {
        format!("<X3D>{text}</X3D>")
    } else {
        format!("<X3D><Scene>{text}</Scene></X3D>")
    }
}

impl Scene {
    /// Parse the scenes Scripts created this cascade and make the changes they asked for. `anim` is the event
    /// graph, out of the scene while a cascade runs.
    pub(crate) fn apply_structure(
        &mut self,
        anim: &mut Animation,
        texts: Vec<String>,
        edits: Vec<StructEdit>,
    ) -> Changes {
        let mut changes = Changes::default();
        for t in texts {
            let scene = match crate::parse_str(&document(&t)) {
                Ok(s) => Some(s),
                Err(e) => {
                    log::warn!("createX3DFromString: {e}");
                    self.report.warn(format!("createX3DFromString: {e}"));
                    None
                }
            };
            self.created.push(Created { scene, under: Vec::new() });
        }
        for e in edits {
            let parents: Vec<u32> = match e.parent {
                None => vec![0],
                Some(a) => match anim.nodes.get(a as usize) {
                    Some(AnimNode::Target(Target::Transform { nodes, .. })) => nodes.clone(),
                    _ => {
                        log::warn!("addChildren / removeChildren: {} is not a Transform", anim.names[a as usize]);
                        continue;
                    }
                },
            };
            for p in parents {
                if e.op == Op::Replace {
                    for c in &self.created {
                        for &(n, s) in &c.under {
                            if n == p {
                                self.switches[s as usize] = -1;
                                changes.switches = true;
                            }
                        }
                    }
                }
                for &k in &e.created {
                    let Some(c) = self.created.get(k as usize) else { continue };
                    let placed = c.under.iter().find(|(n, _)| *n == p).map(|&(_, s)| s);
                    match (e.op, placed) {
                        (Op::Remove, Some(s)) => self.switches[s as usize] = -1,
                        (Op::Remove, None) => continue,
                        (_, Some(s)) => self.switches[s as usize] = 0,
                        (_, None) => {
                            let Some(child) = c.scene.clone() else { continue };
                            let switch = self.switches.len() as u32;
                            self.switches.push(0);
                            let first = self.draws.len();
                            let world = self.nodes[p as usize].world;
                            // Its ROUTEs join the event graph, which is out of the scene during a cascade.
                            std::mem::swap(&mut self.animation, anim);
                            self.splice(&child, world, p, (&[], &[], None, 0), &[], "createX3DFromString");
                            std::mem::swap(&mut self.animation, anim);
                            let guard = SwitchGuard { switch, child: 0 };
                            for d in &mut self.draws[first..] {
                                d.switches = d.switches.iter().copied().chain([guard]).collect();
                            }
                            self.created[k as usize].under.push((p, switch));
                            changes.scene = true;
                            changes.transforms = true;
                            changes.lights = true;
                        }
                    }
                    changes.switches = true;
                }
            }
        }
        changes
    }
}

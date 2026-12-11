//! GeoLOD (19775-1 25.4.4): a quadtree of terrain tiles, streamed.
//!
//! 🎨 **Root, then children.** A GeoLOD shows its root tile (`rootNode`, or the file at `rootUrl`) until the
//! viewer comes close enough; then its up to four `childNUrl` files are loaded and shown instead. A child file
//! usually holds a GeoLOD of its own, so the tree refines tile by tile as the viewer flies in.
//!
//! - **When to refine.** With a `range` in the file, as the spec says: when the viewer is within `range` of
//!   `center`. Without one, by screen-space error: the root tile's error is taken as its bounding radius / 32
//!   (a tile of about 32 samples across), projected at the viewer's distance with the window's height and the
//!   field of view; past [`Scene::geo_pixel_error`] pixels (2 by default), the children are wanted.
//! - **Loading.** Children load on a thread of their own (one per GeoLOD, all of its files), so the frame never
//!   waits; until they are in, the root stays. When they arrive they are spliced in under the GeoLOD, behind
//!   a switch (child 0 the root, child 1 the children), and the renderer uploads the scene again
//!   ([`crate::runtime::Changes::scene`]). A still ([`Scene::advance_to`]) waits for them instead, so a
//!   render is the same every time. In a browser (wasm32, no threads) they load at once too.
//! - **Frames.** A tile file is drawn in the frame of the scene that loads it ([`crate::geo::GeoFrame`]),
//!   whatever GeoOrigin it names, so tiles from many files line up.
//! - Loaded children stay loaded; going back out of range shows the root again. `level_changed` is sent
//!   (0 root, 1 children). Not done: the `children` output (an MFNode), unloading.

use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use glam::Vec3;

use crate::Scene;
use crate::runtime::{AnimNode, Behaviour, Changes, Value};
use crate::scene::SwitchGuard;

/// Children of one GeoLOD being loaded: each file's scene (or why it failed), once all are read.
#[derive(Debug, Default)]
pub struct Pending {
    done: Mutex<Option<Vec<Result<Scene, String>>>>,
    ready: Condvar,
}

/// Where a GeoLOD's children are.
#[derive(Debug, Clone, Default)]
pub enum Tiles {
    /// Not asked for yet.
    #[default]
    Idle,
    /// Loading on another thread.
    Loading(Arc<Pending>),
    /// Spliced in (behind child 1 of the GeoLOD's switch).
    Ready,
    /// Every file failed (reported once), or there are none: the root stays.
    Failed,
}

/// One GeoLOD.
#[derive(Debug, Clone)]
pub struct GeoLod {
    /// The transform node it sits in: `center` and `radius` are in its space.
    pub node: u32,
    /// Index into [`Scene::switches`]: 0 shows the root, 1 the children.
    pub switch: u32,
    pub center: Vec3,
    /// `range`, when the file gives one; otherwise screen-space error decides.
    pub range: Option<f32>,
    /// The root tile's bounding radius (for screen-space error).
    pub radius: f32,
    /// Each child's candidate files, in order (child1Url … child4Url).
    pub urls: Vec<Vec<PathBuf>>,
    pub tiles: Tiles,
    /// The level shown: 0 the root, 1 the children.
    pub level: i32,
    /// The GeoLOD whose child file this one came from: it refines only while that one shows its children.
    pub parent: Option<u32>,
}

impl Pending {
    fn finish(&self, scenes: Vec<Result<Scene, String>>) {
        *self.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(scenes);
        self.ready.notify_all();
    }

    /// The scenes, if they are in; with `wait`, block until they are.
    fn take(&self, wait: bool) -> Option<Vec<Result<Scene, String>>> {
        let mut g = self.done.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while wait && g.is_none() {
            g = self.ready.wait(g).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        g.take()
    }
}

/// Load every child file of one GeoLOD in `frame`.
fn load_children(urls: &[Vec<PathBuf>], frame: Option<crate::geo::GeoFrame>) -> Vec<Result<Scene, String>> {
    urls.iter()
        .map(|candidates| {
            let Some(path) = candidates.iter().find(|p| p.is_file()) else {
                return Err(format!("no file among {candidates:?}"));
            };
            crate::parse::load_tile(path, frame).map_err(|e| format!("{}: {e}", path.display()))
        })
        .collect()
}

impl Scene {
    /// Whether the scene has GeoLODs (hosts then call [`Scene::set_view`] every frame, so they see the viewer).
    pub fn has_geo_lods(&self) -> bool {
        !self.geo_lods.is_empty()
    }

    /// Choose each GeoLOD's level for where the viewer is (or, before a host said, where the first viewpoint
    /// stands), start loading the children it now wants, and splice in children that have arrived. With
    /// `wait`, loads finish before this returns (stills). Returns what changed and the `level_changed` events
    /// to send (event-graph node, field, value).
    pub(crate) fn step_geo_lods(&mut self, wait: bool) -> (Changes, Vec<(u32, &'static str, Value)>) {
        let mut changes = Changes::default();
        let mut events = Vec::new();
        let (eye, fov) = match (self.animation.viewer, self.viewpoints.first()) {
            (Some(v), vp) => (v.position, vp.map_or(std::f32::consts::FRAC_PI_4, |vp| vp.field_of_view)),
            (None, Some(vp)) => (vp.position, vp.field_of_view),
            (None, None) => return (changes, events),
        };
        let height = if self.viewport_px.y > 0.0 { self.viewport_px.y } else { 720.0 };
        let pixels_per_radian = height / (2.0 * (fov * 0.5).tan().max(1e-3));
        // Splicing appends GeoLODs (a tile's own): they are looked at in this same pass.
        let mut i = 0;
        while i < self.geo_lods.len() {
            let lod = &self.geo_lods[i];
            let shown = lod.parent.is_none_or(|p| self.geo_lods[p as usize].level == 1);
            let world = self.nodes[lod.node as usize].world;
            let center = world.transform_point3(lod.center);
            let distance = eye.distance(center).max(1e-3);
            let px = if self.geo_pixel_error > 0.0 { self.geo_pixel_error } else { 2.0 };
            let want = shown
                && match lod.range {
                    Some(r) => distance < r,
                    None => {
                        let scale = world.x_axis.truncate().length().max(1e-6);
                        lod.radius * scale / 32.0 / distance * pixels_per_radian > px
                    }
                };
            if want && matches!(lod.tiles, Tiles::Idle) {
                self.start_loading(i, wait);
            }
            if let Tiles::Loading(p) = &self.geo_lods[i].tiles {
                let p = Arc::clone(p);
                if let Some(scenes) = p.take(wait) {
                    changes.merge(self.splice_children(i, scenes));
                }
            }
            let lod = &mut self.geo_lods[i];
            let level = i32::from(want && matches!(lod.tiles, Tiles::Ready));
            if level != lod.level {
                lod.level = level;
                self.switches[lod.switch as usize] = level;
                changes.switches = true;
                let source = self.animation.nodes.iter().position(
                    |n| matches!(n, AnimNode::Behaviour(Behaviour::GeoLod { index }) if *index as usize == i),
                );
                if let Some(s) = source {
                    events.push((s as u32, "level", Value::Int(level)));
                }
            }
            i += 1;
        }
        (changes, events)
    }

    fn start_loading(&mut self, i: usize, wait: bool) {
        let lod = &mut self.geo_lods[i];
        if lod.urls.is_empty() {
            lod.tiles = Tiles::Failed;
            return;
        }
        let pending = Arc::new(Pending::default());
        let (urls, frame) = (lod.urls.clone(), self.geo);
        lod.tiles = Tiles::Loading(Arc::clone(&pending));
        if wait || cfg!(target_arch = "wasm32") {
            pending.finish(load_children(&urls, frame));
            return;
        }
        let worker = Arc::clone(&pending);
        let theirs = urls.clone();
        let spawned = std::thread::Builder::new()
            .name("x3d-geolod".into())
            .spawn(move || worker.finish(load_children(&theirs, frame)));
        if spawned.is_err() {
            pending.finish(load_children(&urls, frame));
        }
    }

    /// Splice the children of GeoLOD `i` in behind child 1 of its switch.
    fn splice_children(&mut self, i: usize, scenes: Vec<Result<Scene, String>>) -> Changes {
        let mut changes = Changes::default();
        let (node, switch) = (self.geo_lods[i].node, self.geo_lods[i].switch);
        let mut any = false;
        for s in scenes {
            let child = match s {
                Ok(c) => c,
                Err(e) => {
                    log::warn!("GeoLOD: {e}");
                    self.report.warn(format!("GeoLOD: {e}"));
                    continue;
                }
            };
            let first = self.draws.len();
            let first_lod = self.geo_lods.len();
            let world = self.nodes[node as usize].world;
            self.splice(&child, world, node, (&[], &[], None, 0), &[], "GeoLOD");
            for l in &mut self.geo_lods[first_lod..] {
                l.parent = l.parent.or(Some(i as u32));
            }
            let guard = SwitchGuard { switch, child: 1 };
            for d in &mut self.draws[first..] {
                d.switches = d.switches.iter().copied().chain([guard]).collect();
            }
            any = true;
        }
        self.geo_lods[i].tiles = if any { Tiles::Ready } else { Tiles::Failed };
        if any {
            changes.scene = true;
            changes.transforms = true;
            changes.lights = true;
        }
        changes
    }
}

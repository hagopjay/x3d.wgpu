//! Inline at run time (19775-1 9.4.2) and the LoadSensors that watch it (9.4.3).
//!
//! Every Inline the loader meets is a *slot*: where its content goes (parent node, placement, the light
//! scopes, clip planes and sensors around it) and what is there now. `load` and `url` are inputOutput, so
//! the content can come and go while the scene runs:
//!
//! - **Load** (`load` TRUE, or `url` set while loaded): the file is read and spliced in as a fresh copy
//!   ([`Scene::splice`]), its draws behind a switch of their own. Content loaded again is read from its file,
//!   so state set on an earlier copy is gone.
//! - **Unload** (`load` FALSE): the copy's switch hides its draws, its event-graph nodes become
//!   [`Behaviour::Unloaded`] and its routes (its own, and those through IMPORT) are dropped.
//! - **Timing**: changes asked for in a cascade are made after it, so new content is in place from the next
//!   one (the reading x3d-cpp's spec models take).
//! - **IMPORT** (9.2.5): `<IMPORT inlineDEF AS>` is a node of its own, [`Behaviour::Import`]. Its ROUTEs are
//!   copied onto the exported node of whichever copy is loaded, and dropped with it.
//! - **LoadSensor**: reports when everything it watches has loaded (isLoaded TRUE, progress 1, loadTime) or
//!   one child has failed (isLoaded FALSE), at the cascade after the load; a child with `load` FALSE holds
//!   the outcome back, and unloading reports nothing.
//!
//! An unloaded copy's memory is kept (its draws hidden): a long session that loads and unloads often grows.

use std::path::PathBuf;

use glam::Mat4;

use crate::runtime::{AnimNode, Behaviour, Route};
use crate::scene::{Scene, SwitchGuard};

/// Whether a slot's content is in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadState {
    /// Nothing asked for (`load` FALSE), or unloaded.
    #[default]
    Idle,
    Ok,
    Failed,
}

/// The copy of an Inline's file in place now.
#[derive(Debug, Clone, PartialEq)]
pub struct Copy {
    /// Its event-graph nodes.
    pub anims: std::ops::Range<u32>,
    /// The switch its draws sit behind (0 shown, -1 hidden).
    pub switch: u32,
    /// Exported names (EXPORT … AS) → its event-graph node.
    pub exports: Vec<(String, u32)>,
}

/// One Inline: where its content goes and what is there now.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    pub urls: Vec<String>,
    /// The folder its urls are relative to (none for a scene parsed from a string).
    pub dir: Option<PathBuf>,
    pub load: bool,
    pub state: LoadState,
    pub copy: Option<Copy>,
    pub parent: u32,
    pub place: Mat4,
    pub scopes: Vec<u32>,
    pub clips: Vec<u32>,
    pub anchor: Option<u32>,
    pub layer: u32,
    pub sensors: Vec<crate::pointer::SensorRef>,
}

/// A change asked of a slot in a cascade, made after it.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    Load(bool),
    Url(Vec<String>),
}

/// What a LoadSensor watches: an Inline slot, or a url object read at load (a texture, a sound…).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Watched {
    Slot(u32),
    Fixed(bool),
}

/// A LoadSensor's outcome for children in these states: `Some(true)` all loaded, `Some(false)` one failed,
/// `None` not yet (a child not asked to load).
pub fn outcome(states: impl IntoIterator<Item = LoadState>) -> Option<bool> {
    let mut all = true;
    for s in states {
        match s {
            LoadState::Failed => return Some(false),
            LoadState::Idle => all = false,
            LoadState::Ok => {}
        }
    }
    all.then_some(true)
}

impl Scene {
    /// The state of each thing a LoadSensor watches.
    pub(crate) fn watched_states(&self, watch: &[Watched]) -> Vec<LoadState> {
        watch
            .iter()
            .map(|w| match *w {
                Watched::Slot(s) => self.inlines.get(s as usize).map_or(LoadState::Failed, |s| s.state),
                Watched::Fixed(true) => LoadState::Ok,
                Watched::Fixed(false) => LoadState::Failed,
            })
            .collect()
    }

    /// Read slot `i`'s file and splice it in. `false` when no url gives a scene.
    pub(crate) fn load_slot(&mut self, i: usize) -> bool {
        let slot = &self.inlines[i];
        let Some(dir) = slot.dir.clone() else { return false };
        let found = slot.urls.iter().filter(|u| !u.contains("://")).map(|u| dir.join(u)).find(|p| p.is_file());
        let Some(path) = found else { return false };
        // A `.glb` reloads as its triangles, as at first load (`crate::parse::glb_scene`).
        let loaded = if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            match std::fs::read(&path) {
                Ok(b) => crate::parse::glb_scene(&path.to_string_lossy(), &b),
                Err(e) => {
                    self.report.warn(format!("Inline {}: {e}", path.display()));
                    return false;
                }
            }
        } else {
            crate::load(&path)
        };
        let child = match loaded {
            Ok(c) => c,
            Err(e) => {
                self.report.warn(format!("Inline {}: {e}", path.display()));
                return false;
            }
        };
        let name = path.file_name().map_or_else(|| path.display().to_string(), |f| f.to_string_lossy().into_owned());
        self.splice_slot(i, &child, &name);
        true
    }

    /// Splice `child` in as slot `i`'s copy, behind a switch of its own, and connect its IMPORTs.
    pub(crate) fn splice_slot(&mut self, i: usize, child: &Scene, name: &str) {
        let s = self.inlines[i].clone();
        let (first_draw, first_anim) = (self.draws.len(), self.animation.nodes.len() as u32);
        self.splice(child, s.place, s.parent, (&s.scopes, &s.clips, s.anchor, s.layer), &s.sensors, name);
        let switch = self.switches.len() as u32;
        self.switches.push(0);
        let guard = SwitchGuard { switch, child: 0 };
        for d in &mut self.draws[first_draw..] {
            d.switches = d.switches.iter().copied().chain([guard]).collect();
        }
        let end = self.animation.nodes.len() as u32;
        let names = &self.animation.names;
        let exports = (child.exports.iter())
            .filter_map(|(alias, local)| {
                let at = (first_anim..end).find(|&a| names[a as usize] == *local)?;
                Some((alias.clone(), at))
            })
            .collect();
        self.inlines[i].copy = Some(Copy { anims: first_anim..end, switch, exports });
        self.connect_imports(i);
    }

    /// Copy the ROUTEs of the IMPORTs of slot `i` onto its loaded copy's exported nodes.
    pub(crate) fn connect_imports(&mut self, i: usize) {
        let Some(copy) = &self.inlines[i].copy else { return };
        let target = |anim: &crate::runtime::Animation, n: u32| -> Option<u32> {
            match &anim.nodes[n as usize] {
                AnimNode::Behaviour(Behaviour::Import { slot, name }) if *slot as usize == i => {
                    copy.exports.iter().find(|(a, _)| a == name).map(|e| e.1)
                }
                _ => None,
            }
        };
        let anim = &self.animation;
        let extra: Vec<Route> = anim
            .routes
            .iter()
            .filter_map(|r| {
                let (from, to) = (target(anim, r.from), target(anim, r.to));
                (from.is_some() || to.is_some()).then(|| Route {
                    from: from.unwrap_or(r.from),
                    to: to.unwrap_or(r.to),
                    ..r.clone()
                })
            })
            .collect();
        self.animation.routes.extend(extra);
    }

    /// Hide slot `i`'s copy, put its event-graph nodes to sleep and drop the routes that touch them.
    pub(crate) fn unload_slot(&mut self, i: usize) {
        let Some(copy) = self.inlines[i].copy.take() else { return };
        self.switches[copy.switch as usize] = -1;
        for a in copy.anims.clone() {
            self.animation.nodes[a as usize] = AnimNode::Behaviour(Behaviour::Unloaded);
        }
        let gone = |n: u32| copy.anims.contains(&n);
        self.animation.routes.retain(|r| !gone(r.from) && !gone(r.to));
    }

    /// Make the changes the last cascade asked of Inlines. Returns whether anything was loaded or unloaded,
    /// and marks the LoadSensors watching a slot that was loaded to report at the next cascade.
    pub(crate) fn apply_inline_requests(&mut self) -> bool {
        let mut asked: Vec<(u32, Request)> = Vec::new();
        for n in &mut self.animation.nodes {
            if let AnimNode::Behaviour(Behaviour::Inline { slots, requests, .. }) = n {
                for r in std::mem::take(requests) {
                    asked.extend(slots.iter().map(|&s| (s, r.clone())));
                }
            }
        }
        if asked.is_empty() {
            return false;
        }
        let mut loaded: Vec<u32> = Vec::new();
        for (s, r) in asked {
            let i = s as usize;
            let Some(slot) = self.inlines.get_mut(i) else { continue };
            let reload = match r {
                // A TRUE to loaded content asks for what is there: it stays, with its state.
                Request::Load(true) if slot.load => false,
                Request::Load(true) => {
                    slot.load = true;
                    true
                }
                Request::Load(false) => {
                    slot.load = false;
                    slot.state = LoadState::Idle;
                    self.unload_slot(i);
                    false
                }
                // A url set while nothing is loaded is kept for the next TRUE.
                Request::Url(urls) => {
                    slot.urls = urls;
                    slot.load
                }
            };
            if reload {
                self.unload_slot(i);
                let ok = self.load_slot(i);
                self.inlines[i].state = if ok { LoadState::Ok } else { LoadState::Failed };
                loaded.push(s);
            }
        }
        for n in &mut self.animation.nodes {
            if let AnimNode::Behaviour(Behaviour::LoadSensor { watch, pending, enabled, .. }) = n {
                if *enabled && watch.iter().any(|w| matches!(w, Watched::Slot(s) if loaded.contains(s))) {
                    *pending = true;
                }
            }
        }
        self.update_worlds();
        true
    }
}

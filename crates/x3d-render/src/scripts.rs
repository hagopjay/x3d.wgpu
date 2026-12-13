//! The scene's Scripts as the hosts run them: ECMAScript (feature `ecmascript`, on by default) through
//! [`x3d_scene::ecmascript::JsHost`]. Without the feature, or with no ECMAScript Script in the scene,
//! [`Scripts::advance`] is just [`Scene::advance`].

use std::path::Path;

use x3d_scene::Scene;
use x3d_scene::runtime::Changes;

/// The scripts of one scene, made when it loads (their `initialize()` runs then).
#[derive(Debug, Default)]
pub struct Scripts {
    #[cfg(feature = "ecmascript")]
    js: Option<x3d_scene::ecmascript::JsHost>,
}

impl Scripts {
    /// Load `scene`'s scripts. A `.js` url is read relative to `dir` (none: only inline code runs).
    #[cfg_attr(not(feature = "ecmascript"), allow(unused_variables))]
    pub fn new(scene: &Scene, dir: Option<&Path>) -> Self {
        #[cfg(feature = "ecmascript")]
        {
            if !scene.scripts.iter().any(x3d_scene::ScriptDecl::is_ecmascript) {
                return Self::default();
            }
            let dir: Option<std::path::PathBuf> = dir.map(Path::to_path_buf);
            let js = x3d_scene::ecmascript::JsHost::new(scene, |url| {
                let url = url.trim();
                // Local files only, next to the scene.
                if url.contains("://") || url.starts_with('/') {
                    return None;
                }
                std::fs::read(dir.as_ref()?.join(url)).ok()
            });
            Self { js: Some(js) }
        }
        #[cfg(not(feature = "ecmascript"))]
        Self::default()
    }

    /// [`Scene::advance`] with the scripts running.
    pub fn advance(&mut self, scene: &mut Scene, t: f64) -> Changes {
        #[cfg(feature = "ecmascript")]
        if let Some(js) = &mut self.js {
            return scene.advance_with(t, Some(js));
        }
        scene.advance(t)
    }

    /// [`Scene::advance_to`] with the scripts running.
    pub fn advance_to(&mut self, scene: &mut Scene, t: f64) -> Changes {
        #[cfg(feature = "ecmascript")]
        if let Some(js) = &mut self.js {
            return scene.advance_to_with(t, Some(js));
        }
        scene.advance_to(t)
    }

    /// What the scripts printed and their errors, oldest first.
    pub fn log(&self) -> &[String] {
        #[cfg(feature = "ecmascript")]
        if let Some(js) = &self.js {
            return &js.log;
        }
        &[]
    }
}

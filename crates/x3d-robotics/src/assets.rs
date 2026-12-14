use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use crate::error::{BridgeError, Result};

/// Pluggable source for URDF mesh and texture assets. Implement this trait for
/// package indexes, virtual filesystems, content-addressed stores, or remote asset
/// caches; the bridge itself never performs implicit network access.
pub trait AssetResolver {
    fn read(&self, uri: &str) -> Result<Vec<u8>>;
}

/// Filesystem resolver for relative paths, `file://` URIs, and ROS-style
/// `package://package/path` URIs.
#[derive(Clone, Debug)]
pub struct FileAssetResolver {
    base_dir: PathBuf,
    package_roots: BTreeMap<String, PathBuf>,
}

impl FileAssetResolver {
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self { base_dir: base_dir.into(), package_roots: BTreeMap::new() }
    }

    /// Register a package root (usually the package's `share/<package>` directory).
    pub fn add_package_root(&mut self, package: impl Into<String>, root: impl Into<PathBuf>) {
        self.package_roots.insert(package.into(), root.into());
    }

    /// Builder-style package root registration.
    pub fn with_package_root(mut self, package: impl Into<String>, root: impl Into<PathBuf>) -> Self {
        self.add_package_root(package, root);
        self
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    fn path_for(&self, uri: &str) -> Result<PathBuf> {
        if let Some(rest) = uri.strip_prefix("package://") {
            let (package, relative) =
                rest.split_once('/').ok_or_else(|| BridgeError::asset(uri, "expected package://<package>/<path>"))?;
            let Some(root) = self.package_roots.get(package) else {
                return Err(BridgeError::asset(uri, format!("package `{package}` has no registered root")));
            };
            let relative_path = Path::new(relative);
            if relative_path.is_absolute()
                || relative_path.components().any(|component| {
                    matches!(component, std::path::Component::ParentDir | std::path::Component::Prefix(_))
                })
            {
                return Err(BridgeError::asset(uri, "package asset paths must stay within their registered root"));
            }
            Ok(root.join(relative_path))
        } else if let Some(path) = uri.strip_prefix("file://") {
            Ok(PathBuf::from(path))
        } else if uri.contains("://") {
            Err(BridgeError::asset(uri, "remote URLs are not fetched implicitly"))
        } else {
            let path = Path::new(uri);
            Ok(if path.is_absolute() { path.to_owned() } else { self.base_dir.join(path) })
        }
    }
}

impl AssetResolver for FileAssetResolver {
    fn read(&self, uri: &str) -> Result<Vec<u8>> {
        let path = self.path_for(uri)?;
        fs::read(&path).map_err(|source| BridgeError::asset(uri, format!("{}: {source}", path.display())))
    }
}

/// In-memory resolver useful for tests, embedded resources, and application asset
/// registries. Keys are the exact URI strings present in the URDF.
#[derive(Clone, Debug, Default)]
pub struct MemoryAssetResolver {
    assets: BTreeMap<String, Vec<u8>>,
}

impl MemoryAssetResolver {
    pub fn insert(&mut self, uri: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        self.assets.insert(uri.into(), bytes.into());
    }

    pub fn with_asset(mut self, uri: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.insert(uri, bytes);
        self
    }
}

impl AssetResolver for MemoryAssetResolver {
    fn read(&self, uri: &str) -> Result<Vec<u8>> {
        self.assets
            .get(uri)
            .cloned()
            .ok_or_else(|| BridgeError::asset(uri, "not present in the in-memory asset registry"))
    }
}

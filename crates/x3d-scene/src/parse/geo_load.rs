//! Loading the Geospatial nodes (see [`crate::geo`] for the frames and conversions).

use glam::{DVec3, Mat4, Quat, Vec2, Vec3};
use roxmltree::{Document, Node};

use super::{Loader, NodeExt, Result, elements};
use crate::geo::{GeoFrame, GeoSystem, Kind};
use crate::geometry::{Binding, Polygons};
use crate::runtime::{Local, TransformNode};
use crate::scene::Viewpoint;

/// The first three numbers of an attribute.
fn first3(text: &str) -> Option<DVec3> {
    let v: Vec<f64> =
        crate::fields::tokens(text).take(3).map(str::parse).collect::<std::result::Result<_, _>>().ok()?;
    (v.len() == 3).then(|| DVec3::new(v[0], v[1], v[2]))
}

fn system_of(n: Node<'_, '_>) -> std::result::Result<GeoSystem, String> {
    let args: Vec<String> = n.field_or("geoSystem", Vec::new()).map_err(|e| e.to_string())?;
    GeoSystem::parse(&args)
}

/// The frame a document is drawn in: around its first GeoOrigin, or else around its first geospatial
/// coordinate with the up there as +Y (`true`: no GeoOrigin, an approximation the loader reports).
pub(super) fn initial_frame(doc: &Document<'_>) -> Option<(GeoFrame, bool)> {
    if let Some(o) = doc.descendants().find(|n| n.has_tag_name("GeoOrigin") && n.attribute("USE").is_none()) {
        let sys = system_of(o).unwrap_or_default();
        let c = o.attribute("geoCoords").and_then(first3).unwrap_or(DVec3::ZERO);
        let y_up = o.field_or("rotateYUp", false).unwrap_or(false);
        return Some((GeoFrame::new(sys.to_geocentric(c), y_up), false));
    }
    // Content first; a viewpoint's or interpolator's coordinates only when nothing else has any.
    const CONTENT: &[(&str, &str)] = &[
        ("GeoLocation", "geoCoords"),
        ("GeoTransform", "geoCenter"),
        ("GeoElevationGrid", "geoGridOrigin"),
        ("GeoCoordinate", "point"),
        ("GeoLOD", "center"),
    ];
    const OTHERS: &[(&str, &str)] =
        &[("GeoViewpoint", "position"), ("GeoPositionInterpolator", "keyValue"), ("GeoProximitySensor", "geoCenter")];
    for table in [CONTENT, OTHERS] {
        for n in doc.descendants().filter(|n| n.attribute("USE").is_none()) {
            let Some(&(_, field)) = table.iter().find(|(name, _)| n.has_tag_name(*name)) else { continue };
            let Some(c) = n.attribute(field).and_then(first3) else { continue };
            let sys = system_of(n).unwrap_or_default();
            return Some((GeoFrame::new(sys.to_geocentric(c), true), true));
        }
    }
    None
}

impl<'a, 'i> Loader<'a, 'i> {
    /// The frame this load draws geospatial coordinates in.
    pub(super) fn geo_frame(&self) -> GeoFrame {
        self.inline.geo.unwrap_or(GeoFrame { origin: DVec3::ZERO, rotate: glam::DMat3::IDENTITY })
    }

    /// A node's `geoSystem`; a bad one is reported and `"GD" "WE"` used.
    pub(super) fn geo_system(&mut self, n: Node<'a, 'i>) -> GeoSystem {
        system_of(n).unwrap_or_else(|e| {
            self.scene.report.warn(format!("{}: {e}; using GD WE", n.label()));
            GeoSystem::default()
        })
    }

    /// An SFVec3d field of `n` in its `geoSystem`, as geocentric metres.
    pub(super) fn geo_point(&mut self, n: Node<'a, 'i>, field: &str, default: DVec3) -> Result<DVec3> {
        let sys = self.geo_system(n);
        Ok(sys.to_geocentric(n.field_or(field, default)?))
    }

    /// A GeoCoordinate's points in the scene's frame.
    pub(super) fn geo_coordinate(&self, c: Node<'a, 'i>) -> Result<Vec<Vec3>> {
        let sys = system_of(c).map_err(|e| c.invalid(e))?;
        let frame = self.geo_frame();
        let points: Vec<DVec3> = c.field_or("point", Vec::new())?;
        Ok(points.into_iter().map(|p| frame.to_scene(sys.to_geocentric(p))).collect())
    }

    /// GeoLocation: its children stand at `geoCoords`, +Y up, −Z north. `geoCoords` events move it
    /// ([`crate::runtime::Target::GeoLocation`]).
    pub(super) fn geo_location(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let gc = self.geo_point(n, "geoCoords", DVec3::ZERO)?;
        let local = self.geo_frame().local_matrix(gc);
        let world = world * local;
        let id = self.scene.nodes.len() as u32;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Fixed(local), world });
        self.used_as(n, id);
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        result
    }

    /// GeoTransform: a Transform in the local frame at `geoCenter` (it turns and scales about that point).
    /// Two transform nodes: the fixed frame, then the Transform fields, which events can change.
    pub(super) fn geo_transform(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let gc = self.geo_point(n, "geoCenter", DVec3::ZERO)?;
        let frame = self.geo_frame().local_matrix(gc);
        let fixed = self.scene.nodes.len() as u32;
        let at = world * frame;
        self.scene.nodes.push(TransformNode { parent: Some(self.node()), local: Local::Fixed(frame), world: at });
        let trs = super::trs_of(n)?;
        let world = at * trs.matrix();
        let id = fixed + 1;
        self.scene.nodes.push(TransformNode { parent: Some(fixed), local: Local::Trs(trs), world });
        self.used_as(n, id);
        self.node_stack.push(id);
        let result = self.children(n, world, depth);
        self.node_stack.pop();
        result
    }

    /// GeoViewpoint: placed at `position`, turned by `orientation` from the local frame there (so the default
    /// looks north, level). The first one sets the navigation speed from its elevation (25.4.8: elevation / 10).
    pub(super) fn geo_viewpoint(&mut self, n: Node<'a, 'i>, world: Mat4) -> Result<()> {
        if self.layer != 0 {
            self.scene.report.approximated("GeoViewpoint in a layer (not used)");
            return Ok(());
        }
        let sys = self.geo_system(n);
        let coords: DVec3 = n.field_or("position", DVec3::new(0.0, 0.0, 100_000.0))?;
        let gc = sys.to_geocentric(coords);
        let frame = self.geo_frame();
        let at = world * frame.local_matrix(gc);
        let (_, turn, position) = at.to_scale_rotation_translation();
        let orientation = (turn * n.field_or("orientation", Quat::IDENTITY)?).normalize();
        let elevation = sys.elevation(coords).max(1.0) as f32;
        let center_of_rotation = match n.attribute("centerOfRotation") {
            Some(_) => {
                world.transform_point3(frame.to_scene(sys.to_geocentric(n.field_or("centerOfRotation", DVec3::ZERO)?)))
            }
            // The spec's default (0 0 0) is somewhere in the ocean: look at what is ahead instead.
            None => position + orientation * Vec3::NEG_Z * elevation,
        };
        let index = self.scene.viewpoints.len() as u32;
        if index == 0 {
            self.geo_speed = Some(elevation / 10.0 * n.field_or("speedFactor", 1.0f32)?.max(0.0));
        }
        self.used_as(n, index);
        let description = n.attribute("description").unwrap_or_default().to_owned();
        self.scene.viewpoints.push(Viewpoint {
            description,
            def: n.attribute("DEF").unwrap_or_default().to_owned(),
            displayed: self.viewpoint_groups.iter().all(|(_, shown)| *shown),
            position,
            orientation,
            field_of_view: n.field_or("fieldOfView", Viewpoint::default().field_of_view)?,
            ortho: None,
            center_of_rotation,
            jump: n.field_or("jump", true)?,
        });
        Ok(())
    }

    /// GeoElevationGrid: heights over a grid of latitude / longitude (or northing / easting) steps from its
    /// south-west corner, each point placed on the ellipsoid, so a big grid curves with the Earth.
    pub(super) fn geo_elevation_grid(&mut self, g: Node<'a, 'i>) -> Result<Polygons> {
        let sys = system_of(g).map_err(|e| g.invalid(e))?;
        let nx = g.field_or::<i32>("xDimension", 0)?.max(0) as usize;
        let nz = g.field_or::<i32>("zDimension", 0)?.max(0) as usize;
        let dx: f64 = g.field_or("xSpacing", 1.0)?;
        let dz: f64 = g.field_or("zSpacing", 1.0)?;
        let y_scale: f64 = f64::from(g.field_or("yScale", 1.0f32)?);
        let origin: DVec3 = g.field_or("geoGridOrigin", DVec3::ZERO)?;
        let mut heights: Vec<f64> = g.field_or("height", Vec::new())?;
        if heights.len() < nx * nz {
            self.scene.report.warn(format!(
                "{}: {} heights for a {nx}×{nz} grid; the missing ones are 0",
                g.label(),
                heights.len()
            ));
            heights.resize(nx * nz, 0.0);
        }
        // Step i along longitude / easting, j along latitude / northing, in the order the system writes them.
        let step = |i: usize, j: usize| -> DVec3 {
            let (x, z) = (i as f64 * dx, j as f64 * dz);
            match sys.kind {
                Kind::Geodetic { longitude_first: true } | Kind::Utm { easting_first: true, .. } => {
                    DVec3::new(x, z, 0.0)
                }
                _ => DVec3::new(z, x, 0.0),
            }
        };
        if sys.kind == Kind::Geocentric {
            return Err(g.invalid("a GeoElevationGrid needs GD or UTM coordinates, not GC"));
        }
        let frame = self.geo_frame();
        let points: Vec<Vec3> = (0..nz)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .map(|(i, j)| {
                let mut c = origin + step(i, j);
                c.z = origin.z + heights[i + j * nx] * y_scale;
                frame.to_scene(sys.to_geocentric(c))
            })
            .collect();
        let id = |i: usize, j: usize| (i + j * nx) as u32;
        // North is −Z in the local frame, so this winding faces up (ElevationGrid's, mirrored).
        let faces: Vec<Vec<u32>> = (0..nz.saturating_sub(1))
            .flat_map(|j| (0..nx.saturating_sub(1)).map(move |i| (i, j)))
            .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
            .collect();
        let has_tex = elements(g)
            .any(|c| c.attribute("containerField") == Some("texCoord") || c.name().starts_with("TextureCoordinate"));
        let mut polys = self.finish_polygons(
            g,
            points,
            faces.clone(),
            &super::Indices::default(),
            g.field_or("creaseAngle", 0.0)?,
        )?;
        if !has_tex {
            // ElevationGrid's default: s along x (east), t along z (north), 0 to 1 over the grid.
            let (sx, sz) = ((nx.max(2) - 1) as f32, (nz.max(2) - 1) as f32);
            let st = |k: u32| {
                let (i, j) = (k as usize % nx.max(1), k as usize / nx.max(1));
                Vec2::new(i as f32 / sx, j as f32 / sz).extend(0.0)
            };
            polys.texcoords = Binding::PerCorner(faces.iter().map(|f| f.iter().map(|&k| st(k)).collect()).collect());
        }
        Ok(polys)
    }

    /// The files a url field names, in order (relative to the scene's folder; web urls are not fetched).
    fn geo_urls(&self, n: Node<'a, 'i>, field: &str) -> Result<Vec<std::path::PathBuf>> {
        let urls: Vec<String> = n.field_or(field, Vec::new())?;
        let Some(dir) = self.dir else { return Ok(Vec::new()) };
        Ok(urls.iter().filter(|u| !u.contains("://")).map(|u| dir.join(u)).collect())
    }

    /// GeoLOD: its root (`rootNode` children, or the `rootUrl` file) behind child 0 of a switch of its own; its
    /// children are streamed in later behind child 1 ([`crate::geolod`]).
    pub(super) fn geo_lod(&mut self, n: Node<'a, 'i>, world: Mat4, depth: usize) -> Result<()> {
        let gc = self.geo_point(n, "center", DVec3::ZERO)?;
        let center = world.inverse().transform_point3(self.geo_frame().to_scene(gc));
        let range: Option<f32> = n.field("range")?;
        let switch = self.scene.switches.len() as u32;
        self.scene.switches.push(0);
        let guard = crate::scene::SwitchGuard { switch, child: 0 };
        let first = self.scene.draws.len();
        self.switch_guards.push(guard);
        let mut result = elements(n).try_for_each(|c| self.visit(c, world, depth + 1));
        self.switch_guards.pop();
        let root_files = self.geo_urls(n, "rootUrl")?;
        if result.is_ok() && !root_files.is_empty() {
            match root_files.iter().find(|p| p.is_file()) {
                Some(path) => {
                    let mark = self.scene.draws.len();
                    let path = path.canonicalize().unwrap_or_else(|_| path.clone());
                    self.inline.stack.push(path.clone());
                    let loaded = super::load_file(&path, self.opts, self.inline);
                    self.inline.stack.pop();
                    match loaded {
                        Ok(child) => {
                            let node = self.node();
                            self.scene.splice(&child, world, node, (&[], &[], None, self.layer), &[], "GeoLOD rootUrl");
                            for d in &mut self.scene.draws[mark..] {
                                d.switches = d.switches.iter().copied().chain([guard]).collect();
                            }
                        }
                        Err(e) if !self.opts.strict => self.scene.report.warn(format!("{}: rootUrl: {e}", n.label())),
                        Err(e) => result = Err(e),
                    }
                }
                None => self.scene.report.warn(format!("{}: no rootUrl file among {root_files:?}", n.label())),
            }
        }
        result?;
        let bounds = self.scene.draws[first..]
            .iter()
            .map(crate::scene::Draw::world_bounds)
            .fold(crate::scene::Aabb::EMPTY, crate::scene::Aabb::union);
        let scale = world.x_axis.truncate().length().max(1e-6);
        let radius = if bounds.is_empty() { range.unwrap_or(1000.0) } else { bounds.size().length() * 0.5 / scale };
        let mut urls = Vec::new();
        for k in 1..=4 {
            let files = self.geo_urls(n, &format!("child{k}Url"))?;
            if !files.is_empty() {
                urls.push(files);
            }
        }
        if urls.is_empty() && n.attribute("child1Url").is_some() && self.dir.is_none() {
            self.scene.report.unsupported("GeoLOD children (no folder: the scene was parsed from a string)");
        }
        let index = self.scene.geo_lods.len() as u32;
        self.scene.geo_lods.push(crate::geolod::GeoLod {
            node: self.node(),
            switch,
            center,
            range,
            radius,
            urls,
            tiles: crate::geolod::Tiles::Idle,
            level: 0,
            parent: None,
        });
        self.geo_lod_ids.insert(n.id(), index);
        Ok(())
    }
}

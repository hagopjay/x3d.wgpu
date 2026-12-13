//! X3D Geospatial (19775-1 clause 25): spatial reference frames, kept in f64.
//!
//! 🎨 **Three ways to name a place.** A `geoSystem` says how a node's coordinates are written:
//! - **GD**, geodetic: latitude and longitude in degrees and elevation in metres above an ellipsoid
//!   (`"GD" "WE"` = WGS84; `longitude_first` swaps the first two).
//! - **UTM**: northing, easting (metres) and elevation in one of 60 zones (`"UTM" "Z10"`, `"S"` for the
//!   southern hemisphere, `easting_first` swaps the first two).
//! - **GC**, geocentric: metres from the centre of the Earth, +Z through the north pole, +X through
//!   longitude 0 (WGS84).
//!
//! Every coordinate goes through geocentric, in f64. A scene is then drawn in a frame around one point,
//! its [`GeoFrame`]: geocentric metres minus that point, so f32 positions near it keep their precision.
//! The point is the scene's GeoOrigin; a scene without one is placed around its first geospatial
//! coordinate, with the local up there as +Y (the renderer's cameras assume +Y is up).
//!
//! Each place also has a **local frame** (19775-1 25.2.4): +X east, +Y up (the ellipsoid's normal) and −Z
//! toward the north pole. GeoLocation and GeoTransform put their children in it, and GeoViewpoint's
//! `orientation` turns from it.
//!
//! UTM uses Krüger's series to third order in the third flattening (Karney 2011, eq. 35–36), well under
//! a millimetre inside a zone.

use glam::{DMat3, DMat4, DVec3, Mat4, Quat, Vec3};

/// The Geospatial nodes this crate reads.
pub const GEO_NODES: &[&str] = &[
    "GeoOrigin",
    "GeoLocation",
    "GeoTransform",
    "GeoViewpoint",
    "GeoElevationGrid",
    "GeoLOD",
    "GeoMetadata",
    "GeoCoordinate",
    "GeoPositionInterpolator",
    "GeoProximitySensor",
    "GeoTouchSensor",
];

/// An Earth model: semi-major axis `a` (metres) and flattening `f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ellipsoid {
    pub a: f64,
    pub f: f64,
}

/// 19775-1 table 25.3: code, semi-major axis, inverse flattening.
const ELLIPSOIDS: &[(&str, f64, f64)] = &[
    ("AA", 6_377_563.396, 299.324_964_6),
    ("AM", 6_377_340.189, 299.324_964_6),
    ("AN", 6_378_160.0, 298.25),
    ("BN", 6_377_483.865, 299.152_812_8),
    ("BR", 6_377_397.155, 299.152_812_8),
    ("CC", 6_378_206.4, 294.978_698_2),
    ("CD", 6_378_249.145, 293.465),
    ("EA", 6_377_276.345, 300.801_7),
    ("EB", 6_377_298.556, 300.801_7),
    ("EC", 6_377_301.243, 300.801_7),
    ("ED", 6_377_295.664, 300.801_7),
    ("EE", 6_377_304.063, 300.801_7),
    ("EF", 6_377_309.613, 300.801_7),
    ("FA", 6_378_155.0, 298.3),
    ("HE", 6_378_200.0, 298.3),
    ("HO", 6_378_270.0, 297.0),
    ("ID", 6_378_160.0, 298.247),
    ("IN", 6_378_388.0, 297.0),
    ("KA", 6_378_245.0, 298.3),
    ("RF", 6_378_137.0, 298.257_222_101),
    ("SA", 6_378_160.0, 298.25),
    ("WD", 6_378_135.0, 298.26),
    ("WE", 6_378_137.0, 298.257_223_563),
];

impl Ellipsoid {
    pub const WGS84: Self = Self { a: 6_378_137.0, f: 1.0 / 298.257_223_563 };

    pub fn from_code(code: &str) -> Option<Self> {
        ELLIPSOIDS.iter().find(|(c, ..)| *c == code).map(|&(_, a, inv_f)| Self { a, f: 1.0 / inv_f })
    }

    /// First eccentricity squared.
    pub fn e2(&self) -> f64 {
        self.f * (2.0 - self.f)
    }

    /// Geodetic latitude, longitude (radians) and height → geocentric.
    pub fn to_geocentric(&self, lat: f64, lon: f64, h: f64) -> DVec3 {
        let e2 = self.e2();
        let n = self.a / (1.0 - e2 * lat.sin().powi(2)).sqrt();
        DVec3::new((n + h) * lat.cos() * lon.cos(), (n + h) * lat.cos() * lon.sin(), (n * (1.0 - e2) + h) * lat.sin())
    }

    /// Geocentric → geodetic latitude, longitude (radians) and height. Iterates Bowring's form; the height
    /// formula holds at the poles too.
    pub fn to_geodetic(&self, p: DVec3) -> (f64, f64, f64) {
        let e2 = self.e2();
        let r = p.x.hypot(p.y);
        let lon = p.y.atan2(p.x);
        let mut lat = p.z.atan2(r * (1.0 - e2));
        for _ in 0..8 {
            let n = self.a / (1.0 - e2 * lat.sin().powi(2)).sqrt();
            let h = r * lat.cos() + p.z * lat.sin() - self.a * self.a / n;
            let next = p.z.atan2(r * (1.0 - e2 * n / (n + h)));
            let done = (next - lat).abs() < 1e-14;
            lat = next;
            if done {
                break;
            }
        }
        let n = self.a / (1.0 - e2 * lat.sin().powi(2)).sqrt();
        let h = r * lat.cos() + p.z * lat.sin() - self.a * self.a / n;
        (lat, lon, h)
    }
}

/// How coordinates are written.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// Latitude, longitude (degrees), elevation; or longitude first.
    Geodetic {
        longitude_first: bool,
    },
    /// Northing, easting, elevation in `zone` (1–60); or easting first.
    Utm {
        zone: u8,
        south: bool,
        easting_first: bool,
    },
    Geocentric,
}

/// A `geoSystem` value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoSystem {
    pub kind: Kind,
    pub ellipsoid: Ellipsoid,
}

impl Default for GeoSystem {
    /// `"GD" "WE"`.
    fn default() -> Self {
        Self { kind: Kind::Geodetic { longitude_first: false }, ellipsoid: Ellipsoid::WGS84 }
    }
}

impl GeoSystem {
    /// Read a `geoSystem` MFString. Arguments match case-sensitively, in any order after the first
    /// (19775-1 25.2.2); an unknown one is an error (the caller reports it and uses what it can).
    pub fn parse(args: &[String]) -> Result<Self, String> {
        // `geoSystem='GD WE'` (no quotes) reads as one string.
        let words: Vec<&str> = args.iter().flat_map(|a| a.split_whitespace()).collect();
        let Some((&first, rest)) = words.split_first() else { return Ok(Self::default()) };
        let kind = match first {
            "GD" | "GDC" => Kind::Geodetic { longitude_first: false },
            "UTM" => Kind::Utm { zone: 0, south: false, easting_first: false },
            "GC" | "GCC" => Kind::Geocentric,
            other => return Err(format!("geoSystem {other:?} (GD, UTM or GC)")),
        };
        let mut sys = Self { kind, ..Self::default() };
        for &w in rest {
            match (&mut sys.kind, w) {
                (_, "WGS84") => {} // elevations relative to the geoid: not modelled, the ellipsoid is used
                (Kind::Geodetic { longitude_first }, "longitude_first") => *longitude_first = true,
                (Kind::Geodetic { longitude_first }, "latitude_first") => *longitude_first = false,
                (Kind::Utm { easting_first, .. }, "easting_first") => *easting_first = true,
                (Kind::Utm { easting_first, .. }, "northing_first") => *easting_first = false,
                (Kind::Utm { south, .. }, "S") => *south = true,
                (Kind::Utm { zone, .. }, z) if z.starts_with('Z') => match z[1..].parse::<u8>() {
                    Ok(n @ 1..=60) => *zone = n,
                    _ => return Err(format!("UTM zone {z:?} (Z1 to Z60)")),
                },
                (Kind::Geocentric, _) => return Err(format!("geoSystem GC takes no argument ({w:?})")),
                (_, code) => match Ellipsoid::from_code(code) {
                    Some(e) => sys.ellipsoid = e,
                    None => return Err(format!("geoSystem argument {code:?}")),
                },
            }
        }
        if let Kind::Utm { zone: 0, .. } = sys.kind {
            return Err("UTM without a zone (\"Z1\" to \"Z60\")".to_owned());
        }
        Ok(sys)
    }

    /// A coordinate written in this system → geocentric metres.
    pub fn to_geocentric(&self, c: DVec3) -> DVec3 {
        match self.kind {
            Kind::Geodetic { longitude_first } => {
                let (lat, lon) = if longitude_first { (c.y, c.x) } else { (c.x, c.y) };
                self.ellipsoid.to_geocentric(lat.to_radians(), lon.to_radians(), c.z)
            }
            Kind::Utm { zone, south, easting_first } => {
                let (northing, easting) = if easting_first { (c.y, c.x) } else { (c.x, c.y) };
                let (lat, lon) = utm_inverse(&self.ellipsoid, zone, south, easting, northing);
                self.ellipsoid.to_geocentric(lat, lon, c.z)
            }
            Kind::Geocentric => c,
        }
    }

    /// Geocentric metres → a coordinate written in this system.
    pub fn from_geocentric(&self, p: DVec3) -> DVec3 {
        match self.kind {
            Kind::Geodetic { longitude_first } => {
                let (lat, lon, h) = self.ellipsoid.to_geodetic(p);
                let (lat, lon) = (lat.to_degrees(), lon.to_degrees());
                if longitude_first { DVec3::new(lon, lat, h) } else { DVec3::new(lat, lon, h) }
            }
            Kind::Utm { zone, south, easting_first } => {
                let (lat, lon, h) = self.ellipsoid.to_geodetic(p);
                let (easting, northing) = utm_forward(&self.ellipsoid, zone, south, lat, lon);
                if easting_first { DVec3::new(easting, northing, h) } else { DVec3::new(northing, easting, h) }
            }
            Kind::Geocentric => p,
        }
    }

    /// Height above the ellipsoid of a coordinate in this system (for GeoViewpoint's speed).
    pub fn elevation(&self, c: DVec3) -> f64 {
        match self.kind {
            Kind::Geocentric => Ellipsoid::WGS84.to_geodetic(c).2,
            _ => c.z,
        }
    }
}

const UTM_K0: f64 = 0.9996;
const UTM_E0: f64 = 500_000.0;
const UTM_N0_SOUTH: f64 = 10_000_000.0;

/// Krüger's series coefficients for an ellipsoid: (A, α, β, δ).
fn kruger(e: &Ellipsoid) -> (f64, [f64; 3], [f64; 3], [f64; 3]) {
    let n = e.f / (2.0 - e.f);
    let (n2, n3) = (n * n, n * n * n);
    let a = e.a / (1.0 + n) * (1.0 + n2 / 4.0 + n2 * n2 / 64.0);
    let alpha = [n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0, 13.0 * n2 / 48.0 - 3.0 * n3 / 5.0, 61.0 * n3 / 240.0];
    let beta = [n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0, n2 / 48.0 + n3 / 15.0, 17.0 * n3 / 480.0];
    let delta = [2.0 * n - 2.0 * n2 / 3.0 - 2.0 * n3, 7.0 * n2 / 3.0 - 8.0 * n3 / 5.0, 56.0 * n3 / 15.0];
    (a, alpha, beta, delta)
}

fn central_meridian(zone: u8) -> f64 {
    (f64::from(zone) * 6.0 - 183.0).to_radians()
}

/// Latitude, longitude (radians) → UTM easting, northing in `zone`.
pub fn utm_forward(e: &Ellipsoid, zone: u8, south: bool, lat: f64, lon: f64) -> (f64, f64) {
    let (a, alpha, ..) = kruger(e);
    let n = e.f / (2.0 - e.f);
    let k = 2.0 * n.sqrt() / (1.0 + n);
    let dl = lon - central_meridian(zone);
    let t = (lat.sin().atanh() - k * (k * lat.sin()).atanh()).sinh();
    let xi = t.atan2(dl.cos());
    let eta = (dl.sin() / (1.0 + t * t).sqrt()).atanh();
    let (mut x, mut y) = (eta, xi);
    for (j, al) in alpha.iter().enumerate() {
        let m = 2.0 * (j + 1) as f64;
        x += al * (m * xi).cos() * (m * eta).sinh();
        y += al * (m * xi).sin() * (m * eta).cosh();
    }
    (UTM_E0 + UTM_K0 * a * x, if south { UTM_N0_SOUTH } else { 0.0 } + UTM_K0 * a * y)
}

/// UTM easting, northing in `zone` → latitude, longitude (radians).
pub fn utm_inverse(e: &Ellipsoid, zone: u8, south: bool, easting: f64, northing: f64) -> (f64, f64) {
    let (a, _, beta, delta) = kruger(e);
    let xi = (northing - if south { UTM_N0_SOUTH } else { 0.0 }) / (UTM_K0 * a);
    let eta = (easting - UTM_E0) / (UTM_K0 * a);
    let (mut xp, mut ep) = (xi, eta);
    for (j, b) in beta.iter().enumerate() {
        let m = 2.0 * (j + 1) as f64;
        xp -= b * (m * xi).sin() * (m * eta).cosh();
        ep -= b * (m * xi).cos() * (m * eta).sinh();
    }
    let chi = (xp.sin() / ep.cosh()).asin();
    let mut lat = chi;
    for (j, d) in delta.iter().enumerate() {
        lat += d * (2.0 * (j + 1) as f64 * chi).sin();
    }
    (lat, central_meridian(zone) + ep.sinh().atan2(xp.cos()))
}

/// The local frame at a geocentric point, as geocentric directions: east, up (the WGS84 normal) and south
/// (X3D's +X, +Y, +Z there).
pub fn local_axes(p: DVec3) -> DMat3 {
    let (lat, lon, _) = Ellipsoid::WGS84.to_geodetic(p);
    let east = DVec3::new(-lon.sin(), lon.cos(), 0.0);
    let up = DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin());
    DMat3::from_cols(east, up, east.cross(up))
}

/// Where a scene is drawn: geocentric metres around `origin`, turned by `rotate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoFrame {
    /// Geocentric.
    pub origin: DVec3,
    /// Geocentric directions → scene directions: the identity, or (rotateYUp) the inverse of the local
    /// axes at `origin`, so up there is +Y.
    pub rotate: DMat3,
}

impl GeoFrame {
    /// A frame around `origin`; with `y_up`, turned so the local up there is +Y.
    pub fn new(origin: DVec3, y_up: bool) -> Self {
        let rotate = if y_up { local_axes(origin).transpose() } else { DMat3::IDENTITY };
        Self { origin, rotate }
    }

    /// Geocentric → scene, in f64.
    pub fn to_scene_f64(&self, gc: DVec3) -> DVec3 {
        self.rotate * (gc - self.origin)
    }

    /// Geocentric → scene.
    pub fn to_scene(&self, gc: DVec3) -> Vec3 {
        self.to_scene_f64(gc).as_vec3()
    }

    /// Scene → geocentric.
    pub fn to_geocentric(&self, p: DVec3) -> DVec3 {
        self.rotate.transpose() * p + self.origin
    }

    /// The local frame at a geocentric point, in scene space: its columns are east, up and south, and it
    /// stands at the point (GeoLocation's and GeoTransform's matrix).
    pub fn local_matrix(&self, gc: DVec3) -> Mat4 {
        let axes = self.rotate * local_axes(gc);
        DMat4::from_cols(
            axes.x_axis.extend(0.0),
            axes.y_axis.extend(0.0),
            axes.z_axis.extend(0.0),
            self.to_scene_f64(gc).extend(1.0),
        )
        .as_mat4()
    }

    /// The turn from scene axes to the local frame at a geocentric point.
    pub fn local_rotation(&self, gc: DVec3) -> Quat {
        glam::DQuat::from_mat3(&(self.rotate * local_axes(gc))).as_quat().normalize()
    }
}

/// A GeoPositionInterpolator: keys and geospatial key values, blended linearly in the values' own system
/// (25.4.7: "performed within the specified spatial reference frame").
#[derive(Debug, Clone, PartialEq)]
pub struct GeoInterpolator {
    pub key: Vec<f32>,
    pub values: Vec<DVec3>,
    pub system: GeoSystem,
    pub frame: GeoFrame,
}

impl GeoInterpolator {
    /// The value at `fraction`: in the system, and placed in the scene's frame.
    pub fn at(&self, fraction: f32) -> Option<(DVec3, Vec3)> {
        let n = self.key.len().min(self.values.len());
        if n == 0 {
            return None;
        }
        let k = &self.key[..n];
        let c = if fraction <= k[0] {
            self.values[0]
        } else if fraction >= k[n - 1] {
            self.values[n - 1]
        } else {
            let i = k.partition_point(|&x| x <= fraction).max(1);
            let span = k[i] - k[i - 1];
            let t = if span > 0.0 { f64::from((fraction - k[i - 1]) / span) } else { 0.0 };
            self.values[i - 1].lerp(self.values[i], t)
        };
        Some((c, self.frame.to_scene(self.system.to_geocentric(c))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sys(s: &[&str]) -> GeoSystem {
        GeoSystem::parse(&s.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn geodetic_round_trips_and_hits_known_points() {
        let gd = GeoSystem::default();
        // On the equator at the prime meridian: one semi-major axis out along +X.
        let p = gd.to_geocentric(DVec3::new(0.0, 0.0, 0.0));
        assert!((p - DVec3::new(6_378_137.0, 0.0, 0.0)).length() < 1e-6);
        // The north pole: the semi-minor axis along +Z.
        let b = 6_378_137.0 * (1.0 - 1.0 / 298.257_223_563);
        assert!((gd.to_geocentric(DVec3::new(90.0, 0.0, 0.0)) - DVec3::new(0.0, 0.0, b)).length() < 1e-6);
        for c in
            [DVec3::new(37.7749, -122.4194, 52.0), DVec3::new(-33.86, 151.21, 1200.5), DVec3::new(89.9, 10.0, -5.0)]
        {
            let back = gd.from_geocentric(gd.to_geocentric(c));
            assert!((back - c).abs().max_element() < 1e-7, "{c} -> {back}");
        }
    }

    #[test]
    fn utm_matches_published_points_and_round_trips() {
        // Karney's (GeographicLib GeoConvert) value: 40°N 105°W → zone 13, 500000 E, 4427757.219 N.
        let e = Ellipsoid::WGS84;
        let (east, north) = utm_forward(&e, 13, false, 40f64.to_radians(), (-105f64).to_radians());
        assert!((east - 500_000.0).abs() < 1e-3 && (north - 4_427_757.219).abs() < 2e-3, "{east} {north}");
        let utm = sys(&["UTM", "Z10"]);
        let gd = GeoSystem::default();
        let sf = DVec3::new(37.7749, -122.4194, 10.0);
        let n_e = utm.from_geocentric(gd.to_geocentric(sf));
        let back = gd.from_geocentric(utm.to_geocentric(n_e));
        assert!((back - sf).abs().max_element() < 1e-8, "{back}");
        let south = sys(&["UTM", "Z56", "S", "easting_first"]);
        let syd = DVec3::new(-33.86, 151.21, 0.0);
        let en = south.from_geocentric(gd.to_geocentric(syd));
        assert!(en.y > 6_000_000.0 && en.x > 300_000.0, "{en}");
        assert!((gd.from_geocentric(south.to_geocentric(en)) - syd).abs().max_element() < 1e-8);
    }

    #[test]
    fn geo_system_arguments() {
        assert_eq!(sys(&["GD", "WE", "longitude_first"]).kind, Kind::Geodetic { longitude_first: true });
        assert_eq!(sys(&["GD IN"]).ellipsoid.a, 6_378_388.0);
        assert!(GeoSystem::parse(&["UTM".to_owned()]).is_err());
        assert!(GeoSystem::parse(&["XY".to_owned()]).is_err());
        assert_eq!(sys(&[]), GeoSystem::default());
    }

    #[test]
    fn the_local_frame_is_east_up_south() {
        let gd = GeoSystem::default();
        // At (0°, 0°): east is +Y geocentric, up +X, north +Z.
        let axes = local_axes(gd.to_geocentric(DVec3::ZERO));
        assert!((axes.x_axis - DVec3::Y).length() < 1e-12);
        assert!((axes.y_axis - DVec3::X).length() < 1e-12);
        assert!((axes.z_axis + DVec3::Z).length() < 1e-12);
        // A Y-up frame around a place puts it at the origin with up along +Y.
        let here = gd.to_geocentric(DVec3::new(45.0, 7.0, 0.0));
        let f = GeoFrame::new(here, true);
        assert!(f.to_scene(here).length() < 1e-6);
        let above = gd.to_geocentric(DVec3::new(45.0, 7.0, 100.0));
        assert!((f.to_scene(above) - Vec3::new(0.0, 100.0, 0.0)).length() < 1e-4);
        let north = gd.to_geocentric(DVec3::new(45.001, 7.0, 0.0));
        let n = f.to_scene(north);
        assert!(n.z < -100.0 && n.x.abs() < 1e-3, "north is −Z: {n}");
        assert!((f.local_matrix(here).transform_vector3(Vec3::Y) - Vec3::Y).length() < 1e-6);
    }
}

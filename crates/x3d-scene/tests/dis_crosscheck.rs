//! The Rust DIS codec and dead reckoning against the live DIS demo's JavaScript (which was itself checked against
//! opendis 1.1.0 and open-dis 1.3.6). The fixture is made by `tools/dis/make_js_fixture.mjs`.

use glam::DVec3;
use x3d_scene::dis::codec::{Pdu, decode, encode};
use x3d_scene::dis::dr::{State, angle_between, euler_to_matrix, extrapolate, rows};

fn fixture() -> serde_json::Value {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dis-js.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn v3(v: &serde_json::Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}

#[test]
fn pdus_written_by_the_javascript_codec_decode_and_re_encode_octet_for_octet() {
    let f = fixture();
    let pdus = f["pdus"].as_array().unwrap();
    assert_eq!(pdus.len(), 40);
    for p in pdus {
        let bytes = unhex(p["hex"].as_str().unwrap());
        let pdu = decode(&bytes).unwrap();
        let h = pdu.header();
        assert_eq!(u64::from(h.pdu_type), p["type"].as_u64().unwrap());
        assert_eq!(u64::from(h.version), p["version"].as_u64().unwrap());
        assert_eq!(usize::from(h.length), bytes.len());
        match &pdu {
            Pdu::EntityState(e) => {
                assert_eq!(u64::from(e.id.entity), p["entity"].as_u64().unwrap());
                assert_eq!(e.marking, p["marking"].as_str().unwrap());
                // serde_json parses floats to within an ulp, not exactly; the octet check below is the exact one.
                assert!(e.location.distance(v3(&p["location"])) < 1e-6);
                assert_eq!(u64::from(e.dead_reckoning.algorithm), p["algorithm"].as_u64().unwrap());
                let values: Vec<f64> =
                    p["parameters"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                assert!(e.parameters.iter().zip(&values).all(|(v, w)| (f64::from(v.value) - w).abs() < 1e-12));
                assert_eq!(e.parameters.len(), values.len());
            }
            Pdu::Transmitter(t) => {
                assert_eq!(t.frequency, p["frequency"].as_u64().unwrap());
                assert!(t.antenna_location.distance(v3(&p["location"])) < 1e-6);
            }
            Pdu::Signal(s) => {
                let data: Vec<u8> = p["data"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
                assert_eq!(s.data, data);
            }
            Pdu::Receiver(r) => assert_eq!(u64::from(r.id.entity), p["entity"].as_u64().unwrap()),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(encode(&pdu).unwrap(), bytes, "octet-identical re-encoding of type {}", h.pdu_type);
    }
}

#[test]
fn dead_reckoning_agrees_with_the_javascript_to_a_nanometre() {
    let f = fixture();
    let cases = f["dr"].as_array().unwrap();
    assert_eq!(cases.len(), 90);
    for c in cases {
        let s = &c["state"];
        let o = &s["orientation"];
        let (psi, theta, phi) = (o["psi"].as_f64().unwrap(), o["theta"].as_f64().unwrap(), o["phi"].as_f64().unwrap());
        let state = State {
            algorithm: s["algorithm"].as_u64().unwrap() as u8,
            location: v3(&s["location"]),
            velocity: v3(&s["linearVelocity"]),
            acceleration: v3(&s["linearAcceleration"]),
            angular_velocity: v3(&s["angularVelocity"]),
            orientation: euler_to_matrix(psi, theta, phi),
        };
        let m0: Vec<f64> = c["matrix0"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert!(angle_between(state.orientation, rows(m0.try_into().unwrap())) < 1e-15);
        let pose = extrapolate(&state, c["t"].as_f64().unwrap());
        let d = pose.location.distance(v3(&c["location"]));
        assert!(d < 1e-9, "algorithm {}: {d} m", state.algorithm);
        let m: Vec<f64> = c["matrix"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert!(angle_between(pose.orientation, rows(m.try_into().unwrap())) < 1e-12, "algorithm {}", state.algorithm);
    }
}

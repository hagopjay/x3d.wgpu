//! Smoke test for the shipped compute-field scene and its routed WGSL Script.
use x3d_render::{Backend, Gpu, compute::ComputeHost};

#[test]
fn field_script_dispatches_and_moves_particles() {
    let gpu = match Gpu::headless(Backend::Auto) {
        Ok(gpu) => gpu,
        Err(e) => {
            assert!(std::env::var("CI").is_err(), "CI requires a GPU: {e}");
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let source = include_str!("../../../scenes/compute-field/field.x3d");
    let shader = include_str!("../../../scenes/compute-field/flow.wgsl");
    let mut scene = x3d_scene::parse_str(source).unwrap();
    let mut host =
        ComputeHost::new(&gpu.device, &gpu.queue, &scene, |url| (url == "flow.wgsl").then(|| shader.to_owned()));
    assert_eq!(host.running(), 1, "{:?}", host.receipt);
    let before = host.read("Flow", "positions").unwrap();
    for i in 0..10 {
        scene.advance_with(f64::from(i) / 60.0, Some(&mut host));
    }
    assert!(host.dispatches("Flow") > 0);
    let after = host.read("Flow", "positions").unwrap();
    assert_eq!(before.len(), after.len());
    assert!(after.iter().all(|x| x.is_finite()));
    assert!(before.iter().zip(after.iter()).any(|(a, b)| (a - b).abs() > 1e-6));
}

# GaussianSplats as 3D Gaussian splats (S6 rung D0)

x3d.wgpu now draws X3D 4.1 `GaussianSplats` the way 3DGS renderers do (`crates/x3d-render/src/gauss.rs`, `shaders/gauss.wgsl`):
- each Gaussian's covariance R S Sᵀ Rᵀ is projected (J W Σ Wᵀ Jᵀ + 0.3 px²);
- it is drawn as a 3σ quad;
- α = min(0.99, opacity · exp(−½ dᵀ Σ'⁻¹ d)), discarded below 1/255;
- splats and clouds are sorted back to front on the CPU each frame and blended premultiplied "over".

These are the conventions of Kerbl et al. (2023), and the ones X_ITE uses.

**The additive glow stays** for gravity clouds (masses as `MetadataFloat`) and for clouds that ask for it (`MetadataString name='draw' value='"additive"'`).

**Fixed on the way:** `orientations` is read as the quaternion x y z w that X3D 4.1 declares (`MFQuaternion`; X_ITE and glTF agree). It was read as an axis-angle before.

## Witness (2026-12-02)

### Cross-engine

Receipt: `docs/receipts/s6-d0-gauss-2026-12-02.json`.
- **Scene:** a 4,924-splat figure baked to one cloud per pose, five poses, 512 × 512.
- **Engines:**
  - X_ITE 16.6.0 on the `.x3d` (headless Chromium, SwiftShader);
  - Babylon.js 9.32.0 on the same cloud as glTF `KHR_gaussian_splatting`, written by the x3d.nVidia Splat Rosetta;
  - x3d.wgpu on the `.x3d` (Apple M3, Metal).
- **Rule, declared before the run:** at each pose, x3d.wgpu's mean absolute difference (MAD) to the nearer reference must be ≤ 1.5 × MAD(X_ITE, Babylon).

| | X_ITE ↔ Babylon (the floor) | x3d.wgpu ↔ X_ITE | x3d.wgpu ↔ Babylon |
|---|---|---|---|
| MAD per channel, 5 poses | 0.187–0.200 | **0.015–0.017** | 0.189–0.201 |
| share of pixels off by > 8/255 | 1.2–1.3 % | ≤ 0.02 % | 1.2–1.3 % |
| IoU of drawn pixels | 0.975–0.979 | 0.998 | 0.975–0.979 |

**Controls, each breaking the same bound:**
- **scales written as ln(scale):** 298–581× the bound;
- **drawn unsorted:** 1.8–2.5×;
- **quaternions written w x y z:** **1.6–1.7×**. This is the weakest control, because the splats are only 2–4× anisotropic and most of the frame is black. The sharp orientation check is the unit test below.

**Kinematics:** the same figure on an H-Anim-driven rig, each limb alone. x3d.wgpu's pixel centroids sit within 1.76 px of forward kinematics (tolerance 4 px), the same as X_ITE's.

### In this repo

`crates/x3d-render/tests/gauss.rs`:
- **Orientation:** a long splat turned 30° about the view axis is drawn at **30.00°**, from image moments. Written w x y z (the control), it is drawn at 0.00°.
- **Depth order:** a near red splat covers a far blue one in either file order, and across two clouds. Drawn unsorted (the control), one order shows blue.
- **Footprint:** a round splat is drawn 100 px wide, against 99.4 px predicted (3σ, with σ = f·s/d and the 0.3 px² low-pass).

## Not done

- **Spherical harmonics above degree 0.** View-dependent colour is not drawn yet; SH degree 1–3 clouds show their base colour.
- **The sort is on the CPU, every frame.** A GPU radix sort is needed for large clouds. Not measured yet on 200k+ splats.
- **HDR and sRGB targets** blend in linear light, so partly covered pixels differ slightly from X_ITE there. The witness used the plain 8-bit target, which blends display values as X_ITE does.
- **`HAnimHumanoid` is not loaded by x3d.wgpu.** The figure's rig is plain Transforms. X_ITE 16.6.0 and 16.7.0 do not draw splats under H-Anim either (see the S6 D3 notes).

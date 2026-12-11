//! Weighted-blended order-independent transparency (McGuire and Bavoil, JCGT 2013).
//!
//! 🎨 **Why sorting is not enough.** Blending "over" is right only back to front. Sorting whole
//! shapes by their centres gets most scenes right, but two shapes that pass through each other, or
//! one big shape that wraps another, have no right order: some pixels of each are in front.
//!
//! 🎨 **Average instead of order.** Every transparent fragment adds its premultiplied colour,
//! scaled by a weight that falls with distance, into an *accumulation* target (sum of rgb·a·w and
//! of a·w), and multiplies (1 − a) into a *revealage* target (how much of the background still
//! shows). Both blends commute, so the order of the fragments no longer matters. A full-screen pass
//! then lays the weighted average colour (Σ rgb·a·w / Σ a·w) over the opaque picture with coverage
//! 1 − revealage. Exact for one layer, close for a few, and smooth where sorting would pop.
//!
//! The weight is the paper's equation 7, on the distance from the eye in scene units:
//! w = a · clamp(10 / (10⁻⁵ + (z/5)² + (z/200)⁶), 10⁻², 3·10³).
//!
//! Opt-in (`--oit`, `RenderSettings::oit`): off, transparent draws are sorted and blended as
//! before. It needs float render targets (the GPU budget's `hdr`); ComposedShader draws stay
//! sorted and are blended after the average is laid down.

/// Σ rgb·a·w, Σ a·w.
pub const ACCUM: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Π (1 − a).
pub const REVEAL: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// The two colour targets a transparent draw writes in the accumulation pass (`fs_oit`).
pub fn targets() -> [Option<wgpu::ColorTargetState>; 2] {
    let add = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    };
    let reveal = wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::OneMinusSrc,
        operation: wgpu::BlendOperation::Add,
    };
    [
        Some(wgpu::ColorTargetState {
            format: ACCUM,
            blend: Some(wgpu::BlendState { color: add, alpha: add }),
            write_mask: wgpu::ColorWrites::ALL,
        }),
        Some(wgpu::ColorTargetState {
            format: REVEAL,
            blend: Some(wgpu::BlendState { color: reveal, alpha: reveal }),
            write_mask: wgpu::ColorWrites::RED,
        }),
    ]
}

const COMPOSITE_WGSL: &str = r"
@group(0) @binding(0) var accum: texture_2d<f32>;
@group(0) @binding(1) var reveal: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let p = vec2i(at.xy);
    let r = textureLoad(reveal, p, 0).r;
    if r >= 0.9999 { discard; }       // nothing transparent here
    var a = textureLoad(accum, p, 0);
    // A very bright sum can overflow half floats: keep the average finite.
    if any(abs(a.rgb) > vec3f(6e4)) { a = vec4f(a.rgb / max(a.a, 1e-5), 1.0); }
    let average = a.rgb / max(a.a, 1e-5);
    return vec4f(average, 1.0 - r);
}
";

/// The targets of the accumulation pass and the pipeline that lays the result down.
#[derive(Debug)]
pub struct Oit {
    size: (u32, u32),
    samples: u32,
    /// Where the transparent draws write (multisampled when the frame is).
    pub accum: wgpu::TextureView,
    pub reveal: wgpu::TextureView,
    /// With MSAA: what `accum` and `reveal` resolve into (the composite pass reads these).
    pub resolved: Option<(wgpu::TextureView, wgpu::TextureView)>,
    group: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    module: wgpu::ShaderModule,
    pipelines: std::collections::HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
}

impl Oit {
    pub fn new(device: &wgpu::Device, size: (u32, u32), samples: u32) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("OIT composite"),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("OIT composite"),
            source: wgpu::ShaderSource::Wgsl(COMPOSITE_WGSL.into()),
        });
        let texture = |label, format, samples, sampled: bool| {
            let usage = if sampled {
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
            } else {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            };
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let msaa = samples > 1;
        let accum = texture("OIT accumulation", ACCUM, samples, !msaa);
        let reveal = texture("OIT revealage", REVEAL, samples, !msaa);
        let resolved = msaa.then(|| {
            (
                texture("OIT accumulation (resolved)", ACCUM, 1, true),
                texture("OIT revealage (resolved)", REVEAL, 1, true),
            )
        });
        let (a, r) = resolved.as_ref().map_or((&accum, &reveal), |(a, r)| (a, r));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("OIT composite"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(r) },
            ],
        });
        Self { size, samples, accum, reveal, resolved, group, layout, module, pipelines: Default::default() }
    }

    /// Still the right size and sample count?
    pub fn fits(&self, size: (u32, u32), samples: u32) -> bool {
        self.size == size && self.samples == samples
    }

    /// The accumulation pass's colour attachments: accumulation cleared to 0, revealage to 1.
    pub fn attachments(&self) -> [Option<wgpu::RenderPassColorAttachment<'_>>; 2] {
        let (ra, rr) = match &self.resolved {
            Some((a, r)) => (Some(a), Some(r)),
            None => (None, None),
        };
        let store = if self.resolved.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store };
        [
            Some(wgpu::RenderPassColorAttachment {
                view: &self.accum,
                depth_slice: None,
                resolve_target: ra,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store },
            }),
            Some(wgpu::RenderPassColorAttachment {
                view: &self.reveal,
                depth_slice: None,
                resolve_target: rr,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store },
            }),
        ]
    }

    /// Make the composite pipeline for a frame target of this format (and the frame's samples).
    pub fn prepare(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat, depth: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("OIT composite"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("OIT composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            // In the pass that keeps the frame's depth (ComposedShader transparents follow it there).
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: self.samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipeline);
    }

    /// Lay the average over the frame (in a pass whose target has `format`).
    pub fn composite(&self, pass: &mut wgpu::RenderPass<'_>, format: wgpu::TextureFormat) {
        let Some(p) = self.pipelines.get(&format) else { return };
        pass.set_pipeline(p);
        pass.set_bind_group(0, &self.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The weight of a fragment `z` units from the eye with coverage `a` (the shader's, for tests).
pub fn weight(a: f32, z: f32) -> f32 {
    a * (10.0 / (1e-5 + (z / 5.0).powi(2) + (z / 200.0).powi(6))).clamp(1e-2, 3e3)
}

/// What the composite lays down from fragments (rgb, a) in any order: (average colour, coverage).
pub fn resolve(fragments: &[([f32; 3], f32, f32)]) -> ([f32; 3], f32) {
    let mut sum = [0.0f32; 4];
    let mut reveal = 1.0f32;
    for &(c, a, z) in fragments {
        let w = weight(a, z);
        for k in 0..3 {
            sum[k] += c[k] * a * w;
        }
        sum[3] += a * w;
        reveal *= 1.0 - a;
    }
    let avg = [0, 1, 2].map(|k| sum[k] / sum[3].max(1e-5));
    (avg, 1.0 - reveal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_order_of_fragments_does_not_matter() {
        let red = ([1.0, 0.0, 0.0], 0.5, 3.0);
        let blue = ([0.0, 0.0, 1.0], 0.4, 6.0);
        let (a, ca) = resolve(&[red, blue]);
        let (b, cb) = resolve(&[blue, red]);
        assert_eq!(a, b);
        assert!((ca - cb).abs() < 1e-6 && (ca - 0.7).abs() < 1e-6, "coverage 1 − 0.5·0.6");
    }

    #[test]
    fn nearer_fragments_weigh_more() {
        assert!(weight(0.5, 1.0) > weight(0.5, 20.0));
        let near_red = ([1.0, 0.0, 0.0], 0.5, 2.0);
        let far_blue = ([0.0, 0.0, 1.0], 0.5, 40.0);
        let (c, _) = resolve(&[far_blue, near_red]);
        assert!(c[0] > 0.9 && c[2] < 0.1, "{c:?}");
    }

    #[test]
    fn one_layer_is_exact() {
        let (c, coverage) = resolve(&[([0.2, 0.4, 0.6], 0.3, 7.0)]);
        assert!(c.iter().zip([0.2, 0.4, 0.6]).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!((coverage - 0.3).abs() < 1e-6);
    }
}

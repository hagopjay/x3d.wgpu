//! Running X3D ComposedShaders: compile, reflect, fill uniforms, draw.
//!
//! 🎨 **The path of a shader.** `glsl::translate` rewrites the X3D GLSL
//! into Vulkan-style GLSL; naga's GLSL front end parses it into naga IR
//! (`naga::Module`); naga's validator checks it; wgpu takes the IR as is
//! (`ShaderSource::Naga`) and turns it into SPIR-V for Vulkan (or MSL, HLSL…).
//!
//! 🎨 **Reflection.** We never hard-code where `time` lives in the uniform
//! block: naga already computed every member's byte offset, so we read them
//! from the module and write each value at its offset, by name.

use std::borrow::Cow;
use std::collections::HashMap;

use glam::{Mat3, Mat4};
use x3d_scene::ShaderSource;
use x3d_scene::runtime::Value;

use crate::glsl;

/// What a uniform block member holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Float,
    Int,
    Uint,
    /// floatN, N = 2..4
    Vec(u8),
    /// intN, N = 2..4
    IVec(u8),
    /// matN×N (columns × rows), each column 16-byte aligned
    Mat(u8, u8),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    pub name: String,
    pub offset: u32,
    pub kind: Kind,
}

/// The uniform block's layout, read from the compiled module.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub size: u32,
    pub members: Vec<Member>,
}

/// A translated, parsed and validated ComposedShader.
#[derive(Debug)]
pub struct Compiled {
    pub vertex: naga::Module,
    pub fragment: naga::Module,
    pub block: Block,
    pub translated: glsl::Translated,
    /// The entry points: `main` for GLSL; a WGSL module's `@vertex` and `@fragment` functions.
    pub entries: (String, String),
}

/// Where a program's pipelines draw: colour and depth formats, MSAA count,
/// and the pipeline cache (if any).
#[derive(Debug, Clone, Copy)]
pub struct Target<'a> {
    pub format: wgpu::TextureFormat,
    pub depth: wgpu::TextureFormat,
    pub samples: u32,
    pub cache: Option<&'a wgpu::PipelineCache>,
}

/// Translate + parse + validate + reflect. `sprites`: drawn on a PointSet.
/// The error text is ready to print (naga's errors point at the line).
pub fn compile(src: &ShaderSource, sprites: bool) -> Result<Compiled, String> {
    if src.wgsl {
        return compile_wgsl(src, sprites);
    }
    let t = glsl::translate(&src.vertex, &src.fragment, sprites).map_err(|e| e.to_string())?;
    let vertex = parse(naga::ShaderStage::Vertex, &t.vertex).map_err(|e| format!("vertex shader:\n{e}"))?;
    let fragment = parse(naga::ShaderStage::Fragment, &t.fragment).map_err(|e| format!("fragment shader:\n{e}"))?;
    let block = reflect(&vertex)?;
    Ok(Compiled { vertex, fragment, block, translated: t, entries: ("main".into(), "main".into()) })
}

/// A WGSL shader (`language='WGSL'`, a project extension): the modules are used as written. They take the
/// same inputs as translated GLSL: `@group(0) @binding(0) var<uniform>` a struct whose members are filled by
/// name (the shader's fields and X_ITE's built-ins, `x3d_ModelViewMatrix`, `x3d_ProjectionMatrix`, …), and
/// vertex attributes 0 position, 1 normal, 2 colour, 3 texture coordinate; the colour goes to location 0.
fn compile_wgsl(src: &ShaderSource, sprites: bool) -> Result<Compiled, String> {
    if sprites {
        return Err("WGSL shaders on points (sprites) are not supported; use GLSL".into());
    }
    let parse = |code: &str, what: &str| -> Result<naga::Module, String> {
        let module = naga::front::wgsl::parse_str(code).map_err(|e| format!("{what}:\n{}", e.emit_to_string(code)))?;
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .map_err(|e| format!("{what}:\n{}", e.emit_to_string(code)))?;
        Ok(module)
    };
    let entry = |m: &naga::Module, stage: naga::ShaderStage, what: &str| -> Result<String, String> {
        let mut points = m.entry_points.iter().filter(|e| e.stage == stage);
        match (points.next(), points.next()) {
            (Some(e), None) => Ok(e.name.clone()),
            (None, _) => Err(format!("{what}: no {stage:?} entry point")),
            (Some(_), Some(_)) => Err(format!("{what}: more than one {stage:?} entry point")),
        }
    };
    let vertex = parse(&src.vertex, "vertex module")?;
    let fragment = parse(&src.fragment, "fragment module")?;
    let entries = (
        entry(&vertex, naga::ShaderStage::Vertex, "vertex module")?,
        entry(&fragment, naga::ShaderStage::Fragment, "fragment module")?,
    );
    let block = match reflect(&vertex)? {
        b if b.members.is_empty() => reflect(&fragment)?,
        b => b,
    };
    let uniforms = block.members.iter().map(|m| (format!("{:?}", m.kind), m.name.clone())).collect();
    let attributes = wgsl_attributes(&vertex, &entries.0)?;
    let translated =
        glsl::Translated { vertex: src.vertex.clone(), fragment: src.fragment.clone(), uniforms, attributes };
    Ok(Compiled { vertex, fragment, block, translated, entries })
}

/// A WGSL vertex entry point's own inputs: `@location(4)` and up, each an f32 or a vecN<f32> (WGSL has no matrix
/// inputs, so a matrix comes as its columns), named after the argument or struct member.
fn wgsl_attributes(module: &naga::Module, entry: &str) -> Result<Vec<glsl::Attribute>, String> {
    use naga::{Binding, ScalarKind, TypeInner};
    let Some(ep) = module.entry_points.iter().find(|e| e.name == entry) else { return Ok(Vec::new()) };
    let mut inputs: Vec<(Option<String>, naga::Handle<naga::Type>, Option<Binding>)> = Vec::new();
    for arg in &ep.function.arguments {
        match &module.types[arg.ty].inner {
            TypeInner::Struct { members, .. } => {
                inputs.extend(members.iter().map(|m| (m.name.clone(), m.ty, m.binding.clone())));
            }
            _ => inputs.push((arg.name.clone(), arg.ty, arg.binding.clone())),
        }
    }
    let mut out = Vec::new();
    for (name, ty, binding) in inputs {
        let Some(Binding::Location { location, .. }) = binding else { continue };
        if location < glsl::FIRST_EXTRA_LOCATION {
            continue;
        }
        let name = name.unwrap_or_default();
        let rows = match module.types[ty].inner {
            TypeInner::Scalar(s) if s.kind == ScalarKind::Float && s.width == 4 => 1,
            TypeInner::Vector { size, scalar } if scalar.kind == ScalarKind::Float && scalar.width == 4 => size as u8,
            _ => return Err(format!("vertex input `{name}` at location {location}: only f32 and vecN<f32> are fed")),
        };
        if location >= glsl::MAX_LOCATIONS {
            return Err(format!("vertex input `{name}` at location {location}: 15 is the last"));
        }
        out.push(glsl::Attribute { name, location, columns: 1, rows });
    }
    out.sort_by_key(|a| a.location);
    Ok(out)
}

fn parse(stage: naga::ShaderStage, code: &str) -> Result<naga::Module, String> {
    let module = naga::front::glsl::Frontend::default()
        .parse(&naga::front::glsl::Options::from(stage), code)
        .map_err(|e| e.emit_to_string(code))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(code))?;
    Ok(module)
}

/// Find the `X3DUniforms` block (set 0, binding 0) and list its members.
fn reflect(module: &naga::Module) -> Result<Block, String> {
    use naga::{ScalarKind, TypeInner, VectorSize};
    let block = module
        .global_variables
        .iter()
        .map(|(_, v)| v)
        .find(|v| v.space == naga::AddressSpace::Uniform && v.binding.as_ref().is_some_and(|b| b.binding == 0));
    let Some(block) = block else {
        return Ok(Block { size: 16, members: Vec::new() }); // a shader with no uniforms at all
    };
    let TypeInner::Struct { members, span } = &module.types[block.ty].inner else {
        return Err("the uniform block isn't a struct".into());
    };
    let size = |s: VectorSize| s as u8;
    let members = members
        .iter()
        .map(|m| {
            let kind = match module.types[m.ty].inner {
                TypeInner::Scalar(s) => match s.kind {
                    ScalarKind::Float => Kind::Float,
                    ScalarKind::Sint => Kind::Int,
                    _ => Kind::Uint,
                },
                TypeInner::Vector { size: n, scalar } => match scalar.kind {
                    ScalarKind::Float => Kind::Vec(size(n)),
                    _ => Kind::IVec(size(n)),
                },
                TypeInner::Matrix { columns, rows, .. } => Kind::Mat(size(columns), size(rows)),
                ref other => return Err(format!("uniform of type {other:?} isn't supported")),
            };
            Ok(Member { name: m.name.clone().unwrap_or_default(), offset: m.offset, kind })
        })
        .collect::<Result<_, String>>()?;
    Ok(Block { size: (*span).max(16), members })
}

/// Everything a draw's block can be filled from.
#[derive(Debug)]
pub struct Inputs<'a> {
    pub projection: Mat4,
    pub view: Mat4,
    pub model: Mat4,
    pub viewport: (u32, u32),
    /// This shader's `<field>`s, by name, with their current values.
    pub fields: &'a [(String, Value)],
}

impl Block {
    /// Write one draw's uniforms into `out` (`self.size` bytes).
    pub fn fill(&self, out: &mut [u8], inputs: &Inputs<'_>) {
        out.fill(0);
        let model_view = inputs.view * inputs.model;
        for m in &self.members {
            let value = match m.name.as_str() {
                // X_ITE's built-in uniforms.
                "x3d_ProjectionMatrix" => Value4::M4(inputs.projection),
                "x3d_ModelViewMatrix" => Value4::M4(model_view),
                "x3d_ViewMatrix" => Value4::M4(inputs.view),
                "x3d_ModelMatrix" => Value4::M4(inputs.model),
                "x3d_CameraSpaceMatrix" => Value4::M4(inputs.view.inverse()),
                "x3d_NormalMatrix" => Value4::M3(Mat3::from_mat4(model_view).inverse().transpose()),
                "x3d_Viewport" => Value4::I([0, 0, inputs.viewport.0 as i32, inputs.viewport.1 as i32]),
                // The shader's own fields.
                name => match inputs.fields.iter().find(|(n, _)| n == name) {
                    Some((_, v)) => Value4::from(*v),
                    None => continue, // stays zero
                },
            };
            write(&mut out[m.offset as usize..], m.kind, value);
        }
    }
}

/// A value on its way into the block.
#[derive(Debug, Clone, Copy)]
enum Value4 {
    F([f32; 4]),
    I([i32; 4]),
    M3(Mat3),
    M4(Mat4),
}

impl From<Value> for Value4 {
    fn from(v: Value) -> Self {
        match v {
            Value::Float(f) => Self::F([f, 0.0, 0.0, 0.0]),
            // SFTime arrives in seconds; GLSL has only 32-bit floats.
            Value::Time(t) => Self::F([t as f32, 0.0, 0.0, 0.0]),
            Value::Int(i) => Self::I([i, 0, 0, 0]),
            Value::Bool(b) => Self::I([i32::from(b), 0, 0, 0]),
            Value::Vec2(v) => Self::F([v.x, v.y, 0.0, 0.0]),
            Value::Vec3(v) => Self::F(v.extend(0.0).into()),
            // SFVec3d: a shader's floats are 32-bit.
            Value::Vec3d(v) => Self::F(v.as_vec3().extend(0.0).into()),
            Value::Vec4(v) => Self::F(v.into()),
            // SFRotation → vec4(axis, angle), as X_ITE passes it.
            Value::Rotation(q) => {
                let (axis, angle) = q.to_axis_angle();
                Self::F(axis.extend(angle).into())
            }
            // A shader has no string uniforms (and MF values don't fit one).
            Value::Str(_) | Value::List(_) => Self::I([0; 4]),
        }
    }
}

fn write(out: &mut [u8], kind: Kind, value: Value4) {
    let put_f = |out: &mut [u8], at: usize, x: f32| out[at..at + 4].copy_from_slice(&x.to_ne_bytes());
    let put_i = |out: &mut [u8], at: usize, x: i32| out[at..at + 4].copy_from_slice(&x.to_ne_bytes());
    match (kind, value) {
        (Kind::Float, Value4::F(f)) => put_f(out, 0, f[0]),
        (Kind::Float, Value4::I(i)) => put_f(out, 0, i[0] as f32),
        (Kind::Int | Kind::Uint, Value4::I(i)) => put_i(out, 0, i[0]),
        (Kind::Int | Kind::Uint, Value4::F(f)) => put_i(out, 0, f[0] as i32),
        (Kind::Vec(n), Value4::F(f)) => (0..n as usize).for_each(|k| put_f(out, 4 * k, f[k])),
        (Kind::IVec(n), Value4::I(i)) => (0..n as usize).for_each(|k| put_i(out, 4 * k, i[k])),
        (Kind::Mat(c, r), Value4::M4(m)) => write_matrix(out, c, r, |col, row| m.col(col)[row]),
        (Kind::Mat(c, r), Value4::M3(m)) => write_matrix(out, c, r, |col, row| m.col(col)[row]),
        _ => {} // type mismatch: leave it zero
    }
}

/// Matrix columns are 16-byte aligned in uniform blocks (a mat3 is 3 × vec4).
fn write_matrix(out: &mut [u8], cols: u8, rows: u8, at: impl Fn(usize, usize) -> f32) {
    for c in 0..cols as usize {
        for r in 0..rows as usize {
            let i = 16 * c + 4 * r;
            out[i..i + 4].copy_from_slice(&at(c, r).to_ne_bytes());
        }
    }
}

// ---------------------------------------------------------------------------
// GPU side
// ---------------------------------------------------------------------------

/// Which pipeline of a program: what's drawn and how it blends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Primitive {
    Triangles {
        cull: bool,
    },
    Lines,
    /// One quad per point (an instance), see the sprite wrapper in `glsl`.
    Sprites,
}

/// One compiled ComposedShader, ready to draw with.
#[derive(Debug)]
pub struct Program {
    pub label: String,
    vertex: wgpu::ShaderModule,
    fragment: wgpu::ShaderModule,
    entries: (String, String),
    pub block: Block,
    layout: wgpu::PipelineLayout,
    bind_layout: wgpu::BindGroupLayout,
    pipelines: HashMap<(Primitive, bool, wgpu::TextureFormat), wgpu::RenderPipeline>,
    /// The shader's own vertex inputs, read from vertex buffer 1 ([`attribute_data`]).
    pub attributes: Vec<glsl::Attribute>,
    /// One block per draw, `stride` bytes apart.
    pub buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    pub stride: u32,
    pub staging: Vec<u8>,
}

impl Program {
    /// Upload a compiled shader. Validation errors come back as text.
    pub fn new(device: &wgpu::Device, compiled: Compiled, label: String, slots: usize) -> Result<Self, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = |m: naga::Module, what: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{label} ({what})")),
                source: wgpu::ShaderSource::Naga(Cow::Owned(m)),
            })
        };
        let attributes = compiled.translated.attributes.clone();
        let vertex = module(compiled.vertex, "vertex");
        let fragment = module(compiled.fragment, "fragment");
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(u64::from(compiled.block.size)),
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&label),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let stride = compiled.block.size.next_multiple_of(device.limits().min_uniform_buffer_offset_alignment);
        let (buffer, bind_group) = uniform_buffer(device, &bind_layout, stride, compiled.block.size, slots);
        if let Some(e) = crate::gpu::scope_error(scope.pop()) {
            return Err(e.to_string());
        }
        Ok(Self {
            label,
            vertex,
            fragment,
            entries: compiled.entries,
            block: compiled.block,
            layout,
            bind_layout,
            pipelines: HashMap::new(),
            attributes,
            buffer,
            bind_group,
            stride,
            staging: vec![0; stride as usize * slots.max(1)],
        })
    }

    /// Make room for `slots` draws.
    pub fn reserve(&mut self, device: &wgpu::Device, slots: usize) {
        let bytes = self.stride as usize * slots.max(1);
        if bytes as u64 > self.buffer.size() {
            (self.buffer, self.bind_group) =
                uniform_buffer(device, &self.bind_layout, self.stride, self.block.size, slots);
        }
        self.staging.resize(bytes, 0);
    }

    /// The pipeline for one way of drawing, built on first use. A pipeline
    /// that fails validation (say, an attribute type the shader can't take)
    /// returns `None` and the draw is skipped.
    #[allow(clippy::too_many_arguments)]
    pub fn pipeline(
        &mut self,
        device: &wgpu::Device,
        primitive: Primitive,
        blend: bool,
        target: &Target<'_>,
    ) -> Option<&wgpu::RenderPipeline> {
        let format = target.format;
        if !self.pipelines.contains_key(&(primitive, blend, format)) {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pipeline = self.create(device, primitive, blend, target);
            if let Some(e) = crate::gpu::scope_error(scope.pop()) {
                log::warn!("{}: {e}", self.label);
                return None;
            }
            self.pipelines.insert((primitive, blend, format), pipeline);
        }
        self.pipelines.get(&(primitive, blend, format))
    }

    /// A pipeline already built by [`Program::pipeline`].
    pub fn get(&self, primitive: Primitive, blend: bool, format: wgpu::TextureFormat) -> Option<&wgpu::RenderPipeline> {
        self.pipelines.get(&(primitive, blend, format))
    }

    fn create(
        &self,
        device: &wgpu::Device,
        primitive: Primitive,
        blend: bool,
        target: &Target<'_>,
    ) -> wgpu::RenderPipeline {
        let Target { format, depth, samples, cache } = *target;
        let (topology, step_mode, cull) = match primitive {
            Primitive::Triangles { cull } => {
                (wgpu::PrimitiveTopology::TriangleList, wgpu::VertexStepMode::Vertex, cull)
            }
            Primitive::Lines => (wgpu::PrimitiveTopology::LineList, wgpu::VertexStepMode::Vertex, false),
            Primitive::Sprites => (wgpu::PrimitiveTopology::TriangleList, wgpu::VertexStepMode::Instance, false),
        };
        // The scene's Vertex: position, normal, colour, texcoord. The shader's
        // `vec4 x3d_Vertex` reads a 3-float position (w becomes 1).
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<x3d_scene::Vertex>() as u64,
            step_mode,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3
            ],
        };
        // The shader's own inputs: one buffer, each vertex's values packed in location order.
        let formats = [
            wgpu::VertexFormat::Float32,
            wgpu::VertexFormat::Float32x2,
            wgpu::VertexFormat::Float32x3,
            wgpu::VertexFormat::Float32x4,
        ];
        let mut extra = Vec::new();
        let mut offset = 0u64;
        for a in &self.attributes {
            for c in 0..u32::from(a.columns) {
                extra.push(wgpu::VertexAttribute {
                    format: formats[usize::from(a.rows.clamp(1, 4)) - 1],
                    offset,
                    shader_location: a.location + c,
                });
                offset += u64::from(a.rows) * 4;
            }
        }
        let extra_layout = wgpu::VertexBufferLayout { array_stride: offset, step_mode, attributes: &extra };
        let buffers = [Some(vertex_layout), Some(extra_layout)];
        let buffers = if self.attributes.is_empty() { &buffers[..1] } else { &buffers[..] };
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&format!("{} {primitive:?}", self.label)),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.vertex,
                entry_point: Some(&self.entries.0),
                compilation_options: Default::default(),
                buffers,
            },
            primitive: wgpu::PrimitiveState {
                topology,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: cull.then_some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(!blend),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &self.fragment,
                entry_point: Some(&self.entries.1),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                    // Like X_ITE: an opaque shape's alpha output is ignored.
                    write_mask: if blend { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::COLOR },
                })],
            }),
            multiview_mask: None,
            cache,
        })
    }
}

fn uniform_buffer(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    stride: u32,
    size: u32,
    slots: usize,
) -> (wgpu::Buffer, wgpu::BindGroup) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ComposedShader uniforms"),
        size: u64::from(stride) * slots.max(1) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ComposedShader uniforms"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buffer,
                offset: 0,
                size: wgpu::BufferSize::new(u64::from(size)),
            }),
        }],
    });
    (buffer, bind_group)
}

/// Vertex buffer 1 for drawing `mesh` with a program whose own inputs are `attributes`: for each vertex, every
/// attribute's floats in order (`rows × columns` each). An input reads the mesh attribute of its name; failing
/// that, `name_N` reads column N of attribute `name` (how a WGSL shader takes a matrix). Missing values are 0.
/// Never empty: a mesh with no vertices still gets one vertex's worth, so the buffer can be bound.
pub fn attribute_data(attributes: &[glsl::Attribute], mesh: &x3d_scene::Mesh) -> Vec<f32> {
    let width: usize = attributes.iter().map(|a| usize::from(a.columns) * usize::from(a.rows)).sum();
    let count = mesh.vertices.len().max(1);
    let mut out = vec![0.0f32; width * count];
    let mut at = 0;
    for a in attributes {
        let w = usize::from(a.columns) * usize::from(a.rows);
        let source = mesh.attributes.iter().find(|m| m.name == a.name).map(|m| (m, 0)).or_else(|| {
            let (base, column) = a.name.rsplit_once('_')?;
            let column: usize = column.parse().ok()?;
            mesh.attributes.iter().find(|m| m.name == base).map(|m| (m, column * w))
        });
        if let Some((m, skip)) = source {
            let k = m.components as usize;
            for (v, chunk) in m.values.chunks_exact(k.max(1)).take(count).enumerate() {
                let from = chunk.get(skip..).unwrap_or(&[]);
                for (slot, x) in out[v * width + at..v * width + at + w].iter_mut().zip(from) {
                    *slot = *x;
                }
            }
        }
        at += w;
    }
    out
}

/// Field values for one shader, looked up from the scene.
pub fn field_values(shader: &ShaderSource, values: &[Value]) -> Vec<(String, Value)> {
    shader.fields.iter().map(|(n, i)| (n.clone(), values[*i as usize])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use x3d_scene::{Mesh, Topology, Vertex, VertexAttribute};

    fn attr(name: &str, location: u32, columns: u8, rows: u8) -> glsl::Attribute {
        glsl::Attribute { name: name.into(), location, columns, rows }
    }

    #[test]
    fn attribute_data_packs_by_input_and_reads_matrix_columns() {
        let v = Vertex { position: [0.0; 3], normal: [0.0; 3], color: [1.0; 4], texcoord: [0.0; 3] };
        let mut mesh = Mesh::new(Topology::Triangles, vec![v; 2], vec![0, 1, 1]);
        mesh.attributes = vec![
            VertexAttribute { name: "heat".into(), components: 1, values: vec![5.0, 6.0] },
            VertexAttribute { name: "m".into(), components: 4, values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] },
        ];
        // heat (float), m_1 (column 1 of a mat2 given as 4 floats), missing (vec2 of zeros).
        let inputs = [attr("heat", 4, 1, 1), attr("m_1", 5, 1, 2), attr("missing", 6, 1, 2)];
        let data = attribute_data(&inputs, &mesh);
        assert_eq!(data, [5.0, 3.0, 4.0, 0.0, 0.0, 6.0, 7.0, 8.0, 0.0, 0.0]);
        // A vec4 read from a 1-component attribute: the rest are 0.
        assert_eq!(attribute_data(&[attr("heat", 4, 1, 4)], &mesh), [5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn wgsl_inputs_past_the_built_ins_are_attributes() {
        let src = "@vertex fn vs(@location(0) p: vec3f, @location(5) b: vec2f, @location(4) a: f32) \
                   -> @builtin(position) vec4f { return vec4f(p, a + b.x); }";
        let m = naga::front::wgsl::parse_str(src).unwrap();
        let got = wgsl_attributes(&m, "vs").unwrap();
        assert_eq!(got, [attr("a", 4, 1, 1), attr("b", 5, 1, 2)]);
    }
}

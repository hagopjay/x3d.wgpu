//! Textures: decode image files, build mipmaps, upload them, and make one
//! bind group per distinct *set* of material textures.
//!
//! 🎨 **Mipmaps** are pre-shrunk copies of a texture (½, ¼, … down to 1×1).
//! When a textured surface is far away, one screen pixel covers many
//! texels; sampling the matching smaller copy averages them instead of
//! picking one at random, which is what makes distant sand shimmer.
//! wgpu doesn't generate mipmaps for you, so we do it on the CPU here
//! (generating them on the GPU, in a compute shader, is a LEARNING.md quest).
//!
//! 🎨 **Anisotropic filtering** (`anisotropy_clamp: 16`) samples along the
//! direction a texture is stretched, so ground seen at a grazing angle
//! stays sharp. Giza's terrain asks for it (`anisotropicDegree='16'`).

// wgpu's handles are not Send on wasm32 (one thread there), so these Arcs only share them.
#![cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use bytemuck::Zeroable;
use wgpu::util::DeviceExt;

use x3d_scene::{Background, Reflection, Textures};

use crate::uniforms::texture_bits;

#[derive(Debug)]
pub struct GpuTexture {
    pub view: wgpu::TextureView,
    /// Any texel less than fully opaque: the surface must be drawn as transparent.
    pub has_alpha: bool,
    pub bytes: u64,
}

/// A GeneratedCubeMapTexture's six faces, drawn into by the renderer (see `reflect.rs`).
#[derive(Debug)]
pub struct GeneratedTarget {
    pub size: u32,
    /// Each face as a render attachment (GPU order +X −X +Y −Y +Z −Z).
    pub faces: [wgpu::TextureView; 6],
    /// Depth for drawing a face.
    pub depth: wgpu::TextureView,
    /// The cube the surfaces sample.
    pub cube: Arc<GpuTexture>,
    /// It holds a picture of the scene (not only the Background it starts with).
    pub rendered: bool,
}

/// A RenderedTexture's picture, drawn into by the renderer (see `rendered.rs`).
#[derive(Debug)]
pub struct RenderedTarget {
    pub width: u32,
    pub height: u32,
    /// The picture as a render attachment.
    pub color: wgpu::TextureView,
    /// Depth for drawing it.
    pub depth: wgpu::TextureView,
    /// What surfaces sample.
    pub texture: Arc<GpuTexture>,
    /// It holds a picture of the scene.
    pub rendered: bool,
}

/// The texture format of a generated cube: display-encoded, as the scene shader writes to a
/// non-sRGB target and as the Background cube holds it.
pub const GENERATED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A MultiTexture as the shader reads it (group 2, binding 9): the FACTOR, the stage count, each stage's
/// modes and flags, and its texture transform.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MultiUniform {
    pub factor: [f32; 4],
    /// x: how many stages.
    pub count: [u32; 4],
    /// Per stage: colour mode, alpha mode, flags (see [`stage_flags`]), unused.
    pub info: [[u32; 4]; x3d_scene::scene::MAX_STAGES],
    pub matrix: [[[f32; 4]; 4]; x3d_scene::scene::MAX_STAGES],
}

/// Bits in [`MultiUniform::info`]`[i][2]`.
pub mod stage_flags {
    pub const FACTOR: u32 = 1;
    pub const COMPLEMENT: u32 = 2;
    pub const ALPHA_REPLICATE: u32 = 4;
    pub const DIFFUSE: u32 = 8;
    pub const SPECULAR: u32 = 16;
    pub const REPEAT_S: u32 = 32;
    pub const REPEAT_T: u32 = 64;
    /// Sharp texels when magnified (a PixelTexture, or TextureProperties NEAREST_PIXEL).
    pub const NEAREST: u32 = 128;
    /// Mirrored every other time (TextureProperties MIRRORED_REPEAT).
    pub const MIRROR_S: u32 = 256;
    pub const MIRROR_T: u32 = 512;
}

impl MultiUniform {
    pub fn new(m: &x3d_scene::scene::MultiTextures) -> Self {
        use x3d_scene::multitex::Mode;
        let mut u = Self::zeroed();
        u.factor = m.factor.to_array();
        u.count[0] = m.stages.len().min(x3d_scene::scene::MAX_STAGES) as u32;
        let mode = |m: Mode| m as u32;
        for (i, s) in m.stages.iter().take(x3d_scene::scene::MAX_STAGES).enumerate() {
            let st = &s.stage;
            let mut f = 0;
            for (on, bit) in [
                (st.factor_source, stage_flags::FACTOR),
                (st.complement, stage_flags::COMPLEMENT),
                (st.alpha_replicate, stage_flags::ALPHA_REPLICATE),
                (st.diffuse_source, stage_flags::DIFFUSE),
                (st.specular_source, stage_flags::SPECULAR),
                (s.texture.repeat_s, stage_flags::REPEAT_S),
                (s.texture.repeat_t, stage_flags::REPEAT_T),
                (s.texture.nearest, stage_flags::NEAREST),
                (s.texture.mirror[0], stage_flags::MIRROR_S),
                (s.texture.mirror[1], stage_flags::MIRROR_T),
            ] {
                if on {
                    f |= bit;
                }
            }
            u.info[i] = [mode(st.rgb), mode(st.alpha), f, 0];
            u.matrix[i] = s.matrix.to_cols_array_2d();
        }
        u
    }
}

/// One material's textures, ready to bind at group 2.
#[derive(Debug)]
pub struct MaterialTextures {
    pub bind_group: wgpu::BindGroup,
    /// Which slots hold a real texture (see [`texture_bits`]).
    pub bits: u32,
    pub has_alpha: bool,
}

#[derive(Debug)]
pub struct TextureCache {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    /// Bound to every unused slot: shaders can sample all five unconditionally.
    white: Arc<GpuTexture>,
    /// The same for the reflection cube.
    white_cube: Arc<GpuTexture>,
    white_layers: Arc<GpuTexture>,
    no_stages: wgpu::Buffer,
    /// The same for the 3D texture slot.
    white_3d: Arc<GpuTexture>,
    /// 3D textures on surfaces (`None`: past this GPU's limit, warned once).
    volumes: HashMap<x3d_scene::Volume3D, Option<Arc<GpuTexture>>>,
    /// Samplers by (how s, t, r go on; nearest when magnified): a texture's own boundary modes and filter.
    samplers: HashMap<([wgpu::AddressMode; 3], bool), wgpu::Sampler>,
    /// Cube maps by their six faces.
    cubes: HashMap<x3d_scene::CubeMap, Option<Arc<GpuTexture>>>,
    /// The Background as a cube ([`TextureCache::set_background`]): what [`Reflection::Background`]
    /// shows, and what a GeneratedCubeMapTexture holds until the renderer first draws into it.
    background: Option<(Background, Arc<GpuTexture>)>,
    /// GeneratedCubeMapTextures by [`x3d_scene::GeneratedCube::id`].
    generated: HashMap<u32, GeneratedTarget>,
    /// RenderedTextures' sizes, by id ([`TextureCache::set_rendered`]), and their targets once a material asks.
    rendered_sizes: HashMap<u32, (u32, u32)>,
    rendered: HashMap<u32, RenderedTarget>,
    /// 🦀 `Option` remembers failures too, so a missing file warns once.
    images: HashMap<PathBuf, Option<Arc<GpuTexture>>>,
    sets: HashMap<Textures, Arc<MaterialTextures>>,
}

impl TextureCache {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let mut entries: Vec<_> = (0..5).map(texture_entry).collect();
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 7,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        });
        // MultiTexture: the stages' pictures as layers of one array, and how each combines.
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 8,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 9,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(size_of::<MultiUniform>() as u64),
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material textures layout"),
            entries: &entries,
        });
        let white = Arc::new(upload(device, queue, image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])), "white"));
        let white_cube = Arc::new(upload_cube(device, queue, 1, &std::array::from_fn(|_| vec![255; 4]), "white cube"));
        let white_3d = Arc::new(upload_3d(
            device,
            queue,
            &x3d_scene::Texture3D {
                size: [1, 1, 1],
                components: 4,
                data: vec![255; 4],
                repeat: [true; 3],
                nearest: false,
                label: "white 3D".into(),
            },
        ));
        let white_layers = Arc::new(upload_layers(
            device,
            queue,
            vec![image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))],
            "white layers",
        ));
        let no_stages = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("no MultiTexture"),
            contents: bytemuck::bytes_of(&MultiUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            layout,
            white_layers,
            no_stages,
            white,
            white_cube,
            white_3d,
            volumes: HashMap::new(),
            samplers: HashMap::new(),
            cubes: HashMap::new(),
            background: None,
            generated: HashMap::new(),
            rendered_sizes: HashMap::new(),
            rendered: HashMap::new(),
            images: HashMap::new(),
            sets: HashMap::new(),
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// Total GPU bytes of the loaded images (mipmaps included).
    pub fn bytes(&self) -> u64 {
        self.images.values().flatten().map(|t| t.bytes).sum::<u64>()
            + self.cubes.values().flatten().map(|t| t.bytes).sum::<u64>()
            + self.generated.values().map(|t| t.cube.bytes).sum::<u64>()
            + self.rendered.values().map(|t| t.texture.bytes).sum::<u64>()
            + self.volumes.values().flatten().map(|t| t.bytes).sum::<u64>()
    }

    /// The scene's Background, for surfaces that reflect it (GeneratedCubeMapTexture). Call before
    /// [`TextureCache::material`] when the scene changes.
    pub fn set_background(&mut self, b: &Background) {
        if self.background.as_ref().is_some_and(|(old, _)| old == b) {
            return;
        }
        let faces = b.panorama.each_ref().map(|t| t.as_ref().and_then(|t| crate::environment::open(t).ok()));
        let size = 128;
        let texels = crate::sky::background_texels(b, &faces, size);
        let cube = Arc::new(upload_cube(&self.device, &self.queue, size, &texels, "background reflection"));
        self.background = Some((b.clone(), cube));
        // Sets that reflect the old one are stale.
        self.sets.retain(|t, _| t.reflection != Some(Reflection::Background));
    }

    /// The Background cube (see [`TextureCache::set_background`]).
    pub fn background_cube(&self) -> Option<&GpuTexture> {
        self.background.as_ref().map(|(_, c)| c.as_ref())
    }

    /// A GeneratedCubeMapTexture's faces, once a material has asked for it.
    pub fn generated_mut(&mut self, id: u32) -> Option<&mut GeneratedTarget> {
        self.generated.get_mut(&id)
    }

    /// Forget the GeneratedCubeMapTextures a new scene no longer has (and the sets that bind them).
    pub fn keep_generated(&mut self, keep: &[u32]) {
        self.generated.retain(|id, _| keep.contains(id));
        self.sets.retain(|t, _| match &t.reflection {
            Some(Reflection::Generated(g)) => keep.contains(&g.id),
            _ => true,
        });
    }

    /// The scene's RenderedTextures: their sizes, for when a material first shows one. Targets and
    /// texture sets of ones the scene no longer has are dropped.
    pub fn set_rendered(&mut self, rendered: &[x3d_scene::RenderedTexture]) {
        self.rendered_sizes = rendered.iter().map(|r| (r.id, (r.width, r.height))).collect();
        let sizes = &self.rendered_sizes;
        self.rendered.retain(|id, t| sizes.get(id) == Some(&(t.width, t.height)));
        let kept = &self.rendered;
        self.sets.retain(|t, _| {
            t.slots().into_iter().flatten().all(|s| s.rendered_id().is_none_or(|id| kept.contains_key(&id)))
        });
    }

    /// A RenderedTexture's target, once a material has shown it.
    pub fn rendered_mut(&mut self, id: u32) -> Option<&mut RenderedTarget> {
        self.rendered.get_mut(&id)
    }

    fn rendered_target(&mut self, id: u32) -> Option<Arc<GpuTexture>> {
        if let Some(t) = self.rendered.get(&id) {
            return Some(Arc::clone(&t.texture));
        }
        let &(width, height) = self.rendered_sizes.get(&id)?;
        let max = self.device.limits().max_texture_dimension_2d;
        let (width, height) = (width.min(max), height.min(max));
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("RenderedTexture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GENERATED_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("RenderedTexture depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::renderer::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let view = color.create_view(&Default::default());
        let texture =
            Arc::new(GpuTexture { view: view.clone(), has_alpha: false, bytes: u64::from(width * height * 4) });
        self.rendered.insert(
            id,
            RenderedTarget { width, height, color: view, depth, texture: Arc::clone(&texture), rendered: false },
        );
        Some(texture)
    }

    fn generated_cube(&mut self, g: &x3d_scene::GeneratedCube) -> Arc<GpuTexture> {
        if let Some(t) = self.generated.get(&g.id) {
            return Arc::clone(&t.cube);
        }
        let size = g.size;
        let extent = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GeneratedCubeMapTexture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: GENERATED_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Until the scene is drawn into it: the Background, as the approximation showed it.
        if let Some((b, _)) = &self.background {
            let pano = b.panorama.each_ref().map(|t| t.as_ref().and_then(|t| crate::environment::open(t).ok()));
            for (f, texels) in crate::sky::background_texels(b, &pano, size).iter().enumerate() {
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 0, y: 0, z: f as u32 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    texels,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * size),
                        rows_per_image: Some(size),
                    },
                    wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                );
            }
        }
        let faces = std::array::from_fn(|f| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: f as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });
        let depth = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("GeneratedCubeMapTexture depth"),
                size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::renderer::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let cube = Arc::new(GpuTexture { view, has_alpha: false, bytes: u64::from(size * size * 4 * 6) });
        self.generated.insert(g.id, GeneratedTarget { size, faces, depth, cube: Arc::clone(&cube), rendered: false });
        cube
    }

    fn cube(&mut self, r: &Reflection) -> Option<Arc<GpuTexture>> {
        let map = match r {
            Reflection::Background => return self.background.as_ref().map(|(_, c)| Arc::clone(c)),
            Reflection::Generated(g) => return Some(self.generated_cube(g)),
            Reflection::Faces(map) => map.as_ref(),
        };
        if let Some(c) = self.cubes.get(map) {
            return c.clone();
        }
        let faces: Result<Vec<image::RgbaImage>, String> = map.faces.iter().map(crate::environment::open).collect();
        let loaded = match faces {
            Ok(faces) => {
                let faces: [Option<image::RgbaImage>; 6] = std::array::from_fn(|i| Some(faces[i].clone()));
                crate::sky::panorama_texels(&faces).map(|(size, texels)| {
                    Arc::new(upload_cube(&self.device, &self.queue, size, &texels, "reflection cube"))
                })
            }
            Err(e) => {
                log::warn!("cube map texture {e}; left out");
                None
            }
        };
        self.cubes.insert(map.clone(), loaded.clone());
        loaded
    }

    /// The bind group for a material's textures (built once per distinct set).
    pub fn material(&mut self, textures: &Textures) -> Arc<MaterialTextures> {
        if let Some(set) = self.sets.get(textures) {
            return Arc::clone(set);
        }
        let mut bits = 0;
        let mut has_alpha = false;
        let mut views = Vec::with_capacity(5);
        let flags = [
            texture_bits::BASE,
            texture_bits::NORMAL,
            texture_bits::METAL_ROUGH,
            texture_bits::OCCLUSION,
            texture_bits::EMISSIVE,
        ];
        for (slot, bit) in textures.slots().into_iter().zip(flags) {
            let loaded = slot.and_then(|t| self.image(t));
            if let Some(t) = &loaded {
                bits |= bit;
                // Only the base colour's alpha makes a surface see-through.
                has_alpha |= bit == texture_bits::BASE && t.has_alpha;
            }
            views.push(loaded.unwrap_or_else(|| Arc::clone(&self.white)));
        }
        let cube = textures.reflection.as_ref().and_then(|r| self.cube(r));
        if cube.is_some() {
            bits |= texture_bits::REFLECTION;
            if textures.reflect_add {
                bits |= texture_bits::REFLECT_ADD;
            }
        }
        let cube = cube.unwrap_or_else(|| Arc::clone(&self.white_cube));
        let volume = textures.volume.as_ref().and_then(|v| Some((v, self.volume(v)?)));
        if let Some((_, t)) = &volume {
            bits |= texture_bits::BASE | texture_bits::VOLUME;
            has_alpha |= t.has_alpha;
        }
        // The sampler follows the texture that sets the look: a 3D texture (the 2D slots are white then), or
        // the boundary modes of the base texture (or of the first there is). Only the base has sharp texels.
        let key = match (volume, textures.slots().into_iter().flatten().next()) {
            (Some((v, _)), _) => (v.0.repeat.map(|r| address(r, false)), v.0.nearest),
            (None, Some(t)) => (
                [address(t.repeat_s, t.mirror[0]), address(t.repeat_t, t.mirror[1]), wgpu::AddressMode::Repeat],
                textures.base.as_ref().is_some_and(|b| b.nearest),
            ),
            (None, None) => ([wgpu::AddressMode::Repeat; 3], false),
        };
        let sampler = self.sampler(key);
        let volume = textures
            .volume
            .as_ref()
            .and_then(|v| self.volumes.get(v).cloned().flatten())
            .unwrap_or_else(|| Arc::clone(&self.white_3d));
        let mut entries: Vec<wgpu::BindGroupEntry> = views
            .iter()
            .enumerate()
            .map(|(i, t)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::TextureView(&t.view),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sampler) });
        entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&cube.view) });
        entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&volume.view) });
        // MultiTexture: every stage's picture, resized to the largest, as one layer each.
        let (layers, stages) = match &textures.multi {
            Some(m) => {
                let images: Vec<image::RgbaImage> = m
                    .0
                    .stages
                    .iter()
                    .take(x3d_scene::scene::MAX_STAGES)
                    .map(|s| {
                        decode(&s.texture).unwrap_or_else(|| image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])))
                    })
                    .collect();
                has_alpha |= images.iter().any(|i| i.pixels().any(|p| p.0[3] < 250));
                bits |= texture_bits::MULTI;
                let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("MultiTexture stages"),
                    contents: bytemuck::bytes_of(&MultiUniform::new(&m.0)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                (Arc::new(upload_layers(&self.device, &self.queue, images, "MultiTexture")), Some(buffer))
            }
            None => (Arc::clone(&self.white_layers), None),
        };
        entries.push(wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&layers.view) });
        entries.push(wgpu::BindGroupEntry {
            binding: 9,
            resource: stages.as_ref().unwrap_or(&self.no_stages).as_entire_binding(),
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material textures"),
            layout: &self.layout,
            entries: &entries,
        });
        let set = Arc::new(MaterialTextures { bind_group, bits, has_alpha });
        self.sets.insert(textures.clone(), Arc::clone(&set));
        set
    }

    /// The sampler for (how s, t, r go on; nearest), made once. Linear filtering everywhere gets 16× anisotropy
    /// (Giza's terrain asks for it); a nearest magnification filter cannot have it.
    fn sampler(&mut self, key: ([wgpu::AddressMode; 3], bool)) -> wgpu::Sampler {
        let device = &self.device;
        self.samplers
            .entry(key)
            .or_insert_with(|| {
                let (address, nearest) = key;
                device.create_sampler(&wgpu::SamplerDescriptor {
                    label: Some("material sampler"),
                    address_mode_u: address[0],
                    address_mode_v: address[1],
                    address_mode_w: address[2],
                    mag_filter: if nearest { wgpu::FilterMode::Nearest } else { wgpu::FilterMode::Linear },
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Linear,
                    anisotropy_clamp: if nearest { 1 } else { 16 },
                    ..Default::default()
                })
            })
            .clone()
    }

    /// A surface's 3D texture, uploaded once per [`x3d_scene::Volume3D`].
    fn volume(&mut self, v: &x3d_scene::Volume3D) -> Option<Arc<GpuTexture>> {
        if let Some(cached) = self.volumes.get(v) {
            return cached.clone();
        }
        let max = self.device.limits().max_texture_dimension_3d;
        let t = &v.0;
        let loaded = if t.size.iter().any(|&n| n > max || n == 0) {
            log::warn!("{}: {:?} texels is past this GPU's 3D texture limit {max}; drawn untextured", t.label, t.size);
            None
        } else {
            Some(Arc::new(upload_3d(&self.device, &self.queue, t)))
        };
        self.volumes.insert(v.clone(), loaded.clone());
        loaded
    }

    fn image(&mut self, t: &x3d_scene::TextureRef) -> Option<Arc<GpuTexture>> {
        if let Some(id) = t.rendered_id() {
            return self.rendered_target(id);
        }
        let path = t.path.as_path();
        if let Some(cached) = self.images.get(path) {
            return cached.clone();
        }
        // `data:` urls arrive decoded; files are read here.
        let decoded = match &t.inline {
            Some(bytes) => image::load_from_memory(bytes),
            None => image::open(path),
        };
        let loaded = match decoded {
            Ok(img) => {
                let label = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                Some(Arc::new(upload(&self.device, &self.queue, img.to_rgba8(), &label)))
            }
            Err(e) => {
                log::warn!("texture {}: {e}", path.display());
                None
            }
        };
        self.images.insert(path.to_owned(), loaded.clone());
        loaded
    }
}

/// Upload a 3D texture (one level: 3D mipmaps would cost a seventh more for little on a surface).
fn upload_3d(device: &wgpu::Device, queue: &wgpu::Queue, t: &x3d_scene::Texture3D) -> GpuTexture {
    let [w, h, d] = t.size;
    let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&t.label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        texture.as_image_copy(),
        &t.data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
        size,
    );
    let has_alpha = t.data.chunks_exact(4).any(|p| p[3] < 250);
    GpuTexture { view: texture.create_view(&Default::default()), has_alpha, bytes: t.data.len() as u64 }
}

/// A texture's picture, from its `data:` bytes or its file.
fn decode(t: &x3d_scene::TextureRef) -> Option<image::RgbaImage> {
    let decoded = match &t.inline {
        Some(bytes) => image::load_from_memory(bytes),
        None => image::open(&t.path),
    };
    match decoded {
        Ok(img) => Some(img.to_rgba8()),
        Err(e) => {
            log::warn!("texture {}: {e}", t.path.display());
            None
        }
    }
}

/// Upload pictures as the layers of one 2D array with a full mip chain, each resized to the largest (at most
/// 4096 on a side).
/// The fewest layers an array texture gets, so that the WebGL2 backend keeps it an array.
pub(crate) const ARRAY_MIN_LAYERS: u32 = 2;

/// How a picture goes on past its edges.
fn address(repeat: bool, mirror: bool) -> wgpu::AddressMode {
    match (repeat, mirror) {
        (true, true) => wgpu::AddressMode::MirrorRepeat,
        (true, false) => wgpu::AddressMode::Repeat,
        (false, _) => wgpu::AddressMode::ClampToEdge,
    }
}

/// Repeat the last picture (or white) until there are `ARRAY_MIN_LAYERS`.
fn pad_layers(images: &mut Vec<image::RgbaImage>) {
    while images.len() < ARRAY_MIN_LAYERS as usize {
        let pad = images.last().cloned().unwrap_or_else(|| image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4])));
        images.push(pad);
    }
}

fn upload_layers(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut images: Vec<image::RgbaImage>,
    label: &str,
) -> GpuTexture {
    // Two layers at least: WebGL2 binds a one-layer texture as a plain 2D texture, and the shader's
    // texture_2d_array then fails every draw ("Mismatch between texture format and sampler type").
    pad_layers(&mut images);
    let (w, h) = images
        .iter()
        .map(image::ImageBuffer::dimensions)
        .max_by_key(|&(w, h)| u64::from(w) * u64::from(h))
        .unwrap_or((1, 1));
    let (w, h) = (w.clamp(1, 4096), h.clamp(1, 4096));
    let levels = w.max(h).ilog2() + 1;
    let n = images.len() as u32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: n },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    let mut has_alpha = false;
    for (layer, img) in images.into_iter().enumerate() {
        has_alpha |= img.pixels().any(|p| p.0[3] < 250);
        let mut level_img = if img.dimensions() == (w, h) {
            img
        } else {
            image::imageops::resize(&img, w, h, image::imageops::FilterType::Triangle)
        };
        for level in 0..levels {
            let (lw, lh) = level_img.dimensions();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &level_img,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * lw), rows_per_image: Some(lh) },
                wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
            );
            bytes += u64::from(4 * lw * lh);
            if level + 1 < levels {
                let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
                level_img = image::imageops::resize(&level_img, nw, nh, image::imageops::FilterType::Triangle);
            }
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    GpuTexture { view, has_alpha, bytes }
}

/// Upload an image with a full mip chain.
fn upload(device: &wgpu::Device, queue: &wgpu::Queue, img: image::RgbaImage, label: &str) -> GpuTexture {
    let (w, h) = img.dimensions();
    // 🦀 `ilog2` on integers: a 1024-wide texture has 11 levels (1024 … 1).
    let levels = w.max(h).max(1).ilog2() + 1;
    let has_alpha = img.pixels().any(|p| p.0[3] < 250);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // Plain Unorm, not *Srgb*: the shader decides how to read each slot
        // (classic X3D uses colours as they are; PBR decodes base/emissive).
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    let mut level_img = img;
    for level in 0..levels {
        let (lw, lh) = level_img.dimensions();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &level_img,
            // write_texture has no 256-byte row rule (only buffer copies do).
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * lw), rows_per_image: Some(lh) },
            wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
        );
        bytes += u64::from(4 * lw * lh);
        if level + 1 < levels {
            let (nw, nh) = ((lw / 2).max(1), (lh / 2).max(1));
            level_img = image::imageops::resize(&level_img, nw, nh, image::imageops::FilterType::Triangle);
        }
    }
    GpuTexture { view: texture.create_view(&Default::default()), has_alpha, bytes }
}

/// Upload a cube (six RGBA8 faces of `size`², GPU order) with a full mip chain.
fn upload_cube(device: &wgpu::Device, queue: &wgpu::Queue, size: u32, faces: &[Vec<u8>; 6], label: &str) -> GpuTexture {
    let levels = size.max(1).ilog2() + 1;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let mut bytes = 0u64;
    for (f, texels) in faces.iter().enumerate() {
        let Some(mut img) = image::RgbaImage::from_raw(size, size, texels.clone()) else { continue };
        for level in 0..levels {
            let s = img.width();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: f as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &img,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * s), rows_per_image: Some(s) },
                wgpu::Extent3d { width: s, height: s, depth_or_array_layers: 1 },
            );
            bytes += u64::from(4 * s * s);
            if level + 1 < levels {
                let n = (s / 2).max(1);
                img = image::imageops::resize(&img, n, n, image::imageops::FilterType::Triangle);
            }
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    GpuTexture { view, has_alpha: false, bytes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_textures_keep_two_layers() {
        let mut none = Vec::new();
        pad_layers(&mut none);
        assert_eq!(none.len(), 2);
        let red = image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]));
        let mut one = vec![red.clone()];
        pad_layers(&mut one);
        assert_eq!(one, vec![red.clone(), red.clone()]);
        let mut three = vec![red.clone(); 3];
        pad_layers(&mut three);
        assert_eq!(three.len(), 3);
    }
}

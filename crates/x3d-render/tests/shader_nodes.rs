//! The shader nodes beyond GLSL ComposedShaders: WGSL (a project extension), ProgramShader with
//! ShaderPrograms, and PackagedShader.

use x3d_render::{Gpu, RenderSettings, Shot, render_scene};

fn gpu() -> Option<Gpu> {
    x3d_render::validation::install("warn");
    match Gpu::headless(x3d_render::Backend::Auto) {
        Ok(g) => Some(g),
        Err(e) if std::env::var_os("X3D_REQUIRE_GPU").is_some() => panic!("X3D_REQUIRE_GPU is set: {e}"),
        Err(e) => {
            eprintln!("SKIPPED GPU test (no adapter): {e}");
            None
        }
    }
}

fn scene(body: &str) -> x3d_scene::Scene {
    x3d_scene::parse_str(&format!("<X3D><Scene><Viewpoint position='0 0 5'/>{body}</Scene></X3D>")).unwrap()
}

fn centre(s: &x3d_scene::Scene, gpu: &Gpu) -> [u8; 4] {
    let shot = Shot { size: (64, 64), msaa: 1, settings: RenderSettings::default(), viewpoint: None };
    render_scene(gpu, s, &shot).unwrap().get_pixel(32, 32).0
}

fn close(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.abs_diff(y) <= 1)
}

/// The uniform block and the vertex stage every WGSL test shares.
const WGSL_VERTEX: &str = "
struct X3D { x3d_ProjectionMatrix: mat4x4f, x3d_ModelViewMatrix: mat4x4f, tint: vec3f }
@group(0) @binding(0) var<uniform> u: X3D;
@vertex fn vs(@location(0) p: vec3f) -> @builtin(position) vec4f {
    return u.x3d_ProjectionMatrix * u.x3d_ModelViewMatrix * vec4f(p, 1.0);
}";

const WGSL_FRAGMENT: &str = "
struct X3D { x3d_ProjectionMatrix: mat4x4f, x3d_ModelViewMatrix: mat4x4f, tint: vec3f }
@group(0) @binding(0) var<uniform> u: X3D;
@fragment fn fs() -> @location(0) vec4f { return vec4f(u.tint, 1.0); }";

#[test]
fn a_wgsl_composed_shader_paints_with_its_field_and_a_route_repaints_it() {
    let Some(gpu) = gpu() else { return };
    let body = format!(
        "<Shape><Appearance><Material/>
           <ComposedShader DEF='Paint' language='WGSL'>
             <field name='tint' type='SFVec3f' accessType='inputOutput' value='0 0 1'/>
             <ShaderPart type='VERTEX'><![CDATA[{WGSL_VERTEX}]]></ShaderPart>
             <ShaderPart type='FRAGMENT'><![CDATA[{WGSL_FRAGMENT}]]></ShaderPart>
           </ComposedShader></Appearance><Box size='2 2 2'/></Shape>
         <TimeSensor DEF='Clock' cycleInterval='1' loop='true'/>
         <ColorInterpolator DEF='Fade' key='0 1' keyValue='1 1 0, 1 1 0'/>
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Fade' toField='set_fraction'/>
         <ROUTE fromNode='Fade' fromField='value_changed' toNode='Paint' toField='tint'/>"
    );
    let mut s = scene(&body);
    assert!(s.shaders[0].wgsl);
    assert!(close(centre(&s, &gpu), [0, 0, 255, 255]), "{:?}", centre(&s, &gpu));
    s.advance(0.5);
    assert!(close(centre(&s, &gpu), [255, 255, 0, 255]), "{:?}", centre(&s, &gpu));
}

#[test]
fn a_program_shader_takes_its_programs_and_their_fields() {
    let Some(gpu) = gpu() else { return };
    let body = format!(
        "<Shape><Appearance><Material diffuseColor='1 0 0'/>
           <ProgramShader language='WGSL'>
             <ShaderProgram type='VERTEX'><![CDATA[{WGSL_VERTEX}]]></ShaderProgram>
             <ShaderProgram DEF='Frag' type='FRAGMENT'>
               <field name='tint' type='SFColor' accessType='inputOutput' value='0 1 0'/>
               <![CDATA[{WGSL_FRAGMENT}]]></ShaderProgram>
           </ProgramShader></Appearance><Box size='2 2 2'/></Shape>
         <TimeSensor DEF='Clock' cycleInterval='1' loop='true'/>
         <ColorInterpolator DEF='Fade' key='0 1' keyValue='1 0 1, 1 0 1'/>
         <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Fade' toField='set_fraction'/>
         <ROUTE fromNode='Fade' fromField='value_changed' toNode='Frag' toField='tint'/>"
    );
    let mut s = scene(&body);
    assert!(close(centre(&s, &gpu), [0, 255, 0, 255]), "{:?}", centre(&s, &gpu));
    s.advance(0.5);
    assert!(close(centre(&s, &gpu), [255, 0, 255, 255]), "a ROUTE to the ShaderProgram: {:?}", centre(&s, &gpu));
}

#[test]
fn a_glsl_program_shader_works_like_a_composed_shader() {
    let Some(gpu) = gpu() else { return };
    let s = scene(
        "<Shape><Appearance><Material/>
           <ProgramShader>
             <ShaderProgram type='VERTEX'><![CDATA[#version 300 es
               precision highp float;
               uniform mat4 x3d_ProjectionMatrix; uniform mat4 x3d_ModelViewMatrix; in vec4 x3d_Vertex;
               void main() { gl_Position = x3d_ProjectionMatrix * x3d_ModelViewMatrix * x3d_Vertex; }]]></ShaderProgram>
             <ShaderProgram type='FRAGMENT'><field name='k' type='SFFloat' value='0.5'/><![CDATA[#version 300 es
               precision highp float; uniform float k; out vec4 c;
               void main() { c = vec4(k, k, k, 1.0); }]]></ShaderProgram>
           </ProgramShader></Appearance><Box size='2 2 2'/></Shape>",
    );
    let c = centre(&s, &gpu);
    assert!(c[0].abs_diff(128) <= 2 && c[0] == c[1] && c[1] == c[2], "{c:?}");
}

#[test]
fn a_packaged_shader_is_one_wgsl_module_and_other_languages_fall_through() {
    let Some(gpu) = gpu() else { return };
    let module = format!("{WGSL_VERTEX}\n@fragment fn fs() -> @location(0) vec4f {{ return vec4f(u.tint.zyx, 1.0); }}");
    let body = format!(
        "<Shape><Appearance><Material diffuseColor='0 0 0' emissiveColor='0 0 0'/>
           <PackagedShader language='Cg' url='\"shader.cgfx\"'/>
           <PackagedShader language='WGSL'>
             <field name='tint' type='SFVec3f' value='1 0.5 0'/><![CDATA[{module}]]></PackagedShader>
         </Appearance><Box size='2 2 2'/></Shape>"
    );
    let s = scene(&body);
    assert_eq!(s.shaders.len(), 1);
    assert!(s.report.unsupported.is_empty(), "the Cg one is passed over for the WGSL one: {:?}", s.report.unsupported);
    let c = centre(&s, &gpu);
    assert!(close(c, [0, 128, 255, 255]), "{c:?}");
    // With no shader it can run, the Cg one is reported.
    let s = scene(
        "<Shape><Appearance><Material/><PackagedShader language='Cg' url='\"a.cgfx\"'/></Appearance><Box/></Shape>",
    );
    assert!(
        s.report.unsupported.keys().any(|k| k.starts_with("PackagedShader language='CG'")),
        "{:?}",
        s.report.unsupported
    );
}

#[test]
fn shaders_cli_compiles_wgsl() {
    let s = scene(&format!(
        "<Shape><Appearance><ComposedShader language='WGSL'>
           <ShaderPart type='VERTEX'><![CDATA[{WGSL_VERTEX}]]></ShaderPart>
           <ShaderPart type='FRAGMENT'><![CDATA[fn broken( -> {{]]></ShaderPart>
         </ComposedShader></Appearance><Box/></Shape>"
    ));
    let e = x3d_render::custom::compile(&s.shaders[0], false).unwrap_err();
    assert!(e.contains("fragment module"), "{e}");
    let ok = scene(&format!(
        "<Shape><Appearance><ComposedShader language='WGSL'>
           <ShaderPart type='VERTEX'><![CDATA[{WGSL_VERTEX}]]></ShaderPart>
           <ShaderPart type='FRAGMENT'><![CDATA[{WGSL_FRAGMENT}]]></ShaderPart>
         </ComposedShader></Appearance><Box/></Shape>"
    ));
    let c = x3d_render::custom::compile(&ok.shaders[0], false).unwrap();
    assert_eq!(c.entries, ("vs".to_owned(), "fs".to_owned()));
    let names: Vec<&str> = c.block.members.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, ["x3d_ProjectionMatrix", "x3d_ModelViewMatrix", "tint"]);
}

/// Runs last under `--test-threads=1` (libtest sorts by name): no wgpu validation error escaped an
/// error scope in this binary. wgpu only logs those, and a rejected command draws nothing.
#[test]
fn zz_wgpu_validation_stayed_clean() {
    let n = x3d_render::gpu::uncaptured_errors();
    assert!(
        n == 0,
        "{n} uncaptured wgpu validation error(s): {}",
        x3d_render::gpu::last_uncaptured_errors().join(" | ")
    );
}

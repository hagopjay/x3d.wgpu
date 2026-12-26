//! PROTO expansion: a scene written with PROTOs must load and animate exactly
//! like the same scene written out by hand. Each check has a control that
//! changes one thing and must break the match.
#![allow(clippy::unwrap_used)]

use x3d_scene::{Scene, parse_str};

/// What two scenes must agree on: geometry drawn, and every transform and
/// material at several times as the event graph runs.
fn signature(xml: &str) -> Vec<String> {
    let mut s = parse_str(xml).unwrap();
    let mut out = vec![format!(
        "draws {} triangles {} routes {}",
        s.draws.len(),
        s.report.stats.triangles,
        s.report.stats.routes
    )];
    out.push(format!("{:?}", s.draws.iter().map(|d| d.material.diffuse.to_array()).collect::<Vec<_>>()));
    // Geometry as drawn: each draw's world box (catches a size that never arrived).
    let r = |v: glam::Vec3| v.to_array().map(|x| (x * 1e4).round() / 1e4);
    out.push(format!(
        "{:?}",
        s.draws
            .iter()
            .map(|d| {
                let b = d.world_bounds();
                (r(b.min), r(b.max))
            })
            .collect::<Vec<_>>()
    ));
    for t in [0.0, 0.37, 1.3, 2.71, 5.5] {
        s.advance(t);
        out.push(frame(&s, t));
    }
    out
}

fn frame(s: &Scene, t: f64) -> String {
    let r = |v: f32| (v * 1e4).round() / 1e4;
    let worlds: Vec<Vec<f32>> = s.nodes.iter().map(|n| n.world.to_cols_array().map(r).to_vec()).collect();
    let mats: Vec<String> = s.materials.iter().map(|m| format!("{:?}", m.diffuse)).collect();
    format!("t={t} worlds={worlds:?} materials={mats:?} switches={:?}", s.switches)
}

const SPINNER: &str = "
<ProtoDeclare name='Spinner'>
 <ProtoInterface>
  <field name='color' type='SFColor' accessType='inputOutput' value='1 0 0'/>
  <field name='period' type='SFTime' accessType='initializeOnly' value='2'/>
  <field name='size' type='SFVec3f' accessType='initializeOnly' value='1 1 1'/>
 </ProtoInterface>
 <ProtoBody>
  <Transform DEF='T'>
   <Shape><Appearance><Material DEF='M'><IS><connect nodeField='diffuseColor' protoField='color'/></IS></Material></Appearance>
    <Box><IS><connect nodeField='size' protoField='size'/></IS></Box></Shape>
  </Transform>
  <TimeSensor DEF='Clock' loop='true'><IS><connect nodeField='cycleInterval' protoField='period'/></IS></TimeSensor>
  <OrientationInterpolator DEF='Turn' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 3.14 0 1 0 6.28'/>
  <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Turn' toField='set_fraction'/>
  <ROUTE fromNode='Turn' fromField='value_changed' toNode='T' toField='set_rotation'/>
 </ProtoBody>
</ProtoDeclare>";

fn with_protos(swap: bool, route_to: &str) -> String {
    let (a, b) = if swap { ("1 0 0", "0 0 1") } else { ("0 0 1", "1 0 0") };
    format!(
        "<X3D><Scene>{SPINNER}
         <ProtoInstance name='Spinner' DEF='A'><fieldValue name='color' value='{a}'/><fieldValue name='period' value='4'/></ProtoInstance>
         <Transform translation='3 0 0'>
          <ProtoInstance name='Spinner' DEF='B'><fieldValue name='color' value='{b}'/><fieldValue name='size' value='2 0.5 1'/></ProtoInstance>
         </Transform>
         <TimeSensor DEF='Blink' cycleInterval='1' loop='true'/>
         <ColorInterpolator DEF='Fade' key='0 1' keyValue='1 1 0 0 1 1'/>
         <ROUTE fromNode='Blink' fromField='fraction_changed' toNode='Fade' toField='set_fraction'/>
         <ROUTE fromNode='Fade' fromField='value_changed' toNode='{route_to}' toField='set_color'/>
        </Scene></X3D>"
    )
}

/// The same scene, written out by hand.
const BY_HAND: &str = "<X3D><Scene>
  <Transform DEF='AT'>
   <Shape><Appearance><Material DEF='AM' diffuseColor='0 0 1'/></Appearance><Box size='1 1 1'/></Shape>
  </Transform>
  <TimeSensor DEF='AClock' loop='true' cycleInterval='4'/>
  <OrientationInterpolator DEF='ATurn' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 3.14 0 1 0 6.28'/>
  <ROUTE fromNode='AClock' fromField='fraction_changed' toNode='ATurn' toField='set_fraction'/>
  <ROUTE fromNode='ATurn' fromField='value_changed' toNode='AT' toField='set_rotation'/>
  <Transform translation='3 0 0'>
   <Transform DEF='BT'>
    <Shape><Appearance><Material DEF='BM' diffuseColor='1 0 0'/></Appearance><Box size='2 0.5 1'/></Shape>
   </Transform>
  </Transform>
  <TimeSensor DEF='BClock' loop='true' cycleInterval='2'/>
  <OrientationInterpolator DEF='BTurn' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 3.14 0 1 0 6.28'/>
  <ROUTE fromNode='BClock' fromField='fraction_changed' toNode='BTurn' toField='set_fraction'/>
  <ROUTE fromNode='BTurn' fromField='value_changed' toNode='BT' toField='set_rotation'/>
  <TimeSensor DEF='Blink' cycleInterval='1' loop='true'/>
  <ColorInterpolator DEF='Fade' key='0 1' keyValue='1 1 0 0 1 1'/>
  <ROUTE fromNode='Blink' fromField='fraction_changed' toNode='Fade' toField='set_fraction'/>
  <ROUTE fromNode='Fade' fromField='value_changed' toNode='BM' toField='set_diffuseColor'/>
 </Scene></X3D>";

#[test]
fn protos_load_and_animate_exactly_like_the_scene_written_by_hand() {
    let (p, h) = (signature(&with_protos(false, "B")), signature(BY_HAND));
    let s = parse_str(&with_protos(false, "B")).unwrap();
    assert_eq!(s.report.stats.proto_instances, 2);
    assert!(s.report.warnings.is_empty(), "{:?}", s.report.warnings);
    for (a, b) in p.iter().zip(&h) {
        assert_eq!(a, b);
    }
    assert_eq!(p.len(), h.len());
}

#[test]
fn control_swapped_field_values_must_differ() {
    assert_ne!(signature(&with_protos(true, "B")), signature(BY_HAND));
}

#[test]
fn control_a_route_to_the_other_instance_must_differ() {
    assert_ne!(signature(&with_protos(false, "A")), signature(BY_HAND));
}

#[test]
fn control_a_dropped_connect_must_differ() {
    let broken = with_protos(false, "B").replacen("<IS><connect nodeField='size' protoField='size'/></IS>", "", 1);
    assert_ne!(signature(&broken), signature(BY_HAND));
}

/// MFNode fields, nested instances, USE of an instance, and a later body root that only runs.
#[test]
fn node_fields_nesting_and_use() {
    let xml = "<X3D><Scene>
      <ProtoDeclare name='Dot'>
        <ProtoInterface><field name='c' type='SFColor' accessType='initializeOnly' value='1 1 1'/></ProtoInterface>
        <ProtoBody><Shape><Appearance><Material><IS><connect nodeField='diffuseColor' protoField='c'/></IS></Material></Appearance><Sphere/></Shape></ProtoBody>
      </ProtoDeclare>
      <ProtoDeclare name='Holder'>
        <ProtoInterface>
          <field name='kids' type='MFNode' accessType='inputOutput'/>
          <field name='tint' type='SFColor' accessType='initializeOnly' value='0 1 0'/>
        </ProtoInterface>
        <ProtoBody>
          <Group><IS><connect nodeField='children' protoField='kids'/></IS>
            <ProtoInstance name='Dot'><IS><connect nodeField='c' protoField='tint'/></IS></ProtoInstance>
          </Group>
        </ProtoBody>
      </ProtoDeclare>
      <ProtoInstance name='Holder' DEF='H'>
        <fieldValue name='kids'><Shape><Box/></Shape><Transform translation='2 0 0'><ProtoInstance name='Dot' DEF='D'/></Transform></fieldValue>
        <fieldValue name='tint' value='0.2 0.4 0.6'/>
      </ProtoInstance>
      <Transform translation='0 3 0'><ProtoInstance name='Dot' USE='D'/></Transform>
    </Scene></X3D>";
    let s = parse_str(xml).unwrap();
    assert!(s.report.warnings.is_empty(), "{:?}", s.report.warnings);
    // Box + Dot (kids) + tinted Dot (nested) + the USE of D = 4 draws.
    assert_eq!(s.draws.len(), 4, "{:?}", s.report);
    let colors: Vec<String> = s.draws.iter().map(|d| format!("{:.1?}", d.material.diffuse.to_array())).collect();
    assert!(colors.iter().any(|c| c == "[0.2, 0.4, 0.6]"), "the tint reached the nested instance: {colors:?}");
}

#[test]
fn unknown_proto_names_are_reported_not_dropped_silently() {
    let s = parse_str("<X3D><Scene><ProtoInstance name='Nowhere'/></Scene></X3D>").unwrap();
    assert!(s.report.warnings.iter().any(|w| w.contains("Nowhere")), "{:?}", s.report.warnings);
}

#[test]
fn extern_protos_load_from_the_scene_folder() {
    let dir = std::env::temp_dir().join(format!("x3d-proto-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("lib.x3d"),
        "<X3D><Scene><ProtoDeclare name='Cube'><ProtoInterface>\
         <field name='s' type='SFVec3f' accessType='initializeOnly' value='1 1 1'/></ProtoInterface>\
         <ProtoBody><Shape><Box><IS><connect nodeField='size' protoField='s'/></IS></Box></Shape></ProtoBody>\
         </ProtoDeclare></Scene></X3D>",
    )
    .unwrap();
    std::fs::write(
        dir.join("main.x3d"),
        "<X3D><Scene><ExternProtoDeclare name='Block' url='\"lib.x3d#Cube\"'>\
         <field name='s' type='SFVec3f' accessType='initializeOnly'/></ExternProtoDeclare>\
         <ProtoInstance name='Block'><fieldValue name='s' value='2 2 2'/></ProtoInstance></Scene></X3D>",
    )
    .unwrap();
    let s = x3d_scene::load(dir.join("main.x3d")).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(s.report.warnings.is_empty(), "{:?}", s.report.warnings);
    assert_eq!(s.draws.len(), 1);
    let ext = s.bounds();
    assert!((ext.max.x - ext.min.x - 2.0).abs() < 1e-5, "size 2 reached the extern body: {ext:?}");
}

/// Replay a Loom bridge step file on `xml`: (event steps judged, of which wrong, steps not run).
/// Steps that set or read an MFFloat (this runtime's events carry single values only) and
/// the D1 pair that depends on them are not run; "ours only" JS steps belong to that bridge.
fn replay(xml: &str, steps: &str) -> (usize, Vec<String>, usize) {
    use x3d_scene::runtime::Value;
    let mut s = x3d_scene::parse_str(xml).unwrap();
    let steps: serde_json::Value = serde_json::from_str(steps).unwrap();
    let (mut judged, mut wrong, mut not_run, mut t) = (0, Vec::new(), 0, 0.0);
    let mut last: Vec<(String, String, Value)> = Vec::new();
    let mut skip_d1 = false;
    for step in steps["steps"].as_array().unwrap() {
        if let Some(set) = step.get("set") {
            let (def, field) = (set[0].as_str().unwrap(), set[1].as_str().unwrap());
            if set.get(3).is_some() {
                not_run += 1; // an MF value
                skip_d1 = def == "D1";
                continue;
            }
            if skip_d1 && def == "D1" {
                skip_d1 = false;
                not_run += 1;
                last.clear();
                continue;
            }
            t += 0.1;
            last = s.inject(def, field, Value::Float(set[2].as_f64().unwrap() as f32), t);
        } else if let Some(ev) = step.get("event") {
            let (def, field, want) = (ev[0].as_str().unwrap(), ev[1].as_str().unwrap(), ev[2].as_f64().unwrap() as f32);
            if last.is_empty() && not_run > 0 && def == "D1" {
                not_run += 1;
                continue;
            }
            let ends = s.interface(def, field);
            let got: Vec<f32> = last
                .iter()
                .filter(|(d, f, _)| ends.iter().any(|(ed, ef)| ed == d && ef == f))
                .filter_map(|(_, _, v)| if let Value::Float(f) = v { Some(*f) } else { None })
                .collect();
            if !got.iter().any(|g| (g - want).abs() < 1e-5) {
                wrong.push(format!("{def}.{field}: expected {want}, got {got:?}"));
            }
            judged += 1;
        } else {
            not_run += 1; // expect of an MF field, reset, ours-only JS
        }
    }
    (judged, wrong, not_run)
}

fn loom_fixture() -> (String, String) {
    let dir = format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"));
    (
        std::fs::read_to_string(format!("{dir}/ProtoInstance.x3d")).unwrap(),
        std::fs::read_to_string(format!("{dir}/ProtoInstance.test.json")).unwrap(),
    )
}

/// The Loom bridge's ProtoInstance fixture (x3d.loom, x3d.webgpu/bridge/fixtures), replayed
/// on this runtime. Its event steps passed 19/19 against X_ITE 16.6.0 (bridge batch 12), so
/// the expectations are X_ITE's.
#[test]
fn the_loom_bridge_proto_fixture_agrees_with_x_ites_expectations() {
    let (xml, steps) = loom_fixture();
    let (judged, wrong, not_run) = replay(&xml, &steps);
    eprintln!(
        "Loom ProtoInstance fixture: {judged} event steps judged, {} wrong; {not_run} steps not run here",
        wrong.len()
    );
    assert!(wrong.is_empty(), "{wrong:?}");
    assert_eq!(judged, 7);
}

#[test]
fn control_one_changed_field_value_is_caught_by_the_fixture() {
    let (xml, steps) = loom_fixture();
    let mutated =
        xml.replacen("<fieldValue name=\"values\" value=\"0 10\"/>", "<fieldValue name=\"values\" value=\"0 9\"/>", 1);
    assert_ne!(mutated, xml, "the mutation applied");
    let (_, wrong, _) = replay(&mutated, &steps);
    eprintln!("control (D2 values 0 10 -> 0 9): {wrong:?}");
    assert!(wrong.iter().any(|w| w.starts_with("D2.output")), "{wrong:?}");
}

/// A PROTO body names `Swarm`, `Clock` and `Outer`. With `inside`, the body defines them itself;
/// without, they exist only at the top level of the scene, outside the instance.
fn thief(inside: bool) -> String {
    let own = if inside {
        "<Group DEF='Swarm'><Transform/><Transform/></Group><TimeSensor DEF='Clock' loop='true'/>\
         <Shape DEF='Outer'><Box/></Shape>"
    } else {
        ""
    };
    format!(
        "<X3D version='4.0'><Scene>\
         <ProtoDeclare name='Thief'><ProtoInterface/><ProtoBody>\
           <Group>{own}\
             <Transform DEF='Mine'><Shape USE='Outer'/></Transform>\
             <Script DEF='Code' url='\"boids.wasm\"'>\
               <MetadataString name='bind' value='\"Swarm\" \"translation\" \"rw\"'/>\
             </Script>\
             <PositionInterpolator DEF='Path' key='0 1' keyValue='0 0 0 1 0 0'/>\
             <ROUTE fromNode='Clock' fromField='fraction_changed' toNode='Path' toField='set_fraction'/>\
             <ROUTE fromNode='Path' fromField='value_changed' toNode='Mine' toField='set_translation'/>\
           </Group>\
         </ProtoBody></ProtoDeclare>\
         <Group DEF='Swarm'><Transform/><Transform/><Transform/></Group>\
         <TimeSensor DEF='Clock' loop='true'/>\
         <Shape DEF='Outer'><Sphere/></Shape>\
         <ProtoInstance name='Thief' DEF='T'/>\
         </Scene></X3D>"
    )
}

#[test]
fn a_proto_body_cannot_reach_names_outside_its_instance() {
    // Each PROTO body is its own name scope (ISO/IEC 19775-1, 4.4.4.3): a name the body does not define is
    // not the scene's name of the same spelling. Reaching outward is refused and reported.
    let s = parse_str(&thief(false)).unwrap();
    eprintln!(
        "warnings: {:?}; bind targets {:?}; routes {}; draws {}",
        s.report.warnings,
        s.scripts[0].binds.iter().map(|b| b.targets.len()).collect::<Vec<_>>(),
        s.report.stats.routes,
        s.draws.len()
    );
    for name in ["Swarm", "Clock", "Outer"] {
        assert!(
            s.report.warnings.iter().any(|w| w.contains(&format!("'{name}'")) && w.contains("outside")),
            "{name} refused and reported: {:?}",
            s.report.warnings
        );
    }
    assert!(s.scripts[0].binds.is_empty(), "the Script may not bind the outer Swarm: {:?}", s.scripts[0].binds);
    assert_eq!(s.report.stats.routes, 1, "only the route between the body's own nodes stays");
    assert_eq!(s.draws.len(), 1, "the outer Sphere is drawn once, not again through the body's USE");
}

#[test]
fn the_same_names_defined_inside_the_body_still_work() {
    let s = parse_str(&thief(true)).unwrap();
    assert!(!s.report.warnings.iter().any(|w| w.contains("outside")), "{:?}", s.report.warnings);
    assert_eq!(s.scripts[0].binds.len(), 1);
    assert_eq!(s.scripts[0].binds[0].targets.len(), 2, "the body's own Swarm (2), not the scene's (3)");
    assert_eq!(s.report.stats.routes, 2);
}

/// 4.4.5.3: an EXTERNPROTO url without a `#Name` fragment means the file's first PROTO; urls that give no file
/// are passed over; `fieldValue` on the instance wins over the file's default (4.4.5.2).
#[test]
fn an_externproto_url_without_a_fragment_uses_the_first_proto() {
    use x3d_scene::runtime::Value;
    let dir = std::env::temp_dir().join(format!("x3d-externproto-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let proto = |name: &str, key: i32| {
        format!(
            "<ProtoDeclare name='{name}'><ProtoInterface>\
             <field name='key' type='SFInt32' accessType='inputOutput' value='{key}'/>\
             <field name='fire' type='SFBool' accessType='inputOnly'/>\
             <field name='value' type='SFInt32' accessType='outputOnly'/></ProtoInterface>\
             <ProtoBody><IntegerTrigger><IS><connect nodeField='integerKey' protoField='key'/>\
             <connect nodeField='set_boolean' protoField='fire'/>\
             <connect nodeField='triggerValue' protoField='value'/></IS></IntegerTrigger></ProtoBody></ProtoDeclare>"
        )
    };
    std::fs::write(
        dir.join("lib.x3d"),
        format!("<X3D><Scene>{}{}</Scene></X3D>", proto("First", 40), proto("Second", 26)),
    )
    .unwrap();
    let scene = |instance: &str| {
        x3d_scene::parse_str_in(
            &format!(
                "<X3D><Scene><ExternProtoDeclare name='Ext' url='\"missing.x3d\" \"lib.x3d\"'>\
                 <field name='key' type='SFInt32' accessType='inputOutput'/>\
                 <field name='fire' type='SFBool' accessType='inputOnly'/>\
                 <field name='value' type='SFInt32' accessType='outputOnly'/></ExternProtoDeclare>\
                 {instance}<IntegerTrigger DEF='R'/>\
                 <ROUTE fromNode='I' fromField='value' toNode='R' toField='set_integerKey'/></Scene></X3D>"
            ),
            &dir,
            &x3d_scene::LoadOptions::default(),
        )
        .unwrap()
    };
    let key = |s: &mut x3d_scene::Scene| {
        let e = s.inject("I", "fire", Value::Bool(true), 1.0);
        e.iter().find(|(d, f, _)| d == "R" && f == "integerKey").map(|x| x.2)
    };
    assert_eq!(key(&mut scene("<ProtoInstance DEF='I' name='Ext'/>")), Some(Value::Int(40)));
    let mut given = scene("<ProtoInstance DEF='I' name='Ext'><fieldValue name='key' value='100'/></ProtoInstance>");
    assert_eq!(key(&mut given), Some(Value::Int(100)));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_prototype_declared_inside_a_prototype_keeps_its_own_is_routes() {
    // The outer body is instanced; the inner declaration's DEF 'X' and its IS belong to the inner one.
    let xml = r#"<X3D profile="Full" version="4.0"><Scene>
      <ProtoDeclare name="Outer"><ProtoInterface>
          <field name="k" type="SFInt32" accessType="inputOutput" value="1"/></ProtoInterface>
        <ProtoBody>
          <ProtoDeclare name="Inner"><ProtoInterface>
              <field name="x" type="SFInt32" accessType="inputOutput" value="1"/></ProtoInterface>
            <ProtoBody><IntegerTrigger DEF="X"><IS><connect nodeField="integerKey" protoField="x"/></IS></IntegerTrigger></ProtoBody>
          </ProtoDeclare>
          <Group/>
        </ProtoBody>
      </ProtoDeclare>
      <ProtoInstance name="Outer" DEF="I"/></Scene></X3D>"#;
    x3d_scene::parse_str(xml).unwrap();
}

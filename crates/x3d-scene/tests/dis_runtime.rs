//! The DIS nodes at run time: what they do, not that they parse (Live DIS lesson 1). Two scenes talk through
//! byte buffers, as two hosts would through UDP.

use glam::{Quat, Vec3};
use x3d_scene::dis::codec::{self, EntityId, EntityState, Pdu};
use x3d_scene::dis::runtime::Frame;
use x3d_scene::runtime::{AnimNode, Behaviour, Local};
use x3d_scene::{Scene, parse_str};

const ORIGIN: &str = "<MetadataDouble name='localOriginLatLonHeight' value='36.6 -122.5 0'/>";

fn scene(body: &str) -> Scene {
    parse_str(&format!("<X3D><Scene>{ORIGIN}{body}</Scene></X3D>")).expect("parses")
}

/// The translation of the first transform node of EspduTransform `i`.
fn shown(s: &Scene, i: usize) -> Vec3 {
    let n = s.dis.espdus[i].nodes[0];
    match s.nodes[n as usize].local {
        Local::Trs(t) => t.translation,
        _ => panic!("an EspduTransform is a Trs node"),
    }
}

fn pass(from: &mut Scene, to: &mut Scene) -> usize {
    let out = from.dis_take_outgoing();
    for p in &out {
        to.dis_receive(&p.bytes, Some((&p.address, p.port)));
    }
    out.len()
}

const WRITER: &str = "
  <EspduTransform DEF='W' networkMode='networkWriter' siteID='1' applicationID='1' entityID='7'
      marking='KITE 01' entityKind='1' entityDomain='2' deadReckoning='2' writeInterval='1'
      address='239.1.2.3' port='3000'>
    <Shape><Box/></Shape>
  </EspduTransform>
  <TimeSensor DEF='T' cycleInterval='20' loop='true'/>
  <PositionInterpolator DEF='P' key='0 1' keyValue='0 50 0 400 50 0'/>
  <ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
  <ROUTE fromNode='P' fromField='value_changed' toNode='W' toField='set_translation'/>";

const READER: &str = "
  <EspduTransform DEF='R' networkMode='networkReader' siteID='1' applicationID='1' entityID='7'
      readInterval='0' address='239.1.2.3' port='3000'>
    <Shape><Box/></Shape>
  </EspduTransform>
  <Transform DEF='M'/>
  <ROUTE fromNode='R' fromField='translation_changed' toNode='M' toField='set_translation'/>";

#[test]
fn a_reader_follows_a_writer_through_pdus() {
    let mut w = scene(WRITER);
    let mut r = scene(READER);
    assert_eq!(w.dis_channels(), vec![("239.1.2.3".to_owned(), 3000)]);
    let mut sent = 0;
    let mut worst: f32 = 0.0;
    for k in 0..=600 {
        let t = f64::from(k) / 60.0;
        w.advance(t);
        sent += pass(&mut w, &mut r);
        r.advance(t);
        if t > 1.0 {
            worst = worst.max(shown(&r, 0).distance(shown(&w, 0)));
        }
    }
    // 20 m/s in a straight line: the first PDU, then heartbeats (the velocity estimate settles in a few).
    assert!((10..=40).contains(&sent), "{sent} PDUs");
    assert!(worst < 1.5, "reader strayed {worst} m from the writer");
    assert!(r.dis.espdus[0].net.active);
    assert_eq!(r.dis.espdus[0].pdu.marking, "KITE 01");
    // The routed copy follows too.
    let Some(AnimNode::Target(_)) = r.anim_node("M") else { panic!("M is routed") };
    let m = r.nodes.iter().rev().find_map(|n| match n.local {
        Local::Trs(t) if t.translation != Vec3::ZERO => Some(t.translation),
        _ => None,
    });
    assert!(m.is_some());
}

#[test]
fn a_reader_goes_quiet_after_the_heartbeat() {
    let mut w = scene(WRITER);
    let mut r = scene(READER);
    w.advance(0.0);
    pass(&mut w, &mut r);
    r.advance(0.0);
    assert!(r.dis.espdus[0].net.active);
    r.advance(11.0);
    assert!(r.dis.espdus[0].net.active);
    r.advance(12.5);
    assert!(!r.dis.espdus[0].net.active);
}

#[test]
fn a_turning_writer_speaks_more_often_than_a_straight_one() {
    let turning = WRITER.replace(
        "<ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>",
        "<ROUTE fromNode='T' fromField='fraction_changed' toNode='P' toField='set_fraction'/>
         <OrientationInterpolator DEF='O' key='0 0.5 1' keyValue='0 1 0 0 0 1 0 3.14 0 1 0 6.28'/>
         <ROUTE fromNode='T' fromField='fraction_changed' toNode='O' toField='set_fraction'/>
         <ROUTE fromNode='O' fromField='value_changed' toNode='W' toField='set_rotation'/>",
    );
    let count = |src: &str| {
        let mut w = scene(src);
        (0..=600)
            .map(|k| {
                w.advance(f64::from(k) / 60.0);
                w.dis_take_outgoing().len()
            })
            .sum::<usize>()
    };
    let (straight, turning) = (count(WRITER), count(&turning));
    // 0.31 rad/s against a 3° threshold: a PDU about every 0.17 s.
    assert!(turning > straight * 3, "turning {turning}, straight {straight}");
}

fn entity_state(entity: u16, location: glam::DVec3, t: f64) -> Vec<u8> {
    let mut es = EntityState {
        header: codec::Header::new(codec::pdu_type::ENTITY_STATE, 1, codec::seconds_to_timestamp(t, false)),
        id: EntityId { site: 1, application: 1, entity },
        location,
        marking: format!("E{entity}"),
        marking_charset: 1,
        ..Default::default()
    };
    es.entity_type.kind = 1;
    es.entity_type.domain = 3;
    es.dead_reckoning.algorithm = 1;
    codec::encode(&Pdu::EntityState(es)).unwrap()
}

#[test]
fn a_manager_makes_and_retires_entities() {
    let dir = std::env::temp_dir().join(format!("x3d-dis-manager-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("ship.x3d"),
        "<X3D><Scene><Shape><Box size='4 1 1'/></Shape><Shape><Sphere/></Shape></Scene></X3D>",
    )
    .unwrap();
    std::fs::write(dir.join("other.x3d"), "<X3D><Scene><Shape><Cone/></Shape></Scene></X3D>").unwrap();
    std::fs::write(
        dir.join("main.x3d"),
        format!(
            "<X3D><Scene>{ORIGIN}<DISEntityManager DEF='DEM'>
               <DISEntityTypeMapping kind='1' domain='3' url='\"ship.x3d\"'/>
               <DISEntityTypeMapping url='\"other.x3d\"'/>
             </DISEntityManager></Scene></X3D>"
        ),
    )
    .unwrap();
    let mut s = x3d_scene::load(dir.join("main.x3d")).unwrap();
    assert_eq!(s.draws.len(), 0);
    let frame = Frame::local(36.6, -122.5, 0.0);
    let at = frame.to_world(glam::DVec3::new(100.0, 0.0, -50.0));
    s.dis_receive(&entity_state(3, at, 0.0), None);
    s.dis_receive(&entity_state(4, at, 0.0), None);
    let c = s.advance(0.0);
    assert!(c.scene, "new draws to upload");
    // Ship: two shapes for entity 3 and 4 each.
    assert_eq!(s.draws.len(), 4);
    assert_eq!(s.dis.managers[0].entities.len(), 2);
    let p = shown(&s, 0);
    assert!((p - Vec3::new(100.0, 0.0, -50.0)).length() < 0.01, "{p}");
    // A ship drawn where its PDU says, nose east.
    let d = &s.draws[0];
    assert!((d.transform.w_axis.truncate() - p).length() < 0.01);
    // Remove Entity for 3; 4 times out.
    let rm = codec::RemoveEntity {
        header: codec::Header::new(codec::pdu_type::REMOVE_ENTITY, 1, 0),
        originating: EntityId { site: 9, application: 9, entity: 9 },
        receiving: EntityId { site: 1, application: 1, entity: 3 },
        request_id: 1,
    };
    s.dis_receive(&codec::encode(&Pdu::RemoveEntity(rm)).unwrap(), None);
    s.advance(1.0);
    assert_eq!(s.dis.managers[0].entities.len(), 1);
    s.advance(14.0);
    assert_eq!(s.dis.managers[0].entities.len(), 0);
    assert_eq!(s.dis.stats.removed, 2);
    // Back again: the same node, shown again, no new draws.
    s.dis_receive(&entity_state(3, at, 15.0), None);
    let c = s.advance(15.0);
    assert!(!c.scene);
    assert_eq!(s.draws.len(), 4);
    assert_eq!(s.dis.managers[0].entities.len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn readers_glide_to_a_correction() {
    let mut r = scene(READER);
    let frame = Frame::local(36.6, -122.5, 0.0);
    let p0 = frame.to_world(glam::DVec3::ZERO);
    let p1 = frame.to_world(glam::DVec3::new(5.0, 0.0, 0.0));
    r.dis_receive(&entity_state(7, p0, 0.0), None);
    r.advance(0.0);
    r.dis_receive(&entity_state(7, p1, 1.0), None);
    r.advance(1.0);
    let mid = shown(&r, 0).x;
    assert!(mid < 0.5, "starts from where it was shown: {mid}");
    r.advance(1.2);
    let half = shown(&r, 0).x;
    assert!(half > 1.0 && half < 4.0, "on its way: {half}");
    r.advance(1.5);
    assert!((shown(&r, 0).x - 5.0).abs() < 1e-3);
    // With smoothing off it jumps.
    let mut r = scene(READER);
    r.dis.smoothing = 0.0;
    r.dis_receive(&entity_state(7, p0, 0.0), None);
    r.advance(0.0);
    r.dis_receive(&entity_state(7, p1, 1.0), None);
    r.advance(1.0);
    assert!((shown(&r, 0).x - 5.0).abs() < 1e-3);
}

#[test]
fn fire_and_radio_writers() {
    let mut w = scene(
        "<EspduTransform DEF='W' networkMode='networkWriter' siteID='1' applicationID='1' entityID='9'
            munitionStartPoint='0 0 0' munitionEndPoint='100 0 0' munitionQuantity='2' warhead='1000'/>
         <TransmitterPdu DEF='TX' networkMode='networkWriter' siteID='1' applicationID='1' entityID='9' radioID='1'
            frequency='243000000' transmitState='1' writeInterval='5'/>
         <BooleanTrigger DEF='B'/>
         <TimeSensor DEF='T' cycleInterval='1' startTime='1000000000.5'/>
         <IntegerTrigger DEF='I' integerKey='2'/>
         <ROUTE fromNode='T' fromField='isActive' toNode='W' toField='set_fired1'/>
         <ROUTE fromNode='T' fromField='isActive' toNode='I' toField='set_boolean'/>
         <ROUTE fromNode='I' fromField='triggerValue' toNode='TX' toField='set_transmitState'/>",
    );
    let mut r = scene(
        "<EspduTransform DEF='R' networkMode='networkReader' siteID='1' applicationID='1' entityID='9'/>
         <TransmitterPdu DEF='RX' networkMode='networkReader' siteID='1' applicationID='1' entityID='9' radioID='1'
            readInterval='0'/>
         <TimeSensor DEF='F' cycleInterval='1'/>
         <ROUTE fromNode='R' fromField='firedTime' toNode='F' toField='set_startTime'/>",
    );
    w.advance(0.0);
    let types = |s: &mut Scene, r: &mut Scene| {
        let out = s.dis_take_outgoing();
        for p in &out {
            r.dis_receive(&p.bytes, None);
        }
        out.iter().map(|p| p.bytes[2]).collect::<Vec<_>>()
    };
    assert_eq!(types(&mut w, &mut r), vec![1, 25]);
    r.advance(0.0);
    // Start the clock: Fire PDU, and the radio keys up at once (not at its 5 s heartbeat).
    w.advance(0.5);
    w.advance(0.6);
    let sent = types(&mut w, &mut r);
    assert!(sent.contains(&2), "a Fire PDU: {sent:?}");
    assert!(sent.contains(&25), "the transmitter's new state: {sent:?}");
    r.advance(0.6);
    let rx = &r.dis.radios[0];
    let Pdu::Transmitter(p) = &rx.pdu else { panic!() };
    assert_eq!(p.frequency, 243_000_000);
    assert_eq!(p.transmit_state, 2);
    assert!(rx.net.active);
    // firedTime reached F's startTime through the ROUTE.
    let Some(AnimNode::Behaviour(Behaviour::TimeSensor { start, .. })) = r.anim_node("F") else { panic!() };
    assert!(*start > x3d_scene::runtime::LOAD_TIME, "{start}");
    assert_eq!(r.dis.espdus[0].munition.quantity, 2);
    let _ = Quat::IDENTITY;
}

#[test]
fn a_mode_change_sends_the_flags_that_change_in_its_own_timestamp() {
    use x3d_scene::runtime::Value;
    // A ROUTE gives N its event-graph node.
    let mut s = scene(
        "<EspduTransform DEF='N' networkMode='networkWriter' address='127.0.0.1'/><BooleanFilter DEF='F'/>
         <ROUTE fromNode='N' fromField='isNetworkReader' toNode='F' toField='set_boolean'/>",
    );
    // Before any event: only the initial mode's flag is up, and nothing is heard.
    for (field, want) in
        [("isNetworkWriter", true), ("isNetworkReader", false), ("isStandAlone", false), ("isActive", false)]
    {
        assert_eq!(s.initial_value("N", field), Some(Value::Bool(want)), "{field}");
    }
    let flags = |e: &[(String, String, Value)]| {
        let mut v: Vec<(String, Value)> =
            e.iter().filter(|x| x.0 == "N" && x.1.starts_with("is")).map(|x| (x.1.clone(), x.2)).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    // Loading sends nothing by itself (a host's first frame announces the mode).
    let first = s.inject("", "", Value::Bool(true), 0.5);
    assert!(flags(&first).is_empty(), "{first:?}");
    let reader = s.animation.pool.string("networkReader");
    let e = s.inject("N", "set_networkMode", reader, 1.0);
    // isStandAlone was false and stays false: not sent (28.2.3 publishes each flag that changes).
    assert_eq!(
        flags(&e),
        vec![("isNetworkReader".into(), Value::Bool(true)), ("isNetworkWriter".into(), Value::Bool(false))]
    );
    // The same mode again changes no flag.
    let reader = s.animation.pool.string("networkReader");
    assert!(flags(&s.inject("N", "set_networkMode", reader, 2.0)).is_empty());
}

#!/usr/bin/env python3
"""Writes scenes/27_dis_scope.x3d and its track glyphs in scenes/dis/.

A tactical scope drawn by the renderer itself: a top-down OrthoViewpoint over a 5 km box, a grid, range
rings, a rotating sweep, sonar pings, data lanes whose dashes flow outward, and a DISEntityManager that
draws every entity the network announces with a glyph for its domain (air, sea, land, other), each with a
glowing wake. Feed it with `x3d-view dis-send` and open it with `x3d-view view scenes/27_dis_scope.x3d
--bloom 0.35`. Run from the repository root: python3 tools/dis/make_scope.py
"""

import math
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
FLAT = "1 0 0 -1.5707963"  # the XY plane of 2D geometry and Text laid flat, facing up

GLYPHS = {
    # name: (colour, face points in (forward, right) metres, wake length)
    "air": ("0.41 1 0.69", [(70, 0), (-40, 38), (-16, 0), (-40, -38)], 420),
    "sea": ("0.36 0.9 0.86", [(60, 0), (30, 20), (-45, 20), (-45, -20), (30, -20)], 260),
    "land": ("1 0.75 0.35", [(30, 30), (-30, 30), (-30, -30), (30, -30)], 160),
    "other": ("1 0.42 0.55", [(45, 0), (0, 45), (-45, 0), (0, -45)], 200),
}


def glyph(name):
    colour, pts, wake = GLYPHS[name]
    # Model axes: +x forward, +y up, +z right.
    face = " ".join(f"{x} 0 {z}" for x, z in pts)
    idx = " ".join(str(i) for i in range(len(pts))) + " -1"
    outline = idx.replace(" -1", " 0 -1")
    w = 14 if name != "land" else 22
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">
<X3D profile="Immersive" version="4.0">
  <head><meta name="description" content="Scope glyph for {name} tracks (scenes/27_dis_scope.x3d)"/></head>
  <Scene>
    <!-- The track: a filled glyph and a brighter outline. -->
    <Shape>
      <Appearance><UnlitMaterial emissiveColor="{colour}" transparency="0.15"/></Appearance>
      <IndexedFaceSet solid="false" coordIndex="{idx}"><Coordinate point="{face}"/></IndexedFaceSet>
    </Shape>
    <Shape>
      <Appearance><UnlitMaterial emissiveColor="1 1 1"/><LineProperties linewidthScaleFactor="2"/></Appearance>
      <IndexedLineSet coordIndex="{outline}"><Coordinate point="{face}"/></IndexedLineSet>
    </Shape>
    <!-- Its wake: bright at the tail, gone {wake} m behind. -->
    <Shape>
      <Appearance><UnlitMaterial emissiveColor="1 1 1"/></Appearance>
      <IndexedFaceSet solid="false" colorPerVertex="true" coordIndex="0 1 2 -1">
        <Coordinate point="-20 -1 {w} -20 -1 {-w} {-wake} -1 0"/>
        <ColorRGBA color="{colour} 0.75 {colour} 0.75 {colour} 0"/>
      </IndexedFaceSet>
    </Shape>
    <!-- A heading vector and a halo. -->
    <Shape>
      <Appearance><UnlitMaterial emissiveColor="{colour}"/></Appearance>
      <IndexedLineSet coordIndex="0 1 -1"><Coordinate point="70 0 0 230 0 0"/></IndexedLineSet>
    </Shape>
    <Transform rotation="{FLAT}">
      <Shape>
        <Appearance><UnlitMaterial emissiveColor="{colour}" transparency="0.4"/></Appearance>
        <Circle2D radius="95"/>
      </Shape>
    </Transform>
  </Scene>
</X3D>
"""


def shape(colour, pts, faces=None, lines=None, fade=0.0, width=2):
    point = " ".join(f"{x:.0f} 0 {z:.0f}" for x, z in pts)
    out = ""
    if faces:
        out += f'''    <Shape>
      <Appearance><UnlitMaterial emissiveColor="{colour}" transparency="{fade:.2f}"/></Appearance>
      <IndexedFaceSet solid="false" coordIndex="{faces}"><Coordinate point="{point}"/></IndexedFaceSet>
    </Shape>
'''
    if lines:
        out += f'''    <Shape>
      <Appearance><UnlitMaterial emissiveColor="{colour}" transparency="{fade:.2f}"/><LineProperties linewidthScaleFactor="{width}"/></Appearance>
      <IndexedLineSet coordIndex="{lines}"><Coordinate point="{point}"/></IndexedLineSet>
    </Shape>
'''
    return out


def ring(radius, n=40):
    return [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n)) for k in range(n)]


def model(description, body):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">
<X3D profile="Immersive" version="4.0">
  <head><meta name="description" content="{description} (scenes/27_dis_scope.x3d)"/></head>
  <Scene>
{body}  </Scene>
</X3D>
'''


def raid_models():
    """The models of `x3d-view dis-send --raid`: a hostile, an interceptor and five explosion frames."""
    red, gold = "1 0.16 0.22", "1 0.95 0.6"
    hostile = shape(red, [(110, 0), (-70, 62), (-30, 0), (-70, -62)], faces="0 1 2 3 -1", lines="0 1 2 3 0 -1")
    hostile += shape(red, [(-30, 16), (-30, -16), (-560, 0)], faces="0 1 2 -1", fade=0.55)
    # A lock-on box round it.
    for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        hostile += shape(red, [(150 * sx, 90 * sz), (150 * sx, 150 * sz), (90 * sx, 150 * sz)], lines="0 1 2 -1")
    dart = shape("1 1 1", [(60, 0), (-30, 20), (-30, -20)], faces="0 1 2 -1")
    dart += shape(gold, [(-30, 14), (-30, -14), (-420, 0)], faces="0 1 2 -1", fade=0.25)
    models = {"raider": model("A hostile of the raid", hostile), "interceptor": model("An interceptor", dart)}
    frames = (("1 1 1", 70, 0.0), (gold, 150, 0.15), ("1 0.66 0.2", 230, 0.35), ("1 0.35 0.15", 300, 0.55), ("0.8 0.15 0.2", 350, 0.78))
    for k, (colour, radius, fade) in enumerate(frames):
        pts = ring(radius)
        closed = " ".join(str(i) for i in range(len(pts))) + " 0 -1"
        body = shape(colour, pts, lines=closed, fade=fade, width=4)
        if k < 3:
            core = ring(radius * (0.75 - 0.2 * k))
            body += shape(colour, core, faces=" ".join(str(i) for i in range(len(core))) + " -1", fade=fade + 0.2)
        # Sparks.
        spokes, index = [], []
        for s in range(10):
            a = 2 * math.pi * (s + 0.3 * k) / 10
            for r in (radius * 1.08, radius * (1.45 if s % 2 else 1.25)):
                spokes.append((r * math.cos(a), r * math.sin(a)))
            index.append(f"{2 * s} {2 * s + 1} -1")
        body += shape(colour, spokes, lines=" ".join(index), fade=fade)
        models[f"blast{k + 1}"] = model(f"Explosion frame {k + 1}", body)
    return models


def scene():
    out = []
    a = out.append
    a("""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE X3D PUBLIC "ISO//Web3D//DTD X3D 4.0//EN" "https://www.web3d.org/specifications/x3d-4.0.dtd">
<X3D profile="Full" version="4.0">
  <head>
    <component name="DIS" level="2"/>
    <component name="Geospatial" level="1"/>
    <meta name="title" content="27_dis_scope.x3d"/>
    <meta name="description" content="A tactical scope for live DIS traffic, drawn by the renderer: top-down over a 5 km box at 36.6 N 122.5 W, a grid, range rings every 500 m, a rotating sweep, sonar pings and data lanes whose dashes flow outward. A DISEntityManager on 239.1.2.3:3000 draws every entity that announces itself with a glyph for its domain and a glowing wake. Feed it with x3d-view dis-send; view with --bloom 0.35. Generated by tools/dis/make_scope.py."/>
  </head>
  <Scene>
    <GeoOrigin DEF="ORIGIN" geoSystem='"GD" "WE"' geoCoords="36.6 -122.5 0" rotateYUp="true"/>
    <NavigationInfo type='"EXAMINE"' headlight="false"/>
    <Background skyColor="0.004 0.02 0.018"/>
    <OrthoViewpoint description="Scope" position="0 6000 0" orientation="1 0 0 -1.5707963"
        fieldOfView="-2900 -1700 2900 1700"/>
""")
    # Grid: minor every 250 m, major every 1000 m.
    minor, major = [], []
    for m in range(-2500, 2501, 250):
        (major if m % 1000 == 0 else minor).append(m)
    def lines(vals):
        pts, idx = [], []
        for v in vals:
            n = len(pts)
            pts += [f"{v} -5 -2500", f"{v} -5 2500", f"-2500 -5 {v}", f"2500 -5 {v}"]
            idx.append(f"{n} {n+1} -1 {n+2} {n+3} -1")
        return " ".join(pts), " ".join(idx)
    for vals, colour in ((minor, "0.05 0.16 0.13"), (major, "0.12 0.38 0.3")):
        p, i = lines(vals)
        a(f"""    <Shape>
      <Appearance><UnlitMaterial emissiveColor="{colour}"/></Appearance>
      <IndexedLineSet coordIndex="{i}"><Coordinate point="{p}"/></IndexedLineSet>
    </Shape>
""")
    # Range rings and their labels.
    a(f'    <Transform rotation="{FLAT}" translation="0 -4 0">\n')
    for r in (500, 1000, 1500, 2000):
        colour = "0.25 0.85 0.65" if r == 1000 else "0.16 0.55 0.43"
        a(f'      <Shape><Appearance><UnlitMaterial emissiveColor="{colour}"/></Appearance><Circle2D radius="{r}"/></Shape>\n')
    a("    </Transform>\n")
    for r in (500, 1000, 1500, 2000):
        a(f"""    <Transform translation="{r * math.cos(math.radians(-60)) + 30:.1f} 0 {r * math.sin(math.radians(-60)):.1f}" rotation="{FLAT}">
      <Shape><Appearance><UnlitMaterial emissiveColor="0.35 0.75 0.62"/></Appearance>
        <Text string='"{r} m"'><FontStyle family='"TYPEWRITER"' size="70"/></Text></Shape>
    </Transform>
""")
    # Compass letters and the frame's corner marks.
    for letter, x, z in (("N", 0, -1560), ("E", 2600, 40), ("S", 0, 1590), ("W", -2700, 40)):
        a(f"""    <Transform translation="{x} 0 {z}" rotation="{FLAT}">
      <Shape><Appearance><UnlitMaterial emissiveColor="0.6 1 0.85"/></Appearance>
        <Text string='"{letter}"'><FontStyle family='"TYPEWRITER"' style="BOLD" size="150" justify='"MIDDLE" "MIDDLE"'/></Text></Shape>
    </Transform>
""")
    a(f"""    <Transform translation="-2850 0 -1500" rotation="{FLAT}">
      <Shape><Appearance><UnlitMaterial emissiveColor="0.45 0.95 0.75"/></Appearance>
        <Text string='"DIS 7  EXERCISE 1" "36.6N 122.5W  239.1.2.3:3000"'>
          <FontStyle family='"TYPEWRITER"' size="80" spacing="1.3"/></Text></Shape>
    </Transform>
""")
    # The crosshair at the origin.
    a("""    <Shape>
      <Appearance><UnlitMaterial emissiveColor="0.6 1 0.85"/></Appearance>
      <IndexedLineSet coordIndex="0 1 -1 2 3 -1"><Coordinate point="-90 0 0 90 0 0 0 0 -90 0 0 90"/></IndexedLineSet>
    </Shape>
""")
    # Data lanes: dashes flowing outward along four spokes.
    a("""    <TimeSensor DEF="FlowClock" cycleInterval="1.6" loop="true"/>
    <PositionInterpolator2D DEF="Flow" key="0 1" keyValue="0 0 -1 0"/>
    <ROUTE fromNode="FlowClock" fromField="fraction_changed" toNode="Flow" toField="set_fraction"/>
""")
    for k, ang in enumerate((45, 135, 225, 315)):
        rad = math.radians(ang)
        cx, cz = 1350 * math.cos(rad), 1350 * math.sin(rad)
        lane = f"""
          <Appearance>
            <UnlitMaterial emissiveColor="0.45 1 0.8"/>
            <PixelTexture image="8 1 2 0xFF00 0xFF00 0xFFC0 0xFFFF 0xFFC0 0xFF00 0xFF00 0xFF00"/>
            <TextureTransform{' DEF="Lane"' if k == 0 else ''} scale="14 1"/>
          </Appearance>"""
        if k > 0:
            lane = '\n          <Appearance USE="LaneLook"/>'
        else:
            lane = lane.replace("<Appearance>", '<Appearance DEF="LaneLook">', 1)
        a(f"""    <Transform translation="{cx:.1f} -2 {cz:.1f}" rotation="0 1 0 {-rad:.6f}">
      <Transform rotation="{FLAT}">
        <Shape>{lane}
          <Rectangle2D size="2300 16"/>
        </Shape>
      </Transform>
    </Transform>
""")
    a("""    <ROUTE fromNode="Flow" fromField="value_changed" toNode="Lane" toField="set_translation"/>
""")
    # The sweep: a wedge with a bright leading edge, once round every 6 s, clockwise seen from above.
    a(f"""    <TimeSensor DEF="SweepClock" cycleInterval="6" loop="true"/>
    <OrientationInterpolator DEF="SweepTurn" key="0 0.5 1" keyValue="0 1 0 0 0 1 0 -3.1415927 0 1 0 -6.2831853"/>
    <ROUTE fromNode="SweepClock" fromField="fraction_changed" toNode="SweepTurn" toField="set_fraction"/>
    <ROUTE fromNode="SweepTurn" fromField="value_changed" toNode="Sweep" toField="set_rotation"/>
    <Transform DEF="Sweep">
      <Transform rotation="{FLAT}" translation="0 -1 0">
        <Shape>
          <Appearance><UnlitMaterial emissiveColor="0.2 1 0.62" transparency="0.84"/></Appearance>
          <ArcClose2D closureType="PIE" radius="2450" startAngle="0" endAngle="0.42"/>
        </Shape>
        <Shape>
          <Appearance><UnlitMaterial emissiveColor="0.2 1 0.62" transparency="0.92"/></Appearance>
          <ArcClose2D closureType="PIE" radius="2450" startAngle="0" endAngle="1.1"/>
        </Shape>
      </Transform>
      <Shape>
        <Appearance><UnlitMaterial emissiveColor="0.75 1 0.9"/><LineProperties linewidthScaleFactor="2"/></Appearance>
        <IndexedLineSet coordIndex="0 1 -1"><Coordinate point="0 0 0 2450 0 0"/></IndexedLineSet>
      </Shape>
    </Transform>
""")
    # Sonar pings: two rings that grow and fade, half a cycle apart.
    for k, (keys, scales, fades) in enumerate((
        ("0 1", "0.02 1 0.02 1 1 1", "0 1"),
        ("0 0.5 0.5001 1", "0.51 1 0.51 1 1 1 0.02 1 0.02 0.51 1 0.51", "0.5 1 0 0.5"),
    )):
        a(f"""    <TimeSensor DEF="PingClock{k}" cycleInterval="5" loop="true"/>
    <PositionInterpolator DEF="PingGrow{k}" key="{keys}" keyValue="{scales}"/>
    <ScalarInterpolator DEF="PingFade{k}" key="{keys}" keyValue="{fades}"/>
    <ROUTE fromNode="PingClock{k}" fromField="fraction_changed" toNode="PingGrow{k}" toField="set_fraction"/>
    <ROUTE fromNode="PingClock{k}" fromField="fraction_changed" toNode="PingFade{k}" toField="set_fraction"/>
    <ROUTE fromNode="PingGrow{k}" fromField="value_changed" toNode="Ping{k}" toField="set_scale"/>
    <ROUTE fromNode="PingFade{k}" fromField="value_changed" toNode="PingLook{k}" toField="set_transparency"/>
    <Transform DEF="Ping{k}" translation="0 -3 0">
      <Transform rotation="{FLAT}">
        <Shape>
          <Appearance><UnlitMaterial DEF="PingLook{k}" emissiveColor="0.4 1 0.85"/><LineProperties linewidthScaleFactor="2"/></Appearance>
          <Circle2D radius="2450"/>
        </Shape>
      </Transform>
    </Transform>
""")
    # The entities, and one of our own: a buoy that writes its state.
    a("""    <DISEntityManager DEF="Tracks" address="239.1.2.3" port="3000">
      <DISEntityTypeMapping kind="1" domain="2" url='"dis/air.x3d"'/>
      <DISEntityTypeMapping kind="1" domain="3" url='"dis/sea.x3d"'/>
      <DISEntityTypeMapping kind="1" domain="1" url='"dis/land.x3d"'/>
      <DISEntityTypeMapping url='"dis/other.x3d"'/>
      <DISEntityTypeMapping kind="1" domain="2" category="99" url='"dis/raider.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="2" url='"dis/interceptor.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="9" category="1" url='"dis/blast1.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="9" category="2" url='"dis/blast2.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="9" category="3" url='"dis/blast3.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="9" category="4" url='"dis/blast4.x3d"'/>
      <DISEntityTypeMapping kind="2" domain="9" category="5" url='"dis/blast5.x3d"'/>
    </DISEntityManager>
    <EspduTransform DEF="Buoy" networkMode="networkWriter" address="239.1.2.3" port="3000"
        siteID="1" applicationID="1" entityID="9" marking="BUOY 09" entityKind="1" entityDomain="3"
        forceID="1" deadReckoning="1" writeInterval="5" translation="900 0 900">
      <Transform rotation="1 0 0 -1.5707963">
        <Shape><Appearance><UnlitMaterial DEF="BuoyLight" emissiveColor="1 0.85 0.3"/></Appearance><Disk2D outerRadius="40"/></Shape>
        <Shape><Appearance><UnlitMaterial emissiveColor="1 0.85 0.3" transparency="0.5"/></Appearance><Circle2D radius="110"/></Shape>
      </Transform>
    </EspduTransform>
    <TimeSensor DEF="Blink" cycleInterval="1.2" loop="true"/>
    <ScalarInterpolator DEF="BlinkFade" key="0 0.15 0.3 1" keyValue="0 0 0.85 0.85"/>
    <ROUTE fromNode="Blink" fromField="fraction_changed" toNode="BlinkFade" toField="set_fraction"/>
    <ROUTE fromNode="BlinkFade" fromField="value_changed" toNode="BuoyLight" toField="set_transparency"/>
  </Scene>
</X3D>
""")
    return "".join(out)


def main():
    os.makedirs(os.path.join(ROOT, "scenes", "dis"), exist_ok=True)
    for name in GLYPHS:
        with open(os.path.join(ROOT, "scenes", "dis", f"{name}.x3d"), "w") as f:
            f.write(glyph(name))
    for name, text in raid_models().items():
        with open(os.path.join(ROOT, "scenes", "dis", f"{name}.x3d"), "w") as f:
            f.write(text)
    with open(os.path.join(ROOT, "scenes", "27_dis_scope.x3d"), "w") as f:
        f.write(scene())


if __name__ == "__main__":
    main()

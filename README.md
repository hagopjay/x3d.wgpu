# x3d.wgpu

A small, readable **Rust + wgpu** renderer for X3D scenes. On Linux it runs on
**Vulkan**; the same code runs on Metal (macOS) and DX12/Vulkan (Windows).
It is built to be *tinkered with*: a learning project for low-level graphics
and idiomatic Rust that can grow with you. Start with [LEARNING.md](LEARNING.md).

![The eight sample scenes, rendered by x3d-view on Vulkan](docs/gallery.png)

```sh
cargo run --release --bin x3d-view -- view scenes/05_still_life.x3d     # interactive window
cargo run --release --bin x3d-view -- render scenes/06_terrain.x3d -o terrain.png
cargo run --release --bin x3d-view -- info scenes/08_what_gets_skipped.x3d
```

`x3d-view` is the viewer binary; the workspace also has `x3drc-serve`, so name the binary with `--bin x3d-view`. To put it on
your PATH: `cargo install --path crates/x3d-render`.

## What it draws

X3D in the XML encoding (`.x3d`, `.xml` and gzipped `.x3dz`), from four primitives up to
**Giza v2.1** from x3d.demo (233k triangles over 7 Inlined files, textured PBR;
see [below](#a-hard-one-giza-v21)) and the **animated, custom-shaded Gobbler 3**
(see [below](#animated-shader-art-gobbler-3)):

| Area | Nodes |
|---|---|
| Grouping | Transform, Group, StaticGroup, Switch, **LOD** (per frame, by camera distance), **Billboard** (turned to face the camera every frame, about `axisOfRotation` or fully with `0 0 0`), **Anchor** (click it in the viewer: a `#Viewpoint` binds that viewpoint, a `.x3d` file opens in place, an http(s) link opens in the browser; the window title shows the hovered `description`; the web build reports it from `anchor(x, y)`), **Collision** (its `proxy` is used and not drawn; `collideTime` and `isActive` when the viewer comes within NavigationInfo's avatar radius of its bounds), CAD*, X3D 4 `visible`, **ClipPlane** (cuts its siblings and what is below them, moving with its Transform; up to 8 in a scene; the cut part still casts shadows) |
| Layers & layout | **LayerSet** (`order` says which layers are drawn, back to front; layer 0 is the scene outside it), **Layer** (its own camera from its first Viewpoint or OrthoViewpoint, its own lights, drawn over the layers before it inside its **Viewport** `clipBoundary`), **LayoutLayer**, **LayoutGroup** and **Layout** (`align`, `offset`, `size` in world units, fractions or pixels, `scaleMode` NONE / FRACTION / STRETCH / PIXEL; placed again whenever the window changes size). A layer's own **Fog**, and its own **Background** (its first sky colour, drawn flat behind it). **ScreenGroup**: its children measured in pixels and facing the screen wherever it stands (see `scenes/52_fill_hatching_screen_group.x3d`). Not yet: pointing-device sensors in layers other than 0, `activeLayer` navigation. See `scenes/24_layers_layout.x3d` |
| Files | **Inline** (relative urls, nested, cached, cycle-safe; `load='false'` honoured unless `--load-all-inlines`), **LoadSensor** (`isLoaded`, `progress` and `loadTime` once its children have loaded, which is at load time here). **UNIT** statements in the head (`length`, `angle`): a millimetre file is scaled to metres at its root, so every length, NavigationInfo speed and avatar size and LOD range follows, and each Inline keeps its own file's units; degree angles are converted as they are read (SFRotation, MFRotation, `fieldOfView`, `creaseAngle`, light cones, `skyAngle` …). Not yet: `mass` and `force` units, and units in RigidBody physics and geospatial coordinates (reported). A field whose value does not parse (`size='1 NaN 1'`, a wrong count) keeps its default with a warning, as browsers do; `--strict` makes it an error. NaN and infinity are not numbers (19776-1 5.3.4); SFInt32 takes `0x` hex; MFString takes `\"` and `\\` escapes |
| glTF meshes | An Inline or InlineGeometry of a **.glb**, or of a **.gltf** that carries its buffers: every component type, interleaved and **sparse** accessors, strips and fans, **skins** and **morph targets** at rest, `EXT_mesh_gpu_instancing`, `KHR_node_visibility`, `KHR_mesh_quantization`, **`KHR_texture_transform`** and both sets of texture coordinates, wrap modes with a real MIRRORED_REPEAT, unlit and the PBR extensions above. Not read: animations, cameras and lamps of the file, Draco and meshopt. Tested with 131 laws of glTF (`x3dlaws`): a file and its rewrite must give the same picture. |
| Geometry | Box, Sphere, Cylinder, Cone, IndexedFaceSet (a concave polygon is ear-clipped, whatever `convex` says, so L shapes, letter outlines and star Extrusion caps fill inside their outline; convex ones fan as before), (Indexed)TriangleSet / FanSet / StripSet, (Indexed)QuadSet, ElevationGrid, IndexedLineSet, LineSet, PointSet, **Geometry2D** (Arc2D, ArcClose2D, Circle2D, Disk2D, Polyline2D, Polypoint2D, Rectangle2D, TriangleSet2D); **InlineGeometry** (X3D 4.1): a mesh file as geometry, STL (ASCII or binary), PLY (ASCII or binary, with vertex normals, colours and texture coordinates) Wavefront OBJ (`vt`, `vn`, polygons; materials ignored) or binary glTF `.glb` (triangle primitives of the default scene with node transforms, normals and TEXCOORD_0; materials, skins and compressed meshes not read; `gltfmesh.rs`, feature `gltf`, on by default), two-sided by default, `smooth='false'` faceted, `load='false'` empty; counts are checked against the file before reading (`meshfile.rs`, `scenes/50_inline_geometry_fonts.x3d`). **Tangent** (polygon geometry): per-vertex tangents, w the handedness, give normal maps their frame (without them it comes from screen derivatives) |
| Geospatial | **GeoOrigin** (`rotateYUp`), **GeoLocation**, **GeoTransform**, **GeoViewpoint** (looks from the local frame; the first one sets the navigation speed from its elevation / 10), **GeoCoordinate**, **GeoElevationGrid** (on the ellipsoid, `yScale`, curving with the Earth), **GeoMetadata** (read, not drawn), **GeoPositionInterpolator** (`geovalue_changed` in f64 SFVec3d, `value_changed` placed), **GeoProximitySensor** (`geoCoord_changed`), **GeoTouchSensor** (`hitGeoCoord_changed`); `geoSystem` GD, UTM (zones, `S`, `easting_first`) and GC with all 23 ellipsoids, converted in f64 (Krüger series for UTM) and drawn in f64-subtracted f32 around the GeoOrigin, or around the first geospatial coordinate with its up as +Y when there is none. **GeoLOD**: the root shows until the viewer is within `range` (or, without one, until the root tile's screen-space error passes 2 pixels: `Scene::geo_pixel_error`); then its child files load on a thread of their own and are spliced in, tile files holding GeoLODs of their own refine further, and stills wait for the tiles they need. Not yet: the `children` output, unloading, WGS84 geoid heights, Web Mercator. See `scenes/40_geospatial.x3d` |
| Picking | **LinePickSensor** (`pickedPoint`, `pickedNormal`, `pickedTextureCoordinate`), **PointPickSensor** (`pickedPoint`: the points inside a target) and **PrimitivePickSensor** (a Box, Sphere, Cylinder or Cone overlapping a target) and **VolumePickSensor** (any closed geometry overlapping a target: inside by ray parity, or a target edge crossing its surface; see `scenes/54_volume_pick.x3d`), `isActive`; their picking geometry in their own space, tested every cascade against their `pickTarget` nodes' shapes where they are now (`intersectionType` BOUNDS or GEOMETRY; `sortOrder` CLOSEST, ANY, ALL, ALL_SORTED). **PickableGroup**: `pickable='false'` hides its shapes from pick sensors, `objectType` is matched by the sensors' `matchCriterion`. Not yet: `pickedGeometry` (an MFNode). See `scenes/32_picking.x3d` |
| Humanoids (HAnim) | **HAnimHumanoid** (a Transform round its skeleton; the `joints`, `segments` and `sites` lists are read as lists, not drawn twice), **HAnimJoint** and **HAnimSite** (transform nodes, so interpolators, followers, Scripts and drags move them), **HAnimSegment**, and **skinning**: `skinCoord` (or `skinBindingCoords`) bound by each joint's `skinCoordIndex` / `skinCoordWeight` in the pose the file loads in, linear blend skinning re-posed on the CPU into the mesh's vertex buffer whenever a joint moves (so WebGL2 draws it too; compute skinning for crowds is next). **HAnimDisplacer** (`weight` events push the listed skin points, or a segment's `coord`). **HAnimMotion**: BVH-style channels (`Xposition` … `Zrotation`, radians) played onto the joints it names, one frame per `frameDuration`, with `loop`, `startFrame` / `endFrame`, `frameIncrement`, `frameIndex`, `next` / `previous` and `enabled`; the humanoid's `motionsEnabled`. **HAnimPose** (X3D 4.1): its joints, matched by name, give rotation, scale and translation; `set_fraction` blends from the loaded pose, `commencePose` / `set_startTime` blend from where the joints are over `transitionDuration` (with `isActive`), `resetAllJoints` returns to the I pose; see `scenes/51_hanim_pose.x3d`. Not yet: `skinNormal` (normals are recomputed), joint limits, `jointBinding*` fields. See `scenes/31_hanim.x3d` |
| NURBS | **NurbsCurve** (a line strip), **NurbsPatchSurface**, **NurbsTrimmedSurface** (Contour2D loops of ContourPolyline2D and NurbsCurve2D in (u, v): counter-clockwise keeps, clockwise cuts; grid cells inside are kept whole and the band along the contour is filled, so the cut edge follows the curve), **NurbsSweptSurface** and **NurbsSwungSurface**, **NurbsTextureCoordinate**; all tessellated once at load on the CPU (`nurbs.rs`, rational Cox–de Boor; `uTessellation` / `vTessellation` / `tessellation` as 19775-1 27.2.3 says, 0 giving at least 16 segments), normals from the surface's own tangents, bad knot vectors replaced by clamped uniform ones. **NurbsPositionInterpolator**, **NurbsOrientationInterpolator** (the tangent as a turn of +Z) and **NurbsSurfaceInterpolator** (`position_changed`, `normal_changed`). NurbsSet is read and its `tessellationScale` not applied. See `scenes/30_nurbs.x3d` |
| Text | **Text** and **FontStyle**: glyph outlines from bundled DejaVu subsets (SERIF, SANS, TYPEWRITER, plain and bold; ITALIC by slant; [`fonts/LICENSE`](crates/x3d-scene/fonts/LICENSE)) filled into two-sided triangles with holes; `size`, `spacing`, `justify` (major and minor: FIRST / BEGIN / MIDDLE / END), `horizontal`, `leftToRight`, `topToBottom`, `length`, `maxExtent`; **`string` events** (from a StringSensor or a Script) rewrite the text in place. **ScreenFontStyle**: `pointSize` points tall on the screen (96 pixels per inch) wherever the text stands, facing the screen. Pairs are **kerned** (the fonts keep DejaVu's `kern` table); `textBounds` and `lineBounds` are readable from Scripts. **FontLibrary** (X3D 4.1): a TrueType or OpenType file (a file next to the scene or a `data:` url) that FontStyle names by the library's `family`, or by the font's own family name; the first family FontStyle lists that anyone has wins, so `"Mine" "SERIF"` falls back to SERIF (see `scenes/50_inline_geometry_fonts.x3d`). Not yet: right-to-left shaping, WOFF. See `scenes/20_text.x3d` |
| Appearance | Material (Blinn-Phong), **PhysicalMaterial (GGX metallic-roughness, plus the glTF extensions `KHR_materials_ior`, `_specular`, `_clearcoat`, `_sheen` and `_emissive_strength` carried as MetadataSets, see `scenes/15_khr_materials.x3d`)**, UnlitMaterial, **TwoSidedMaterial**: faces seen from behind are lit with the `back*` fields when `separateBackColor` is set (all routable). **FillProperties**: the six X3D hatch styles (horizontal, vertical, the two diagonals, square and diagonal crosshatch) drawn as 1.5-pixel screen-space lines in `hatchColor`, over the fill or, with `filled='false'`, alone; polygons only. See `scenes/52_fill_hatching_screen_group.x3d` |
| Textures | **ImageTexture** (PNG/JPEG, mipmapped, 16× anisotropic), **PixelTexture** (grey, grey+alpha, RGB, RGBA; sharp blocks when magnified, as X_ITE draws it), Box faces map the picture upright in the X3D 4 slots: base/diffuse (multiplied by the material's colour, 19775-1 17.2.2.3), normal (no tangents needed), metallicRoughness, occlusion, emissive; Appearance.texture; **MultiTexture** (up to 8 stages combined per pixel in the shader by `mode`, with separate colour / alpha modes, `source` DIFFUSE / SPECULAR / FACTOR, `function` COMPLEMENT / ALPHAREPLICATE; stage *i* reads MultiTextureCoordinate set *i* and MultiTextureTransform transform *i*, the last one past the end, each with its own repeat and sharp texels; in a material's texture field, where one picture is needed, the stages are baked into one); **cube map reflections**: ComposedCubeMapTexture, ImageCubeMapTexture (a horizontal or vertical cross, a strip, or a 2:1 panorama, cut apart at load; not DDS / KTX) and **GeneratedCubeMapTexture drawn live** (six 90° passes from the centre of the shapes that use it, those shapes left out, the Background first; `update` ALWAYS every frame, NEXT_FRAME_ONLY and NONE once; `size` up to 1024; layer 0, built-in shading; `reflect.rs`) on a surface show along the reflected view ray, multiplied into its colour (added from an ADD MultiTexture stage); see `scenes/22_reflections_clipping.x3d` and `scenes/25_reflect_project_oit.x3d`. **RenderedTexture** (X3D 4.1): the scene drawn live from its `viewpoint` (a Viewpoint, wherever it stands in the scene, or an OrthoViewpoint's box) into a `dimensions` picture (up to 2048²) that any surface shows as its texture; the shapes that show it and its `excludeNodes` are left out, the Background goes in first, and `update` works as a GeneratedCubeMapTexture's; pictures that show each other are drawn twice on the first frame so each holds the other's. Layer 0, built-in shading; `depthMap`, `scene`, `background`, `fogs`, `foreground` and `navigationInfo` fall back to the colour picture of the main scene, reported as approximated (`rendered.rs`, `scenes/46_rendered_texture.x3d`). **TextureProjector** and **TextureProjectorParallel** (X3D 4): the picture multiplies what a surface inside the projector's volume and facing it shows (× `color` × `intensity`, X_ITE's reading), `global` / scoped like lights, up to 4; with `shadows='true'` and `--shadows`, the projector takes a spot-light shadow-map layer and stops at the first surface it meets (`projectors.rs`). `upVector` defaults to 0 1 0, as X_ITE reads the erratum |
| Texture coordinates | TextureCoordinate (+ `texCoordIndex`), TextureCoordinate3D and 4D, **TextureCoordinateGenerator** in every mode (SPHERE, SPHERE-LOCAL, SPHERE-REFLECT, SPHERE-REFLECT-LOCAL, CAMERASPACENORMAL, CAMERASPACEPOSITION, CAMERASPACEREFLECTIONVECTOR, COORD, COORD-EYE, NOISE, NOISE-EYE; made per vertex on the GPU with its `parameter`s), **MultiTextureCoordinate** (up to four sets, each a coordinate list or a generator, one per MultiTexture stage), X3D's default bounding-box mapping; TextureTransform, TextureTransform3D, TextureTransformMatrix3D, MultiTextureTransform (one transform per stage). `repeatS` / `repeatT` and **TextureProperties** (`boundaryModeS/T`: REPEAT, CLAMP, CLAMP_TO_EDGE; CLAMP_TO_BOUNDARY and MIRRORED_REPEAT approximated; `magnificationFilter` NEAREST_PIXEL / AVG_PIXEL) pick the sampler; textures are always mipmapped with 16× anisotropy |
| Per-vertex | Coordinate, Color, ColorRGBA, Normal, `creaseAngle`, `ccw`, `solid`, `colorPerVertex`, `normalPerVertex`, index fields |
| Lights | DirectionalLight, PointLight, SpotLight: X3D attenuation, radius, beam, and **scoping** (`global='false'` lights only light their own group). 16 in the frame uniform (with shadows and scoping); with compute, any further global point and spot lights (up to 4096) go through **clustered lighting**: a 16 × 9 × 24 log-depth froxel grid built by a compute pass (`cluster.rs`, `scenes/12_many_lights.x3d` has 240). WebGL2 keeps the 16 |
| Lines & points | IndexedLineSet, LineSet, PointSet drawn as screen-space quads, so **LineProperties `linewidthScaleFactor`** and **PointProperties** sizes work (and lines behind the camera clip cleanly). **GPU point clouds** (`points.rs`): a PointSet of 16 384 points or more, on a GPU with compute, is culled to the view by a compute pass, which also keeps a stable random share of the points where they crowd under a pixel (`--no-point-lod` keeps them all), then drawn as round sprites by one indirect draw, sized by PointProperties in full (`pointSizeScaleFactor / (a0 + a1·d + a2·d²)`, clamped to min and max). `bench FILE --points 4000000` refills a scene's PointSets with that many points. See `scenes/36_point_cloud.x3d` |
| Volumes | **VolumeData**, **SegmentedVolumeData** (`segmentIdentifiers`, `segmentEnabled`, a style per segment) and **IsoSurfaceVolumeData** (`surfaceValues`, `contourStepSize`, `surfaceTolerance`, a style per surface), ray-marched on the GPU in the box's own space (`volume.rs`; no compute needed, so WebGL2 too). Styles: **OpacityMap** (a 2D transfer function: intensity by gradient magnitude), **BoundaryEnhancement**, **EdgeEnhancement**, **SilhouetteEnhancement**, **ToneMapped**, **Cartoon**, **Shaded** (Phong from the headlight or the first DirectionalLight), **Projection** (MAX, MIN, AVERAGE), **Composed** and **Blended**. Normals come from the voxels (`surfaceNormals` and `gradients` are not read). The box is depth-tested against the scene, but a shape inside it does not stop its rays. **3D textures**: PixelTexture3D, ComposedTexture3D and ImageTexture3D (NRRD: raw, ascii or gzip, any sample type, values wider than 8 bits scaled to 0..255; and uncompressed **DDS** volumes: masked 8 to 32-bit pixels, or the DX10 header's R8, R8G8, R8G8B8A8 and B8G8R8A8; block-compressed DDS and DICOM are not read). See `scenes/34_volume_styles.x3d` and `scenes/35_volume_segments_iso.x3d` |
| 3D textures on shapes | A PixelTexture3D, ComposedTexture3D or ImageTexture3D in **Appearance.texture** colours any shape (group 2 binding 7, sampled at (s, t, r) after the texture matrix, with its own `repeatS/T/R` and NEAREST filter; DEF/USE share one upload). Without texture coordinates of its own a geometry's **bounding box** spans the texture (s along x, t along y, r along z); **TextureCoordinate3D** and **TextureCoordinate4D** (divided by q) give them explicitly. **TextureTransform3D** takes ROUTEs (`translation`, `rotation`, `scale`, `center`), and **TextureTransformMatrix3D** applies. Not yet: 3D textures inside MultiTexture, and 3D mipmaps. See `scenes/43_texture3d_shapes.x3d` and `scenes/44_texture3d_dds_coords.x3d` |
| Animation | **TimeSensor**, Scalar / Position / Position2D / Color (HSV) / Orientation (slerp) / Coordinate / CoordinateInterpolator2D / Normal (great circle) interpolators, Integer & Boolean sequencers, **Followers** (Scalar / Position / Position2D / Color / Orientation / Coordinate / TexCoord2D chasers and dampers: `duration`, `tau`, `order`, `tolerance`; the array ones follow every point), **MF events** (whole arrays travel along ROUTEs: an MFVec3f into a Coordinate's `point`, an MFString into a Text), BooleanFilter, BooleanToggle, Time / Boolean / Integer triggers, **pointing-device sensors**: TouchSensor (isOver, isActive, touchTime, hitPoint / hitNormal / hitTexCoord), PlaneSensor (min/maxPosition, autoOffset), CylinderSensor (disk and cylinder modes, min/maxAngle) and SphereSensor, picked by CPU ray casting in the viewer, the web page and `Scene::pointer`, **environmental sensors**: ProximitySensor (isActive, enter/exitTime, position and orientation in its own space), VisibilitySensor (its box against the view frustum) and TransformSensor (a `targetObject` Transform moving through its box), run from `Scene::set_viewer` every frame (see `scenes/18_sensors.x3d`), **keyboard sensors**: KeySensor (keyPress / keyRelease, action keys, shift / control / alt) and StringSensor (enteredText, finalText, deletionAllowed) from `Scene::key`, with SFString events, **ROUTEs** into Transforms, Materials, Lights, Switches, TextureTransforms, shader fields and X3D 4 `visible`; an inputOutput field that takes an event sends it on as `_changed` (so ROUTEs chain through a Transform); TimeSensor `cycleTime`, `pauseTime` / `resumeTime` / `isPaused`; interpolator `set_key` / `set_keyValue`; BooleanToggle `set_toggle`; the **Viewpoint binding stack** (`set_bind`, `isBound` TRUE and FALSE, `bindTime`; the viewer moves to what events bind). A ROUTE into a field that is not animated here (a Viewpoint's `position`, a SpotLight's `cutOffAngle`…) is reported, not dropped silently. Not yet: a Viewpoint follows neither its parent Transform's animation nor events to its own fields; NavigationInfo, Background and Fog have no binding stacks |
| Smooth interpolation | **SplinePositionInterpolator**, **SplinePositionInterpolator2D**, **SplineScalarInterpolator** (Hermite: `keyVelocity`, `closed`, `normalizeVelocity`), **SquadOrientationInterpolator**, **EaseInEaseOut** |
| Scripting | **ECMAScript Script** (feature `ecmascript`, on by default; [Boa](https://boajs.dev), a JavaScript engine in pure Rust, so the browser build runs scripts too): code in CDATA, an `ecmascript:` url or a `.js` file next to the scene; `<field>`s as globals with their initial values; `initialize()`, an event function per input field (`set_x` for an inputOutput field) with its timestamp, `eventsProcessed()` once per timestamp, after all of it; assigning an output field (or changing it in place, `pos.x += 1`) sends it. The X3D field types with their methods (SFVec2f/3f/4f, SFColor with `getHSV` / `setHSV`, SFColorRGBA, SFRotation with `multiply`, `multVec`, `slerp`, `inverse`, from-to and axis-angle constructors), MF arrays, SFString events, `Browser.print`. Each Script has its own context; errors and runaway loops are logged and the scene goes on. Run by the desktop viewer, the web page and `x3d-view render` (see `scenes/19_ecmascript.x3d`). **SFNode / MFNode fields** hold the nodes in them as objects, down through their children (`shape.appearance.material`): reading a field gives its value now, assigning it (or changing it in place) sends the event straight there in the same cascade, as `directOutput` does; readable on Transform, Material, lights, Switch, TextureTransform, Coordinate, Text and TimeSensor (see `scenes/21_script_scene.x3d`). MF fields go out and come in as events. **Browser services**: `Browser.createX3DFromString` (parsed into a scene of its own, with its ROUTEs), `addChildren` / `removeChildren` / `children` on a Transform a Script holds and `Browser.currentScene.addRootNode` / `removeRootNode` (added nodes are spliced in like an Inline and the renderer uploads the scene again; removing hides them), `Browser.currentTime` (see `scenes/33_script_browser.x3d`). Not yet: removing children the file loaded, `createX3DFromURL`, `createNode`, running the Scripts of a created scene. Wasm Scripts (project extension) still run through `script::ScriptRunner`, and win when a Script has both |
| Shaders | **ComposedShader** with GLSL ShaderParts (X_ITE's GLSL ES 300 dialect, inline CDATA, `data:` or files), translated to Vulkan GLSL and validated by **naga**; `field`s become a uniform block, plus X_ITE's built-ins (`x3d_ModelViewMatrix`, `x3d_Viewport`, …) and point sprites; **WGSL** ShaderParts (`language='WGSL'`, one entry point per stage, the uniform block at group 0 binding 0 filled by member name, vertex attributes 0 position, 1 normal, 2 colour, 3 texcoord); **ProgramShader** with ShaderPrograms (GLSL or WGSL; each program's fields join the uniform block and take ROUTEs); **PackagedShader** when its `language` is WGSL (one module with both stages). **FloatVertexAttribute**, **Matrix3VertexAttribute** and **Matrix4VertexAttribute** feed a shader's own vertex inputs by name (indexed like the coordinates; the mesh keeps one vertex per corner): GLSL `in float`/`vecN`/`mat3`/`mat4` take locations 4 and up, and a WGSL shader reads them at `@location(4)` and up, a matrix as columns named `name_0`, `name_1`, … (see `scenes/53_vertex_attributes.x3d`). An Appearance runs the first of its shaders that compiles; Cg / HLSL ones are skipped. See `scenes/41_shader_nodes.x3d` |
| MovieTexture | Animated **GIF** and **APNG** (no video codec: an MPEG or WebM is reported approximated and drawn untextured): frames are decoded at load into one atlas (at most 8192² px, 4096 frames, 256 MiB decoded) and played through the texture matrix, so a TextureTransform still applies; `loop`, `speed` (negative plays backwards), `startTime`, `stopTime`, `pauseTime`, `resumeTime`, `isActive`, `elapsedTime`, `duration_changed`; 0 to 10 ms GIF delays play as 100 ms, as browsers do. Not yet: sound (`MovieTexture` as an AudioClip source). See `scenes/42_movie_texture.x3d` |
| Environment | Viewpoint, **OrthoViewpoint** (parallel projection; its `fieldOfView` box widened to the window, zoom scales it), **NavigationInfo WALK / FLY** (`N` in the viewer: `speed`, eye height `avatarSize[1]` above the ground, steps up to `avatarSize[2]` climbed, gravity, walls stop you `avatarSize[0]` short and you slide along them; `type` picks the start mode), **ViewpointGroup** (its viewpoints go in Tab's order with the group's description in front; `displayed='false'` hides them; `size` / `center` approximated), NavigationInfo `headlight`, **Background and TextureBackground** (sky and ground colour gradients by `skyAngle` / `groundAngle`, and the six panorama images or textures over them, in a sky pass drawn first; see `scenes/17_sky.x3d`), **Fog** (LINEAR and EXPONENTIAL from the eye, 19775-1 24.2.1; found missing by the cross-engine render oracle), **LocalFog** (X3D 4.1: fogs its siblings and what is below them in place of the Fog, the innermost winning; `enabled`, LINEAR / EXPONENTIAL; up to 4 drawn, and a LocalFog outside an Inline does not reach into it), **FogCoordinate** (a depth per point, 0 clear to 1 all fog, in place of the distance; carried in texture coordinate r, so beside 3D texture coordinates it is approximated by distance fog; `scenes/47_local_fog_fog_coordinate.x3d`), **EnvironmentLight** (X3D 4.1 image-based lighting from a `ComposedCubeMapTexture`: SH9 irradiance + GGX-prefiltered mips + multiple-scattering compensation; matches X_ITE's white-furnace measurements to the byte with `--encode gamma22`, see [RESEARCH-ibl.md](RESEARCH-ibl.md)) |
| Sound | **X3D 4 Sound**: all 21 nodes are read into audio graphs (`x3d_scene::sound`) that follow their Transforms; the browser build plays them on Web Audio (`web/sound.mjs`: SpatialSound with HRTF, Sound, oscillators and PeriodicWave, AudioClip, filters, delay, compressor, convolver…; try `scenes/10_sound.x3d`). The desktop viewer reads but does not play them. **AcousticProperties**: every source's first reflections are traced off the surfaces that carry it (image sources: an echo from the source's mirror image in a surface, delayed by the longer path, `specular` of the energy, heard through a panner at the image), the direct sound passes through surfaces by their `refraction` and `absorption` takes the rest; the late reverb is a convolver over the room they make (Sabine's RT60 over the box they span, and a level from the energy they reflect: `(1 − absorption − refraction) × (specular + diffuse)`). `Viewer.sound_paths()` gives the browser host the echoes each frame. `x3d-view info` prints the room; see `scenes/49_acoustic_room.x3d` |
| Physics | **X3D 4 Rigid Body Physics** with [Rapier](https://rapier.rs) (`crates/x3d-physics`): RigidBodyCollection, RigidBody (mass, `inertia`, `massDensityModel`, `centerOfMass`, pose, velocities, `forces`, `torques`, damping, `autoDisable`, `fixed`; with or without collidables), CollidableShape / CollidableOffset (Box, Sphere, Cylinder, Cone; other geometry as its bounding box), BallJoint, SingleAxisHingeJoint, SliderJoint, UniversalJoint and DoubleAxisHingeJoint with their limits, bouncing stops, `sliderForce` and motors (a DoubleAxisHingeJoint's suspension is rigid). Joints send the outputs `forceOutput` selects. A collection's `collider` **CollisionCollection** (with **CollisionSpace**s inside) picks which collidables touch, with its `bounce` and user friction (without one, all touch); a **CollisionSensor** watching it gets each step's **Contact**s (position, normal, depth, bodies, geometries, bounce, friction; `Physics::contacts`) and sends `isActive` along ROUTEs (the MFNode `contacts` / `intersections` outputs are not routed). **MotorJoint**: each axis turns body2 against body1 with its torque; loaded with angles and no torque, and without `autoCalc`, it turns the bodies to `axisNAngle`. Fixed 1/60 s steps, so `render --time` is reproducible; bodies send their pose and velocities along ROUTEs, and bodies, joints and collections take events (`set_forces`, `set_maxAngle`, `set_gravity`, …) while they run. `x3d_physics::mjcf` writes a collection as a MuJoCo model, and `tools/mujoco_check.py` runs it in MuJoCo beside Rapier and reports how far they part. Try `scenes/11_physics.x3d` and `scenes/48_collision_motor.x3d` (`render --time 3`) |
| Images | files, and `data:…;base64` urls (no folder needed) |
| Extras (off by default) | **HDR** with ACES or AgX tone mapping, **bloom**, **sun shadows** from the first DirectionalLight, **TAA** (`--taa`: Halton-jittered frames, depth reprojection, variance-clipped history; closer to 16× supersampling than 4× MSAA in `tests/temporal.rs`), **GTAO** ground-truth ambient occlusion (`--ao 0.8`, `--ao-radius`) ; **truth mode** (`render --truth 256`, `--denoise`, `--bounces`; live in the window with `view --truth` or `X`): a progressive GPU path tracer over a BVH of the whole scene, the reference the rasterizer's approximations are judged against. It traces what the rasterizer draws: PhysicalMaterial with the KHR ior, specular, sheen and clearcoat lobes; classic Material by X3D's own equation; base, normal, metallic-roughness and emissive textures; MultiTexture; cube-map reflections (a GeneratedCubeMapTexture becomes a real mirror); transparency and texture alpha; TwoSidedMaterial; X3D light scoping; a light grid so 4,096 point lights stay cheap; the Background's gradients and panorama; EnvironmentLight; Fog and LocalFog; ClipPlanes; Switch and LOD; OrthoViewpoint; the tone maps. An à-trous denoiser steered by albedo, normal, depth and variance cleans up previews (`tests/pathtrace.rs`: 13 witnesses against the rasterizer) |
| Reuse | `DEF`/`USE` anywhere, across Inlines too. Shared geometry is tessellated and uploaded **once**. A name DEFed twice: each USE takes the nearest DEF before it (19775-1 4.4.3), with a warning. A USE with no DEF, a USE inside its own DEF (a cycle) and nesting deeper than 256 levels each lose only that node, with a warning (errors with `--strict`). ROUTEs are type-checked where both ends' types are known (Script fields, the common sensors and interpolators, every animated target): a pair the far end cannot use is refused and named, a near pair (SFString into MFString, SFVec3f into SFColor) followed with a warning |

The workspace also includes [`x3d-robotics`](crates/x3d-robotics/README.md): URDF ⇄ X3D, bit-exact both ways, with live joint handles and standard-node actuators; a UsdPhysics exporter for Omniverse / Isaac Sim; FK, dynamics and IK; and an optional ROS 2 `JointState` adapter (`ros2-r2r` feature). [`web/robotics`](web/robotics/README.md) is its two-engine demo with the Franka Panda.

Everything else is **counted, never silently dropped**. `x3d-view info` prints the
loss report (the same idea as x3d.lab's `EXPECTED_LOSS`):

```text
shapes 3  meshes 3  triangles 2376  line segments 0  points 0  lights 0  viewpoints 1  routes 2
warnings:
  - ImageTexture (line 20): no texture file among ["brick.png"]
  - Inline (line 34): no file among ["other_scene.x3d"]
```

## Commands

| Command | Does |
|---|---|
| `view FILE [--shader scene.wgsl] [--truth] [--screenshot out.png --exit-after N]` | Window. Edits to the `.x3d` **and** the shader hot-reload on save; a broken shader is rejected (with naga's line-numbered error) and the last good one keeps running. Drop another `.x3d` on the window to open it. `--truth` starts in the live path tracer (X toggles it; it says why when this GPU or scene can't). `--screenshot` saves a PNG after `--exit-after` frames and quits, for scripts. |
| `render FILE -o out.png [--sheet] [--time 8] [--viewpoint 2] [--exercise] [--truth SPP [--denoise] [--bounces 8]]` | Headless PNG. `--time` runs the animation to that second first. `--sheet` renders the debug views in a grid. `--exercise` feeds the scripted DIS exercise into the scene's DIS nodes up to `--time` on a virtual clock (a reproducible still without a network). `--truth 256` path traces 256 samples per pixel instead of rasterizing (needs compute; refuses, naming the buffer, a scene too big for one storage binding), `--denoise` runs the à-trous denoiser over it, `--bounces` caps the path length. A `--viewpoint` the scene doesn't have is an error that lists the ones it has. |
| `dis-send [--address 239.1.2.3] [--port 3000] [--seconds S] [--rate HZ] [--tracks 31] [--raid]` | Sends the scripted DIS exercise over UDP: 31 invented air, sea and land tracks over all nine dead-reckoning algorithms, each speaking by the IEEE 1278.1 thresholds (1 m, 3°) with a 5 s heartbeat, or at `--rate`. Pair it with `view scenes/27_dis_scope.x3d --bloom 0.35`, a tactical scope (sweep, sonar pings, flowing data lanes, glowing wakes) whose DISEntityManager spawns a glyph per entity and retires it when it goes quiet. `--raid` adds a show on top: every 28 s seven hostiles come in, interceptors go out (Fire and Detonation PDUs), hits bloom, and every third raid one gets through. If the scope stays empty (multicast blocked, as macOS can do to some processes), send with `--address 127.0.0.1`. `--raid --volley` holds fire and launches at every hostile at once. The same show runs in a browser with live track, wire and engagement feeds and a doctrine switch: `web/dis/build.sh`, then `python3 -m http.server -d web/dis/dist`. |
| `perceive FILE [--viewpoint N \| --eye x,y,z --target x,y,z] [--json]` | What is visible from a viewpoint, by name (nearest DEF, PROTO instance, traits), with pixel counts, share of the view and bounding box. `--json` is the x3d_mcp `perceive` format. |
| `aov FILE --out DIR [--viewpoint N] [--time T] [--size WxH]` | Vision passes for one view: `rgb.png`, `instance.png` (one id per drawn Shape, mapped to DEF, node type and PROTO in `labels.json`), `depth.pfm` (planar metres), `normal.pfm` (world space), `camera.json` (pinhole K, OpenCV and OpenGL extrinsics, the side `fieldOfView` spans) and a `manifest.json` of sha256s. `tests/aov.rs` unprojects every sample with rays built from `camera.json` alone. Orthographic viewpoints are refused. |
| `coverage NODES.json [--scenes DIR] [--png-dir DIR] [--json F]` | Per-node coverage for the multi-renderer audit: what the loader says about each node, and with `--scenes` what loading and rendering `<DIR>/<Node>.x3d` really did, with the Vulkan validation result. |
| `info FILE [--shapes]` | Loss report, bounds, viewpoints, routes, per-shape triangle counts. |
| `shaders FILE [--show]` | Lists each ComposedShader and whether it compiles; `--show` prints the translated GLSL. |
| `adapters [--backend vulkan] [--budget] [--profile weak]` | Lists the GPUs wgpu can see; `--budget` prints every setting this GPU gets and the limit or feature it came from. |
| `bench FILE [--frames 60] [--cull cpu\|gpu\|occlusion\|off] [--points N]` | N frames off-screen: GPU ms per pass (shadow, cull, scene, bloom, tone map) from timestamp queries (`null` where unsupported, never a CPU stand-in), CPU ms, wall-clock frame ms, culling counts, pipeline-cache effect. `--points N` refills every PointSet with N points of a made-up scan. |
| `abtest FILES… [--feature shadows,oit,…] [--a SPEC --b SPEC] [--frames 120] [--rounds 4] [--report abtest.html] [--json F] [--trace F]` | A/B test renderer features: the same orbit with each feature off (A) and on (B), in alternating rounds with a fresh renderer each, then one still per side, diffed. Writes a self-contained HTML report (verdicts with 95 % bootstrap intervals, pictures and their difference, frame-time chart, per-pass GPU table), optional JSON samples and a Chrome trace for Perfetto. `--list` names the features (cull, gpu-cull, shadows, msaa, hdr, bloom, taa, ao, oit); `--a "cull=off,msaa=1" --b "cull=gpu"` compares your own pair. `scenes/26_abtest_city.x3d` gives every feature something to do. |
| `behaviour FILE --targets A,B [--ptr spec.json] [--dur-ms 5000] [--dt-ms 16.667] [--click DEF@MS]` | Runs the animation on a **virtual clock** (sample k at exactly k·dt, each click at its exact time) and prints every Transform / material / visibility sample as JSON, in the rows of x3d.loom's behaviour judge. No GPU. See [below](#behaviour-a-third-runtime-under-the-judge). |
| `conform [conformance] [--receipt r.json]` | Renders scenes whose expected pixels were measured in X_ITE (Loom record) and validated by x3d_mcp; writes a receipt where every number names its source. |

Shared options: `--backend auto|vulkan|metal|dx12|gl`, `--size 1920x1080`, `--msaa 1|4`,
`--view lit|normals|depth|base-color|lighting-only|facing|uv`, `--color-mode display|linear`,
`--exposure 1.0`, `--wireframe`, `--headlight true|false`, `--no-cull`, `--segments 48`, `--strict`,
`--load-all-inlines`, `--line-scale 1.0`, `--hide-lines`, `--hide-points`,
`--tone-map off|aces|agx`, `--bloom 0.15`, `--bloom-threshold 0.8`, `--shadows`, `--oit` (weighted-blended order-independent transparency instead of sorting transparent shapes, `oit.rs`), `--cull off|cpu|gpu|occlusion` (`occlusion`: GPU frustum culling plus two-phase Hi-Z occlusion culling, `occlusion.rs`),
`--profile auto|weak` (`weak` emulates a WebGL2-class GPU: downlevel limits, no optional features),
`--ibl single|split|multi` (EnvironmentLight energy model), `--encode srgb|gamma22` (`gamma22` = X_ITE's output curve).

### Viewer controls

```text
mouse  left-drag orbit · right/middle-drag pan · wheel zoom · drop a .x3d file to open it
1-7    view: lit · normals · depth · base colour · lighting only · facing (green front / red back) · uv
V      next view (cycles 1-7 and the debug views)
Tab    next Viewpoint      F  frame everything    R  reset to the first Viewpoint
W      wireframe           H  headlight on/off    C  colour mode (display ↔ linear)
B      back-face culling   L  lines               P  points
+ / -  exposure             [ / ]  thinner/thicker lines and points    Space  pause/run animation
T      tone map (off · ACES · AgX)   G  bloom (glow)   O  sun shadows   I  order-independent transparency
S      save screenshot     F5 reload              Esc quit
N      navigation: examine · walk · fly (arrows move and turn, PgUp/PgDn fly up/down, drag to look)
X      truth mode: the path tracer, live (samples pile up while the camera rests; X again rebuilds it)
Z      truth mode denoiser on/off
(a scene with a KeySensor or StringSensor gets every key but Esc)
```

![Six debug views of the strips-and-fans scene](docs/debug-views.png)
*`render --sheet`: lit · normals · depth · base colour / lighting only · facing · uv (an earlier six-view sheet).*

## A hard one: Giza v2.1

`gobbler-worlds-within` in x3d.demo nests **Giza v2.1** in the Gobbler. It's a real test:

- 7 Inlined files: plateau, terrain, a 160k-triangle Sphinx, temples, the Osiris Shaft, the sky bubble;
- PhysicalMaterials with albedo / normal / ORM maps, terrain UVs generated from positions (`COORD` +
  a column-major `TextureTransformMatrix3D`);
- Khufu inside an `LOD` whose ranges force its mesh level;
- the Osiris Shaft's torches (intensity 30–46) scoped with `global='false'`.

Each of those broke something in the first render, and each fix is now a feature with a test.

The Giza assets are private and aren't in this repo. To render them, put **`giza-tour.x3d`** (shipped
separately; it holds only Viewpoints, the sky placement and two Inlines) next to `giza-nest.x3d` and run:

```sh
x3d-view view giza-tour.x3d --load-all-inlines          # Tab cycles the 5 views
x3d-view render giza-tour.x3d --load-all-inlines --viewpoint 4 -o sphinx.png
```

Four of its Viewpoints are the host page's camera stops (`data/bird/worlds.json`), converted out
of the Gobbler's frame (`GizaWorld`: translation `4.824973 -1.632408 1.001651`, scale `0.000328`);
the fifth frames the Sphinx. `--load-all-inlines` loads the Sphinx mesh, which the host loads by
proximity. The six Khufu splat files it also asks for aren't in the repo, and are reported.

## Animated shader art: Gobbler 3

![Gobbler 3 at t = 8 s, drawn with its own six GLSL shaders](docs/gobbler.png)

`gobbler3-webgpu/v1/gobbler3.x3d` from x3d.demo is the opposite of Giza: few triangles, but
everything moves and almost nothing uses a built-in material. Six **ComposedShaders**
(facets, ribbons, the eye, the sky, star sprites) are written in X_ITE's GLSL ES 300; 60 ROUTEs
drive them; binding the first Viewpoint starts the intro, where a star cloud gathers into the bird.

```sh
x3d-view view gobbler3.x3d                 # Space pauses, Tab walks the 7 Viewpoints
x3d-view render gobbler3.x3d --time 8 --viewpoint 2 -o eye.png
x3d-view shaders gobbler3.x3d --show       # the GLSL 450 that naga actually compiles
```

How the shaders get through (`glsl.rs`, `custom.rs`): loose `uniform`s are gathered into one
`X3DUniforms` block at set 0, varyings get locations matched by name, `gl_PointSize` /
`gl_PointCoord` are rewritten so points become instanced sprites, then naga parses, validates
and *reflects* the result, so the Rust side knows every field's byte offset. A shape is blended
only if X_ITE would blend it: a transparent material, a texture with alpha, or `ColorRGBA`.
Blended shapes are sorted back to front by their centres; with `--oit` (key **I**, web option
`oit`) they are instead averaged by McGuire and Bavoil's weighted-blended order-independent
transparency (`oit.rs`), so shapes that pass through each other blend evenly. It needs float
render targets (not WebGL2); ComposedShader shapes stay sorted.

**ParticleSystem** runs in compute (`particles.rs`; not on WebGL2): Point, Cone, Explosion,
**Polyline** (along the segments, by length), **Surface** (on any geometry, by area, out along its
normals) and **Volume** emitters (inside the closed surface its faces make); Force, Wind and
**BoundedPhysicsModel** with any geometry (particles bounce off its triangles, up to 256);
`geometryType` QUAD / SPRITE, TRIANGLE, LINE (along the velocity, `particleSize.y` long) and POINT
(GEOMETRY is drawn as quads); `colorKey` ramps; the Appearance's texture, stepped through
`texCoordKey` rectangles. See `scenes/37_particle_emitters.x3d`.

## Behaviour: a third runtime under the judge

x3d.loom's behaviour judge (`x3d.export/tools/behaviour_judge.py`) records X_ITE playing an X3D scene and Babylon playing
its glTF + KHR_interactivity, and grades the motion frame by frame against thresholds registered before the first run.
`x3d-view behaviour` gives it a third runtime with an exact clock, and `tools/behaviour_wgpu.py` writes x3d.wgpu's samples
where the grader expects Babylon's. Each scene is clicked at the time X_ITE's page stamped its own click. The grader is not changed.

```sh
python3 tools/behaviour_wgpu.py JUDGE_DIR --bin target/debug/x3d-view       # → JUDGE_DIR/recordings-wgpu.json
python3 x3d.loom/x3d.export/tools/behaviour_judge.py JUDGE_DIR recordings-wgpu.json
python3 tools/behaviour_wgpu.py JUDGE_DIR --control reverse|speed2|nostart   # planted faults, on the X3D side
python3 tools/behaviour_fuzz.py OUT --n 200 --seed 1                         # random graphs vs an independent spec reading
```

| x3d.wgpu vs X_ITE 16.6.0 (receipts in [docs/behaviour/](docs/behaviour)) | AGREE | NEAR | FAR |
|---|--:|--:|--:|
| translation / rotation / scale, 66 channels in 27 scenes (`trs-judge.txt`) | 58 | 8 | 0 |
| colour, opacity, Switch and `visible`, 83 channels in 38 scenes (`ptr-judge.txt`) | 78 | 5 | 0 |

The first runs found three bugs here. They gave 2 FAR in each corpus (`trs-judge.txt`, `ptr-judge.txt`, the `run1` lines), and each is now fixed with a test:
- SFRotation was parsed in f32. `0 1 0 3.14159265` then rounds to just over π, and the slerp turned the wrong way.
- A white or black ColorInterpolator key took hue 0. It now takes the other end's hue, the rule that fits X_ITE on 7 of 7 colour scenes (`ptr-colour-models.json`).
- Once rotations were exact, a straight-down Viewpoint showed that the orbit camera took its heading from rounding noise near the poles (`camera.rs` tests).

Every NEAR comes from an X_ITE recording whose frames stalled (frame p95 ≥ 50.8 ms against a median of 25.2 ms for AGREE channels, `trs-grades-vs-frames.json`).
The planted faults are caught on 48/48, 64/64 and 64/64 observable TRS channels and on 58/61, 79/80 and 80/80 pointer channels; the misses and their reasons are in the judge files.
Two runs give byte-identical samples (`trs-determinism.json`).

## Image-based lighting

![09_environment.x3d: gold metal (top) and red plastic (bottom), roughness 0 → 1, lit only by an EnvironmentLight sky](docs/environment.png)

`EnvironmentLight` lights PhysicalMaterials from a cube map. `environment.rs` does the
integrals once on the CPU: 9 spherical-harmonic coefficients for diffuse light, and a GGX
blur per roughness level stored as mips for reflections. Against 26 X_ITE white-furnace
measurements, the multiple-scattering model is within 2 bytes everywhere, and within 1 with
X_ITE's own 2.2 encode ([RESEARCH-ibl.md](RESEARCH-ibl.md)).

## Lighting extras

![Still life and terrain: plain (left), and with --shadows --tone-map agx --exposure 1.4 (right)](docs/lighting.png)

All three are **off by default**, so pictures still match X_ITE.

- **Tone mapping** (`--tone-map aces|agx`, key **T**): the scene renders into a 16-bit float
  target, so nothing clips at 1.0; then `--exposure` scales all light and a curve maps it to the
  screen. ACES is punchy; AgX turns very bright colours toward white instead of shifting their
  hue. On scenes authored for X_ITE (LDR colours) the curve mostly flattens contrast. It's for
  bright PBR and emissive scenes.
- **Bloom** (`--bloom 0.15`, key **G**): light above `--bloom-threshold` is blurred through a
  mip chain (13-tap down, tent up) and added back. Sprites and emissive surfaces glow.
- **Shadows** (`--shadows`, key **O**): lights with X3D 4 `shadows='true'` cast (or, if none
  asks, the first DirectionalLight), darkened by `shadowIntensity`. The sun gets up to 4
  *cascades* fitted texel-stably to slices of the view (no shimmer as the camera moves); a
  SpotLight gets one perspective map, a PointLight six (a cube). 3×3 PCF. Sizes and layer
  counts come from the GPU budget.

![Spot and point light shadows: off (left) and on (right)](docs/local-shadows.png)

## How it fits together

```text
 .x3d ─▶ x3d-scene ─────────────────────────▶ Scene { draws, lights, viewpoints, background, report }
         roxmltree (zero-copy) → DEF/USE → Inline (nested, cached)          │  each draw: mesh, matrix,
         → Transform stack, LOD tags, light scopes                          │  material + texture paths,
         → tessellate (fan, Newell normals, creaseAngle, texcoords) → weld  │  LOD tags, light scopes
                                                                            ▼
         x3d-render:  Renderer::set_scene ── one vertex/index buffer per unique mesh
                                          ├─ one uniform buffer, a 512-byte slot per draw
                                          └─ TextureCache: decode, mipmap, upload once per file;
                                             one bind group per distinct texture set
                      Renderer::render ──── frame uniform (camera + ≤ 16 lights) + light clusters
                                          └─ pick LOD levels → opaque draws, then transparent
                                             back-to-front; pipelines cached per
                                             (topology, blend, cull, wireframe, shader, hdr)
                      Renderer::update ──── after Scene::advance(t): matrices, materials,
                                             lights, switches and shader fields that changed
                      [shadow pass] → scene pass → [bloom + tone map]
                              │
               viewer (winit, Vulkan swapchain)   headless (texture → buffer → PNG)
```

- **`crates/x3d-scene`** — no GPU code at all, so it builds and tests anywhere.
  Parsing, Inline, the scene graph walk, tessellation and the loss report. Textures are
  resolved to file paths here; decoding them is the renderer's job.
- **`crates/x3d-render`** — the wgpu renderer, the `x3d-view` binary, the
  hello-triangle example, and pixel-checking GPU tests.
- **`scenes/`** — nine sample scenes, from "four primitives" to "what gets skipped" and an EnvironmentLight material sweep (`09_environment.x3d`).

### Colour: display vs linear

X_ITE lights classic `Material`s **in display space** (colour values used as-is,
`ρ · i`), which is what x3d.lab measured as the reference. That is the default
here (`--color-mode display`), so pictures should line up with X_ITE. `--color-mode
linear` (key **C**) decodes sRGB colours, lights in linear space, and re-encodes:
smoother falloff, and closer to what a glTF/PBR engine would do.

`PhysicalMaterial` is always lit in linear space with the glTF BRDF (Lambert + GGX,
Smith visibility, Schlick Fresnel), with colours taken as linear and textures decoded
from sRGB. It is calibrated against x3d.lab's X_ITE measurement: baseColor 0.8 under a
DirectionalLight of 0.3 draws **78/255** in both (a GPU test checks it). There is no
environment lighting yet, so bare metals look dark (see the IBL quest). The shader also
copes with sRGB swapchain formats, by handing them linear values.

## Testing

```sh
cargo test --workspace          # 148 tests (docs/behaviour/tests.txt): unit, integration, property, doc, GPU pixel, golden, conformance
X3D_REQUIRE_GPU=1 cargo test --workspace   # what CI runs: no adapter is a failure, not a skip
X3D_BLESS=1 cargo test -p x3d-render --test golden   # re-bless golden images on this adapter
cargo clippy --workspace --all-targets -- -D warnings
```

The GPU tests render tiny scenes and check exact pixels: a box under the
headlight is (255, 0, 0); 50 % white over red is (255, 128, 128); display vs
linear lighting of 0.8 grey at 45° gives 144 vs 175; PBR gives X_ITE's 78; a 2 × 2
texture is sampled the right way up; a 4-pixel LineProperties line is 4 pixels wide; a
ComposedShader paints its field's colour, and a ROUTE into that field repaints it; ACES maps
display 0.5 to 154; bloom spills past an edge; a 45° sun puts a slab's shadow where it belongs.
A test parses the WGSL with
**naga** and checks the Rust uniform structs have exactly the shader's byte sizes.

**Golden images** (`tests/golden/`) diff every sample scene against PNGs blessed on a named
adapter, with a per-adapter tolerance table that says why each row exists. **Conformance**
(`conformance/`) checks pixels against X_ITE measurements and refuses any scene changed since
x3d_mcp validated it. **Fuzzing** (`fuzz/`, cargo-fuzz) hits the loader + animation runtime and
the GLSL → naga path. Every number, with its source: [HARDENING.md](HARDENING.md).

**Software-driver testing (0.5.1):** conformance tests hold an exclusive GPU
fixture through device teardown, including under libtest's default parallel
scheduling. CI also runs `cargo test --workspace -- --test-threads=1 --nocapture`
with `RUST_BACKTRACE=1`, a cold-cache conformance guard, and native crash
diagnostics. Evidence and the limits of the diagnosis are in
[the lavapipe investigation](docs/LAVAPIPE-0.5.1.md).

**No GPU?** Install a software Vulkan driver, and everything (window included,
under Xvfb) works on the CPU:

```sh
sudo apt install mesa-vulkan-drivers        # lavapipe / llvmpipe
cargo run -p x3d-render -- adapters --backend vulkan
```

## Requirements

- Rust 1.85+ (edition 2024).
- A GPU with Vulkan, Metal or DX12 — or lavapipe as above.
- Linux windowing needs the usual X11/Wayland libraries (`libxkbcommon-x11`, `libxcursor`, …).

Crates: wgpu 30, naga 30 (GLSL in), winit 0.30, glam 0.34, roxmltree, bytemuck, clap, thiserror/anyhow, image (PNG, JPEG), proptest.
Safe Rust (`unsafe_code = "deny"`), except one audited call in `pipeline_cache.rs`.

## Licence

MIT OR Apache-2.0.


## In the browser (WebAssembly)

`crates/x3d-web` compiles the same renderer to WebAssembly. `web/index.html` is a
small page around it: WebGPU first, falling back to WebGL2 (wgpu's GL backend,
which runs under the `Weak` budget: no HDR, no compute culling).

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
web/build.sh                                  # writes web/dist/
python3 -m http.server -d web/dist 8000       # open http://localhost:8000/
```

Add `?backend=gl` or `?backend=webgpu` to the URL to force one. Chrome may blocklist
WebGPU on some Intel GPUs: enable `chrome://flags/#enable-unsafe-webgpu`, or let the
page fall back to WebGL2. Scenes that need external files (Inline, textures) are
not fetched by the page; paste self-contained X3D into the text box.

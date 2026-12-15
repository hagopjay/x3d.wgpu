# Spec-model oracle

x3d.wgpu's event model, checked against [x3d-cpp](https://github.com/delta9000/x3d-cpp)'s
*spec models*: Python readings of ISO/IEC 19775-1 node clauses that generate random scenes
and inputs and predict every event, tick by tick, with each prediction citing its clause.
x3d-cpp is MIT-licensed, © 2026 Ben Sandbrook. Nothing of it is copied here: its oracle
drives our runner over the same line protocol its own runner (`x3d_scene_run`) speaks.

```bash
conformance/spec-oracle/run.sh /path/to/x3d-cpp                 # every model, 4 seeds × 10 cases
conformance/spec-oracle/run.sh /path/to/x3d-cpp --models TimeSensor --seeds 20 --repro /tmp/repro
```

- `crates/x3d-scene/examples/spec_run.rs` is the runner. Sent values are typed from the
  X3D Unified Object Model (`X3D_UOM`, x3d-cpp ships it). Every DEF a scenario names gets an
  event-graph node through `MetadataString name='sync'`, as live handles do.
- `Scene::step_traced` (new in `runtime.rs`) runs one frame at an absolute time with sends
  delivered first and returns every event the frame caused.
- x3d.wgpu's clock starts at load = 1e9 s. The runner moves a scenario's time base onto it
  (authored, defaulted and sent SFTime instants in; reported instants out). Durations are
  untouched. Generated times lie on a 1/64 s grid, so the shift is exact.
- `summary.py` sorts a run into models that are clean, rules that differ on events or values,
  rules that fail only because the runner reports no stored or initial value, and models the
  runner cannot drive yet.

## First run (2026-12-14, x3d-cpp main, x3d.wgpu hagsmac main 13b6128)

90 behaviour models, 3,600 cases: 95,459 predictions checked, 119,543 silent ticks confirmed.

| | Models |
|---|---|
| Clean on every event (before the fixes) | BooleanFilter, BooleanTrigger, TimeTrigger, BooleanToggle, PositionInterpolator, PositionInterpolator2D, CoordinateInterpolator2D, NormalInterpolator, OrientationInterpolator, ColorInterpolator (the last seven differ only on initial values the runner cannot read) |
| Differ on events or values | 44, among them TimeSensor, IntegerTrigger, the sequencers, EaseInEaseOut, the spline, NURBS and Coordinate interpolators, all 14 Followers, TransformSensor, the pick sensors, LoadSensor, Inline, EXTERNPROTO |
| Not driven yet | 64: pointer, key, viewer and navigation actions, render-feed and mesh snapshots (all 31 geometry models), audio, SFNode/MFNode sends, Script fields, MFVec3d |
| Skipped | 10 physics models (the runner reports no physics backend) |

### Differences reproduced by hand, and fixed

Each was shrunk by the oracle (`--repro`), read from the trace, and fixed in `x3d-scene`.

| Node | Rule (clause) | Was | Now |
|---|---|---|---|
| TimeSensor | stop, §8.4.1 | At `now >= stopTime`, only `isActive FALSE` | Final `time` = stopTime and the fraction there, then `isActive FALSE` |
| TimeSensor | disable, activate, stop-now, §8.2.4.3 | Clocks ticked before inputs, so `set_enabled`, `set_startTime` and `set_stopTime` acted a tick late | An input takes effect in its own timestamp, after what time alone caused (§8.2.3) |
| TimeSensor | cycle-end, §8.2.4.3 | With `loop` set FALSE mid-run, the end sent elapsedTime = cycleInterval and no `time` | Ends at the boundary of the cycle in progress with that `time`, fraction 1 and the true elapsedTime |
| TimeSensor | cycle-time, §8.4.1 | `cycleTime` = the tick's time | The time the cycle began |
| TimeSensor | pause, resume, report, §8.2.4.4 | Pause and resume back-dated to pauseTime/resumeTime, and a tick late after an input | At the tick that sees them (an input's tick included), reported in `pauseTime_changed` / `resumeTime_changed` |
| IntegerTrigger | ignore-false, rekey, §30.4.6 | FALSE fired; `set_integerKey` sent no `triggerValue` | Only TRUE fires; a new integerKey sends `triggerValue` too |
| BooleanSequencer, IntegerSequencer | next, previous, repeated-key, once-per-interval, §30.2.4 / §30.3.1 | No `next`/`previous`; a repeated key took its last value; every fraction sent | New `Behaviour::Sequencer` with a selected index |
| EaseInEaseOut | §19.4.4 | `set_key` / `set_easeInEaseOut` ignored | Taken at once |
| Spline*Interpolator | clamp-low, clamp-high, no-keys, §19.2.2 / §19.3.1 | `set_key` / `set_keyValue` / `set_keyVelocity` ignored | The spline is rebuilt from its fields |
| ScalarInterpolator (all linear interpolators) | no-keys, §19.3.1 | Sent a value with an empty `key` | Sends nothing |
| The event cascade | route, once, loop, fan-out, redundant, §4.4.8 | Each *route* fired once per timestamp, so a field reached twice sent twice and loops went round once more; repeated routes all fired | Each *field* sends at most once per timestamp (the first), which also ends loops; fan-in still delivers every event; a route repeating another's path (also by its `set_` / `_changed` alias) is ignored |
| All 14 Followers | init-same, init-start, start, step, end, end-vector, set-value, set-value-stop, set-value-restart, store, §39.3 | No report at initialization; a step and an input in one timestamp both sent `value_changed`; a destination applied before the step that should still use the old one; `tau` and `tolerance` inputs ignored; MF followers ended point by point; colours moved in HSV | One machine for SF and MF values: the first frame reports the initial state, inputs come before the step and may hold it, a destination received while a damper moves applies from its next step, set_value stops and restarts as 39.3.3 says (the TRUE at the next step), `tau`/`tolerance` take effect at once, the end test spans every point (largest distance), and colours move in RGB as the equations do |

Two existing tests encoded the old behaviour and were brought to the clause:
`a_cycle_cut_short_by_stop_time_does_not_finish` (the final fraction at stopTime is 0.5, never 1)
and `pause_and_resume` (the clock stops at the tick that sees pauseTime).
`press_and_release_are_separate_timestamps` relied on IntegerTrigger firing on FALSE; it now
routes `inputNegate`. The follower unit tests were rewritten for the clause's timing, and
`a_colour_damper_fades_a_material` now expects the RGB midpoint.

**Kept on purpose.** A startTime more than 10⁶ s before load (`startTime='0'`, the default)
counts its cycles from load, not from 1970, so looping demos start their first cycle with the
scene. The oracle reports this as `fraction` / `cycle-time` at tick 0 for those sensors only.

After the fixes: clean on every event are EventCascade (16,671 predictions over 200 cases), all 14 Followers (about 160,000 predictions over 20 seeds each), BooleanFilter, BooleanTrigger, TimeTrigger,
BooleanToggle, IntegerTrigger, both sequencers, EaseInEaseOut, TimeSensorPause and all
linear interpolators except CoordinateInterpolator (the rest fail only on initial values the
runner cannot read).

## Second pass: initial values (2026-12-14)

`Scene::initial_value(def, field)` (new in `runtime.rs`) answers what a field reads as before any
event, from the node's own state: an interpolator's `value_changed` is `keyValue[0]` (19.3.1), a
sensor's `isActive` FALSE, a toggle's `toggle`, a TimeSensor's own fields, a spline's fields.
It is not general field reflection: Targets and unmodelled fields answer `None` and stay unread.
The runner reports these as `initial` and counts stored values from them. x3d-rc seeds the
outputOnly fields of its field mirror from it too, so `scene.read` of `P#value_changed` answers.

Reading them turned two "unread" rules into real differences, both fixed:

| Node | Rule (clause) | Was | Now |
|---|---|---|---|
| Spline*Interpolator | store, §19.4.x | `set_closed` / `set_normalizeVelocity` ignored | The spline is rebuilt with the new flag |
| Spline*Interpolator | segment, §19.2.4 | Tangent scale factors swapped (leaving key i scaled by the interval *after* it); `normalizeVelocity` rescaled computed tangents too; `closed` beat given end velocities | The clause's letter: T0ᵢ = F⁺ᵢ·Tᵢ with F⁺ᵢ = 2·Δbefore/(Δbefore+Δafter), T1ᵢ = F⁻ᵢ·Tᵢ; only given velocities are normalized; given end velocities cancel `closed` |

The pick sensors' `active` rule, "unread" before, now shows a real event difference (isActive
FALSE is not sent when the last pick goes away); left for a picking pass.

Full run after it: **34 models clean on every rule** (from 20): the seven linear interpolators,
the three splines, BooleanToggle, IntegerTrigger, EventCascade and TimeSensorPause joined.
95,154 predictions over 3,600 cases. The three splines: 15,620 predictions over 600 cases, clean.

## Third pass: pick sensors (2026-12-14)

All four pick sensors are clean at 20 seeds (800 cases, 3,057 predictions). Picking already ran at
the start of the cascade, before the frame's sends, which is the oracle's reading of 38.2.2 ("what a
frame sets up is reported at the start of the next frame"). What differed:

| Rule (clause) | Was | Now |
|---|---|---|
| point, active (38.2.2) | `set_point` on the pickingGeometry's Coordinate ignored | New `Target::PickGeometry`: new points become the sensor's shape (points, or LineSet / IndexedLineSet segments) |
| active, pickable-group (38.4.2) | `PickableGroup.set_pickable` ignored: pickability fixed at load | New `Target::Pickable`; each draw counts the unpickable groups around it (`Draw::unpickable`), read at each pick |
| point, normal, closest, sorted (38.3.2, 38.4.1) | CLOSEST and ANY kept one *hit*; ALL / ALL_SORTED listed hits by triangle or distance | Sorting is by *object*: CLOSEST the object with the nearest hit, ANY the first found, ALL_SORTED objects by first hit, each object's crossings together and in order along the line (so pickedPoint follows pickedGeometry) |
| clear (38.4.1, 38.4.3) | Nothing sent when the last pick went away | `pickedPoint` (and for lines `pickedNormal`, `pickedTextureCoordinate`) sent empty |
| disabled, silent (38.2.2) | `set_enabled FALSE` sent `isActive FALSE` in the same timestamp | Reported by the next frame's evaluation; a disabled sensor sends no picked fields and keeps what it last said |

`a_line_finds_the_closest_surface_and_skips_unpickable_groups` now expects the wall's two faces
(CLOSEST is the nearest object); `set_pickable_and_new_points_take_effect_at_the_next_frame` is new.

Full run after it: **38 models clean** (95,160 predictions over 3,600 cases).

## Fourth pass: CoordinateInterpolator (2026-12-14)

It sent its *fraction* and left the Coordinate's morph to blend the rows, so every value rule
(at-key, between, clamp-low, clamp-high, repeated-key) saw a number where 19.4.3 gives an MFVec3f,
and `set_keyValue` was ignored. It now sends the blended row as an MFVec3f, as NormalInterpolator
already did; a Coordinate takes it as new points (`Morph::set_points`, the path Scripts used), and
`keyValue` events replace the rows. Clean at 20 seeds (200 cases, 4,950 predictions). x3d-rc no
longer computes those points itself (`coordinate_rows` is gone); 52/52 still pass.

Full run after it: **39 models clean**.

## Fifth pass: TransformSensor (2026-12-14)

Every one of its 40 cases differed; it is now clean at 20 seeds (200 cases, 12,470 predictions).
The root was timing. Environmental sensors were read at the start of a cascade, so a target moved
by an event was seen one timestamp late. 22.4.2 (as the oracle reads it: "event-time") puts the
target in or out of the box at the timestamp of the event that moved it.

| Rule (clause) | Was | Now |
|---|---|---|
| enter, exit, pose, event-time, region, enable-enter, point-target (22.4.2) | Sensed before the cascade: a tick late | `Animation::sense_transforms` runs after the cascade's writes and world update; what it sends runs as a follow-up pass of the same timestamp (`cascade_once(…, follow_up: true)`: no sensors, clocks or followers again; at most 8 rounds) |
| disable-exit (22.4.2) | Disabling an active sensor sent isActive FALSE only | Also `exitTime` (now), for every environmental sensor but Collision |
| exit-pose (22.4.2, reading) | Nothing on leaving but isActive and exitTime | The pose outputs whose value changed, where the target went |
| store (22.3.1) | `set_enabled` / `set_center` / `set_size` taken silently | Echoed as `enabled_changed` / `center_changed` / `size_changed` (4.4.2.2); `initial_value` reads center and size |

ProximitySensor and VisibilitySensor keep start-of-cascade sensing: the viewer moves between frames,
not by events. `transform_sensor_watches_its_target_move_through_the_box` now expects the entry in
the move's own timestamp, and nothing the frame after.

Full run after it: **40 models clean** (95,113 predictions over 3,600 cases).

## Sixth pass: ViewpointTransition (2026-12-14)

All 40 cases differed: x3d-scene had no viewer of its own (hosts set one and snap the camera to a
newly bound Viewpoint), no transitions and no `transitionComplete`. It now has an opt-in view rig,
and the model is clean at 20 seeds (200 cases, 12,800 predictions).

- `Scene::drive_viewer()` puts a `navigate::ViewRig` at the bound Viewpoint. A bind runs the
  NavigationInfo transition (23.4.4): `transitionType` is an ordered list, the first name
  recognized applies (case-sensitive), LINEAR when none is; TELEPORT, or LINEAR over 0 s, lands at
  the bind; LINEAR moves along the straight line and turns along the shortest arc in proportion to
  the time since the bind, and ends at the first step at or past `transitionTime`. ANIMATE is done
  as LINEAR. A Viewpoint with `jump` FALSE does not move the view.
- NavigationInfo is now an event-graph node: it sends `transitionComplete` TRUE when a transition
  ends (at the bind for a teleport).
- ProximitySensors join TransformSensors in the after-the-cascade check, so a teleport into one
  sends `enterTime` with the bind's timestamp (23.3.1), and the viewer at load is reported in the
  first tick (22.4.1).
- New fields: `Viewpoint::jump`, `Navigation::transition_type` / `transition_time`.

The runner calls `drive_viewer`, and so do the desktop (`x3d-view`) and web viewers: at rest the
rig follows their camera (`set_view`), so a transition starts where the user is; during one, their
orbit camera follows the rig (`headless::follow_viewpoint`, orbit distance interpolated) and lands
on `camera_for` the Viewpoint. `scenes/56_viewpoint_transition.x3d` shows it; tests
`x3d-render/tests/view_transition.rs`. New test: `the_view_rig_runs_navigation_transitions_and_reports_the_end`.

Full run after it: **41 models clean**.

## Seventh pass: Metadata values (2026-12-14)

All four Metadata models differed on every case: a metadata node had no event node, so it had no
stored value, sent no `value_changed` echo (4.4.2.2) and took no routes (7.2.4.3).

- Every DEF'd MetadataBoolean / Integer / Float / Double / String outside a ProtoDeclare now gets an
  event node, as a Script does, routed or not: `Behaviour::Metadata(List)`. `set_value` stores the
  list and echoes it; `initial_value` gives the file's list.
- MetadataDouble keeps f64 (`List::Time`). A float list or a single value of the node's kind is
  taken and converted. The runner (`spec_run`) and `x3d-rc` now read MFDouble as f64: as f32,
  11341579.625 came out as 11341580, and that was the only remaining MetadataDouble difference.
- New tests: `crates/x3d-scene/tests/metadata.rs` (initial list, echo and route at full double
  precision, kind conversion).

20 seeds: 800 cases, 0 differ. Full run after it: **45 models clean**.

## Eighth pass: DIS mode flags (2026-12-14)

EspduMode, ReceiverMode, SignalMode and TransmitterMode differed on `changed-flag` (28.2.3: a mode
change publishes each flag that changes). `set_networkMode` only marked the node for an announcement
at the next DIS network tick (`Scene::advance`). The runner never runs that tick, and the
announcement sent all three flags, not just the ones that changed.

- `Net::set` sends `isStandAlone` / `isNetworkReader` / `isNetworkWriter` for each flag that flips,
  into the node's `out`. The cascade takes DIS events in its follow-up rounds, so they leave in the
  timestamp of the change.
- Loading still sets fields through `set`: the loader clears those events and keeps the load-time
  announcement for the first frame of a host.
- `initial_value` answers DIS nodes from their state: `isActive`, the mode flags, `networkMode`, and
  the other fields `get` knows. This reads the "inactive" and "initial-mode" rules.
- Known edge: a mode change in a host's very first frame meets the load announcement in the same
  timestamp, and field-once-per-timestamp keeps the announcement's flags.
- New test: `a_mode_change_sends_the_flags_that_change_in_its_own_timestamp` (dis_runtime.rs), which
  also covers the oracle's unreached `unchanged-flag` rule.

20 seeds: 800 cases, 0 differ. Full run after it: **49 models clean**.

The X3DRC acceptance test `test_session_close_cancels_with_status` failed about one run in three. The
server answered `session.close` before sending the `cancelled` statuses, and the Python client
closes as soon as it has its answer. Statuses now go first (`cancel_queued`); 10 of 10 runs passed.

## Ninth pass: NURBS interpolators (2026-12-15)

The three NURBS interpolators differed on curve, clamp, tangent, surface, normal and store. There
were three causes:

1. **The weight convention.** 27.2.3 doesn't say whether `controlPoint` is a plain point or already
   the weight times the point. FreeWRL, Castle/view3dscene, InstantPlayer, White Dune and X3DOM all
   take it as pre-multiplied (x3d-cpp finding NRB-4); x3d.wgpu took it as plain. The owner chose
   **pre-multiplied** (2026-12-15), for NURBS geometry too: `C = Σ N·P / Σ N·w`. Content with weights
   of 1 is unchanged. Weighted content written for the plain reading changes shape: scene 30's four
   rational circles were rewritten with each corner as √½ × (±1, ±1), and the circle fixtures in
   `tests/nurbs.rs` likewise. Scene 30 still matches its old golden.
2. **Approximation.** The curve interpolators were a 257-sample lookup table. They are now
   `nurbs::CurveEval` / `SurfaceEval`: exact f64 evaluation at each `set_fraction`, derivatives from
   the basis, the knot domain clamped, a fraction within one f32 step of a knot snapped onto it. The
   tangent is taken from above, except at the domain's end (from below), and is turned onto +Z by the
   shortest arc.
3. **Default knots.** A knot vector of the wrong length now becomes the uniform one clamped on
   [0, 1] (was 0..n-order+1). Closed curves use `i / (n + order - 1)`. A usable-length vector that
   breaks 27.2.3 (going backwards, an over-long run) leaves the output undefined: nothing is sent.

`knot`, `weight` and `order` (curves) and `weight` (surface) are stored, echoed, and answered by
`initial_value`. `controlPoint` is taken too.

20 seeds: 600 cases, 0 differ. Full run after it: **52 models clean**.

Also: `scenes/56_viewpoint_transition.x3d` (sixth pass) had no golden image; it has one now. Only that
file was blessed, so the other goldens are untouched.

## Tenth pass: Inline and LoadSensor (2026-12-15)

InlineLoad and LoadSensorWatch differed in every case. The runner parsed scenes from a string with no
folder, so no Inline loaded. Inlines were also read once at load only: no `load`/`url` events, no
IMPORT, and LoadSensors reported "not loaded" for everything at the first frame.

- `parse_str_in(xml, dir, opts)` parses text as a file in `dir`; the runner uses it with the scene's
  folder. That also let EXTERNPROTO urls resolve, which cleared ExternalPrototype's
  `named-definition` difference.
- New `crate::inline`: every Inline is a slot. `load` and `url` are inputOutput (stored and echoed);
  changes are made after the cascade, so content is in place from the next one. A load splices a
  fresh copy (read from the file, so earlier state is gone) behind a switch of its own. An unload
  hides it, turns its event nodes into `Behaviour::Unloaded` and drops its routes. A TRUE to loaded
  content leaves it, with its state. A url set while nothing is loaded waits for the next TRUE.
- IMPORT / EXPORT (9.2.5, 9.2.6): a file's EXPORTs give their nodes event nodes and are listed in
  `Scene::exports`. An `<IMPORT AS>` is a `Behaviour::Import` node whose ROUTEs are copied onto the
  exported node of each loaded copy.
- LoadSensor (9.4.3) watches Inline slots (other url objects are still judged at load). It reports
  only when everything it watches has loaded (isLoaded TRUE, progress 1, loadTime) or one child has
  failed (isLoaded FALSE), at the cascade after the load. A child with `load` FALSE holds the outcome
  back; unloading reports nothing.
- DEF'd Inlines and LoadSensors always get event nodes (SAI can set `load` and read the sensor).
- Known limits: an unloaded copy's memory is kept (its draws hidden), and its lights and viewpoints
  stay. The viewers' handling of content loaded while running was not checked on screen.
- New tests: `crates/x3d-scene/tests/inline_runtime.rs` (IMPORT routing, keep/unload/fresh reload,
  url swap, deferred load, LoadSensor outcomes and silence).

20 seeds: 400 cases, 0 differ. Full run after it: **54 models clean**.

## Eleventh pass: EXTERNPROTO (2026-12-15)

ExternalPrototype differed on `first-definition` and `instance-field`, both from one bug. A url
without a `#Name` fragment looked for a PROTO named after the ExternProtoDeclare. 4.4.5.3 says it
means the file's first PROTO. `proto.rs` now takes the first ProtoDeclare when there is no
fragment, and the first url that gives one wins, passing over urls that name no file. With the
PROTO found, the instance's `fieldValue` overrides the file's default as before. The tenth pass
(the runner parsing with the scene's folder) had already cleared `named-definition`.

New test: `an_externproto_url_without_a_fragment_uses_the_first_proto` (tests/proto.rs).

20 seeds: 200 cases, 0 differ. Full run after it: **55 models clean**.

## Twelfth pass: HAnimMotion (2026-12-15)

HAnimMotion differed in every case. Motions were stepped only in `Scene::advance`, never in the
runner's cascade, and sent no events. Also:
- `frameIndex` was applied when the file gave none, which shifted a motion with a later startFrame.
- An explicit `endFrame="0"` was ignored, so a backwards motion (start 3, end 0) froze on frame 3.
- `next` / `previous` ignored the direction and the wrap.
- `channelsEnabled` was not read.

- Motions step in `cascade()`: once at its start (playback), and again after it, so `next`,
  `previous` and `frameIndex` show their frame in their own timestamp. A new frame sends
  `frameIndex`, and also `elapsedTime` (time since activation) when playback moved it on. `advance`
  no longer steps them separately.
- `next` moves one frame from startFrame towards endFrame and `previous` back; both wrap at the ends.
  A FALSE does nothing. `frameIndex` applies only when given. `channelsEnabled` FALSE leaves that
  channel's joint value alone.
- `initial_value` answers HAnimMotion (`frameCount`, `frameIndex`, `elapsedTime`, `enabled`, `loop`)
  and Transform/HAnimJoint fields (`translation`, `rotation`, `scale`, `center`) from the engine's
  state.
- The runner now re-reads each watched field no event touched every tick (SAI getValue), so a motion
  moving its joints shows as a change. It moved no other model.
- New test: `a_motion_plays_backwards_steps_by_hand_and_sends_its_frames` (tests/hanim.rs).

20 seeds: 200 cases, 0 differ. Full run after it: **56 models clean**. Every event model the runner
drives is clean except TimeSensor.

### Still open

- TimeSensor `cycle-time` / `fraction`: the deliberate load-phase deviation (a startTime more than
  1e6 s before load counts from load).
- Models the runner does not drive yet (pointer, viewer navigation, mesh and feed dumps, MFNode
  sends, audio, physics): listed as "not driven yet" by `summary.py`.

## What a run does not establish

- Stored and initial values of fields `Scene::initial_value` does not model (HAnimMotion): rules marked "unread only" are
  runner gaps.
- `step_traced` runs the event cascade only: streamed media, HAnimMotion clips, DIS and GeoLOD
  stepping in `Scene::advance` are not part of the frame.
- Rendering and meshes: pixel and geometry models need a feed/mesh dump and a renderer.

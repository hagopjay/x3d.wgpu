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

### Still open

- Spline `segment` (small Hermite differences, ~1e-3), CoordinateInterpolator,
  TransformSensor, pick sensors, ViewpointTransition, LoadSensor, Inline, EXTERNPROTO, NURBS,
  Metadata echo, DIS `changed-flag`: reported by the oracle, not yet read case by case.

## What a run does not establish

- Stored and initial field values: x3d-scene keeps no field reflection, so the runner
  reports only values seen in events. Rules marked "unread only" are runner gaps.
- `step_traced` runs the event cascade only: streamed media, HAnimMotion clips, DIS and GeoLOD
  stepping in `Scene::advance` are not part of the frame.
- Rendering and meshes: pixel and geometry models need a feed/mesh dump and a renderer.

# Handoff: pose fitting, garment binding and pose checks

State on branch `dev`. Read this before continuing the work that was in progress when this
session ended.

## What this work is

Making a private floor-pose emote (hands and knees, chest low) look right on characters of
different builds, and making clothing follow deep poses: the legs, arms, hands and fitted clothing
rest on the floor or body instead of floating, sinking or being pierced. The private assets used
to test it live outside the repository.

## Implemented

### Shared posing: `src/anim/character_pose.{hpp,cpp}`

`poseCharacter(mannequin, model, retarget, fit, source, play, gazeYaw, outfitClearance)` is the
one path the game (`Player::animate`) and the checks (`model_check`, `pose_check`) use, so the
checks see exactly what the game shows. The emote fit is optional (`nullptr` for the mannequin).
Outfit clearance is applied **before** the emote contacts so a hand placed on the floor is not
pushed away afterwards.

### EmoteFit ownership: `src/app.cpp`, `src/game/player.*`

`EmoteFit` is built while the character loads, **before** the CPU mesh is freed (the crash that
ended the previous session). `CharacterOption::fit` / `pendingFit` hold it; `Player` keeps an
`EmoteFit const *` and `setAppearance(model, retarget, fit)` takes it.

### Contact IK: `src/anim/limb_ik.{hpp,cpp}`

- `limbChain`, `reachLimb`, `turnNode`, `arc` are shared by `EmoteFit` contacts and the ledge
  reach in `Player::reachForLedge`.
- `LimbSurface` stores every relevant surface point with its real skinning influences (four
  bones), so fingers and toes turn with their own bones instead of riding rigidly on the hand or
  foot. Points are reduced to support points spread over directions (`keepExtremes`) so the
  lowest point is always present; a stride-based reduction had dropped it.
- `restOnGround` raises the *actual lowest point* rather than the joint past it, samples past
  the joint ends (`kBeyond`, for kneecaps and calf bulges), rests the whole lower segment, and
  uses 6 passes.
- New `leftShin`/`rightShin` ground contacts; `kneel` lowers (or raises) the hips by the knees'
  gap and bends the spine so the shoulders stay put.

### Garment binding: `src/anim/garment_layers.cpp`, `src/anim/skin_surface.cpp`

- **Skin detection** now picks the primitive reaching the most humanoid regions first, then the
  one carrying the most soft-tissue chains and closest to the tissue bones. The old order picked
  tight garments as "the body" when their tissue coverage was higher than the body's.
- **Tight clothing** (within 3 cm of the skin, not moved by garment spring bones) takes the
  skin's weights whole from the nearest skin triangle; loose garments keep their own bones and
  only share the tissue bones. This is standard weight transfer and fixes fitted garments
  sinking into the body during deep bends.

### Cloth proxy: `src/anim/cloth_sim.{hpp,cpp}`

Loose lower garments (skirts, robes, a coat's lower half) no longer rely only on spring bones.
`ClothRig` is built while the model loads:

- it selects the lower garment's primitives (cloth springs on a noticeable share of their
  vertices), from the waist down;
- it makes one proxy point per 3 cm cell and links points along the garment's own mesh edges;
- every point starts each frame at its representative vertex's **skinned position**, so the
  authored drape is exactly what the game showed before cloth existed;
- links relax each point towards its neighbours, and body capsules fitted to the skin plus the
  model's own VRM colliders on humanoid bones push points out of the body and the ground, each
  with a per-point rest overlap so standing still does not inflate the garment;
- it binds each garment vertex to its four nearest proxies with a sharp inverse-distance weight,
  and gives every bound vertex its four proxy influences (absolute palette indices).

Each proxy matrix is the representative's **current pose matrix**, moved by the point's collision
displacement. It turns with the body (the old translation-only matrix did not), and it equals the
authored skinning when nothing touches the garment, so standing and ordinary locomotion are
unchanged. The matrices are appended after the model's joints each frame; the renderer packs the
bound vertices with those influences, and `model_check`/`pose_check` run the same solve and use
the same influences.

This is a correction layer, not a free simulation: no gravity, inertia, substeps or speed limit.
A free PBD sheet pinned only at the waist collapses into a puddle on the floor, because folding
keeps every link length and nothing resists it; a skinned goal keeps the outfit's silhouette while
still letting a thigh or the floor push it. The upper garment keeps its authored weights: a coarse
proxy pinned at the shoulders moves worse than the bodice, which follows the arms.

### Contact surface and head/arm corrections: `src/anim/emote_fit.cpp`

- `touch` now places a hand or foot joint on the contact part and then moves it out by the
  effector's own surface extent (`LimbSurface::extent`), so the palm rests on the thigh instead
  of the wrist joint sinking into it. Hand contacts on the ground rest the hand's actual lowest
  point there, which also evens out hands of different shapes.
- `separateHeadAndArms` turns an upper arm away from the head when the pose crowds them, using
  the `BodyShape` head sphere and upper-arm capsule. It only acts on overlap, so ordinary emotes
  are unchanged.

### Pose check: `src/anim/pose_check.{hpp,cpp}`, `src/main.cpp`

`grphx --check-pose "<emote>" --character <model> [--pose-time <s>] [--pose-save <file>]
[--pose-compare <file>]` poses a character without opening the game and prints measurements:
limb heights, angles and spacing; skin below the ground and inside other limbs; clothing
penetration, distance from the body and spread on the ground; problems and "looks fine".

The clothing measurements now:
- ignore the body's own head, ears and eyes (they overlap the torso at the neck by design),
- ignore hair that is spring-driven,
- count only penetration that the **pose** causes, relative to the rest pose, so clothing modelled
  partly inside the body is not blamed on animation.

`--show-bindings` (documented in `docs/engine/14-editing-models.md`) colours garment vertices by
the body region they bind to. The report also lists the cloth proxy count, bound vertices,
binding error, proxies left in the body and cloth vertices inside the skin, so a proxy or binding
regression is visible in numbers.

## Verified

- Debug and Release build with no warnings; `tools/tidy.sh` reports nothing on the changed code.
- `grphx --validation --autopilot --frames 600 --display 2`: exit 0, **0 Vulkan validation
  errors**.
- `grphx --check-emote all` is unchanged from before this work (the mannequin path has no fit).
- On the private clothed test model, `--check-pose Sitting`:
  - hands were 4.3 cm and 4.7 cm inside the thighs, and the upper legs 3.7/3.3 cm inside the
    forearms; the hand/forearm results are now 1.1 cm and 1.0 cm, below the problem threshold;
  - clothing in the skin fell from 1059 to 431 vertices, and only 27 cloth-bound vertices remain
    inside the skin (deepest 4.7 cm near a thigh, from the 3 cm proxy resolution);
  - 2 of 867 proxies are inside the body, deepest 0.5 cm.
- The same check on the full model sheet (standing): the coat and its white underdress render
  exactly as they do without cloth, and Dance and Sit flare and bend around the legs without the
  old collapse.
- `--check-model all` reports 13 problems on the clothed test model, down from 22: no thousand-
  triangle stretch, a few skirt seam edges at 7–10 cm, hair-in-collider, the texture budget and
  8–9 cm of skirt below the ground in Slide/Sitting.
- The private floor-pose emote is not in this checkout, so its exact numbers (hand/knee ground
  clearance, coat splay) were **not** re-run here. The cloth proxy and corrections are built for
  it but need that emote to confirm.

## Added on 2026-12-06 (macOS)

- **Inertialization** (`anim/inertializer.*`): emotes switch at full weight; the difference from
  the last shown pose decays with a critically damped spring. Motion matching uses it too.
- **Foot placement** (`Player::plantFeet`): feet on slopes and steps, hips drop for the lower foot.
- **Full-body reach** (`EmoteFit::reachWithBody`): hips and spine move for contacts a limb cannot
  reach. Head/arm separation now runs before the hands (it pushed a floor-pose hand into the
  ground), and hands on the ground are turned so the fingers stay out of it (`turnToGround`).
- **XPBD cloth** (`anim/cloth_sim.*`, replacing the first goal-spring swing the same day):
  substeps of about 1/600 s, inextensible edges, bending, long-range tethers to the held top,
  links between overlapping layers, a damped drive to the skinned shape, air drag and body/ground
  friction. The skin follows each point's 12 cm neighbourhood, moved and turned by shape matching,
  so the coat and its lining stay together. About 0.9 ms a frame on the CPU for the test coat.
  `dt = 0` is the static fit; a frozen emote moment (contact sheets) resets cloth and springs.
- **Foot locking** (`Player::lockFoot`): planted feet stay where they landed while standing,
  walking, stopping and turning.
- **Inertialization subtracts the new animation's velocity** (measured the frame after the
  switch), as in Holden's method, and carries the old pose forward on the switch frame.
- **Motion matching**: normalized feet, foot-velocity and trajectory features over the gait
  cycles plus standing, inertialized switches.
- **A private floor-pose test emote** on this machine (`assets/motion/puppy_pose.private.*`,
  `emotes.private.json`): extended puppy pose, generated from keyframes by the `.py` next to it.
  On the private clothed test model, both hands rest within 1 cm of the floor through the whole pose.
- Recording: `--record <folder>`, `--no-grass`, `--camera-pitch`, `--camera-pan x,y`.

Verified: no warnings, clang-tidy clean on the changed files, `--validation --autopilot --frames
900` exit 0; Sit/Sitting on the clothed test model unchanged (`--pose-compare`); `--check-emote all` unchanged
(6 known problems: moonwalk slides, sitting on air, punch cross leans); `--check-model` on it 23
problems with the XPBD cloth, the same kinds as before (more clips report skirt seam stretch,
see below), plus skirt in the ground and hair-in-collider findings.

## Still to do, in priority order

1. **Corrective shapes for deep hip and knee bends** on the body and fitted clothing: creases and
   the body through the clothing (250+ vertices on the clothed test model in the puppy pose).
2. **Floor poses and the coat**: in the puppy pose hold the coat slides off the raised hips onto
   the floor, following its spring-bone goal, and crumples without self-collision. Options: cloth
   self-collision, or let the drive weaken in floor poses so gravity drapes it over the hips.
3. **Skirt seam stretch** in the check (`--check-model`): back to the old values in locomotion,
   higher in floor poses (Sit 15 cm, Puppy pose hold 20 cm against 7 to 10 before). Look at the
   seams between coat panels, which bind to their own sheet's points.
4. **Extend cloth above the waist** only with a weight fade at the boundary.
5. **More locomotion capture** for motion matching (starts, stops, turns, diagonals) before it
   drives all locomotion; today it only handles sideways and backwards in first person.
6. **Stride matching for the fast run**: the autopilot runs at 10 to 17 m/s while the run clip's
   planted foot moves with the body, so foot locking never engages there. Scale stride and
   playback to the ground speed (or add a sprint clip) so a planted foot is still.
7. Re-run the original private floor pose on the Windows machine.
8. Keep running `--check-model all` and `--check-emote all`.

## Notes and gotchas

- The mannequin path must keep working with a null fit.
- `EmoteFit` caches `BodyShape` and `LimbSurface`, both measured at load; do not build it after
  the CPU mesh is released.
- Keep outfit clearance before the emote contacts in `poseCharacter`.
- `SkinSurface` skin selection is region-first now; soft-tissue weight alone mispicks fitted
  garments.
- The clothing check compares against the rest pose; a garment modelled inside the body will not
  be reported, which is intentional.
- Private models and overrides stay outside the repository (`assets/private/` is git-ignored);
  do not commit them or their details.
- `ClothRig` must be built while the CPU mesh is alive (it binds by vertex index and samples the
  skin); it is built at the end of `loadSkinnedModel`, before `app.cpp` releases the mesh.
- **Never read `model.mesh` from the cloth at runtime.** The game releases it after upload, so a
  goal or pin built from mesh vertices silently turns off in the game while `model_check` and
  `pose_check` (which keep the mesh) still pass. `ClothRig` copies each representative's joints,
  weights and bind position while loading; use those. This was the bug behind the coat collapsing
  into the floor in the game.
- Cloth matrices are **not** in `SkinnedModel::palette`. `ClothRig` records `paletteBase =
  model.palette.size()` and writes its matrices after the model joints each frame. Any new
  skinning path must append them and use `model.cloth.influence(vertex)`; otherwise a bound
  vertex reads past the palette or stays bone-skinned.
- Cloth is lower-body only: primitives with cloth springs (at least 5% of their vertices), from
  the waist down. Fitted clothing keeps the skin's weights. Extending it upward needs a fade at
  the boundary.
- Cloth has **no gravity or inertia**. Points start at the skinned shape and are only pushed out
  of the body and the ground. Do not add free fall without bending stiffness or a goal: a
  distance-only sheet pinned at the waist folds into a puddle, because folding keeps every link
  length. If swing is wanted, add a weak goal constraint first.
- The cloth proxy is coarse (3 cm points, four-point binding). Its seam stretch and ground hem
  findings in `--check-model` are the resolution limit, not a binding bug.
- Key commands:
  - Windows build: `cmd /c build\bind-build.private.bat`
  - macOS/Linux build: `cmake --build --preset macos-debug` (or `linux-debug`)
  - Check a pose: `build/windows-release/grphx.exe --check-pose "<emote>" --character <model>`
    (or `build/macos-debug/grphx ...`)
  - Contact sheet: `build/windows-release/grphx.exe --character <model> --emote "<emote>"
    --contact-sheet build\pose.png --display 2`
  - Validation: `build/windows-debug/grphx.exe --validation --autopilot --frames 600 --display 2`
  - Regression: `grphx --check-model all`, `grphx --check-emote all`

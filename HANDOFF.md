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

### Cloth: `src/anim/bone_cloth_rig.{hpp,cpp}`, `src/anim/bone_cloth.{hpp,cpp}`

Replaced on 2026-12-06 (see below): garments are now **bone cloth**. The first version here was
a proxy of points over the garment's vertices with its own binding; it is gone, together with the
GPU cloth influences it needed.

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
the body region they bind to. The report also lists the cloth points and strands, the points
left in the body and the garment vertices inside the skin.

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
- **Bone cloth** (`anim/bone_cloth_rig.*`, `anim/bone_cloth.*`), replacing the vertex proxy:
  the garment's VRM chains become a cloth (strands sewn where the artist's weights, edges and
  welded seams join them; shear, bending, tethers to the roots; body capsules), simulated with
  XPBD in substeps with a damped drive whose target hangs from an upright body, air drag and
  friction; the bones are then turned to the points, so the mesh keeps the artist's weights and
  its layers (coat and dress) stay together. 88 points for the test coat. A frozen emote moment
  (contact sheets) lets the garment settle for 1.5 s first. Spring bones skip these chains.
  The vertex proxy, its binding and the GPU cloth influences are removed.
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
(6 known problems: moonwalk slides, sitting on air, punch cross leans). The checks' ground test
now ignores vertices no triangle uses: the earlier "skirt 8 cm in the ground" findings were such
vertices. With bone cloth, `--check-model` on the test model reports 25 problems (27 with plain
spring bones): coat seams where the artist weighted each side to its own bone (up to 19 cm, and
one 37 cm edge while running), coat vertices weighted to the leg jiggle bones, the hem 8–9 cm in
the ground in Slide/Sitting, hair-in-collider and the texture budget.

## Still to do, in priority order

1. **Corrective shapes for deep hip and knee bends** on the body and fitted clothing: creases and
   the body through the clothing (250+ vertices on the clothed test model in the puppy pose).
2. **Coat seams with bone cloth** (the twist is now taken between both neighbouring strands,
   which shrank the worst gaps, e.g. the puppy hold from 19 to 12 cm): where a seam's two sides are each weighted 100% to their own
   bone, a small difference in how the neighbouring bones turn opens it (`--check-model`). Fix in
   the weights (blend the seam over both bones), or add finer strands (option 2 below).
3. **A simulation mesh with mesh-to-mesh mapping** (the AAA approach: a clean single-layer sim
   mesh per garment, max-distance and backstop masks, the render mesh following it by barycentric
   coordinates and a normal offset, wrinkle maps) when finer cloth detail than the bone chains is
   wanted.
4. **Coat vertices weighted to the leg jiggle bones** stretch when the coat swings away from the
   leg; remove those weights in the override or `tools/blender_vrm.py`.
5. **More locomotion capture** for motion matching (starts, stops, turns, diagonals) before it
   drives all locomotion; today it only handles sideways and backwards in first person.
6. **Stride matching** is done (measured gait speeds per character, contact curves, stride
   warping); above about 12 m/s the cadence still rises, as a sprint clip would fix.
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
- `BoneClothRig` is built while the CPU mesh is alive (sewing reads the weights and edges, the
  capsules the skin), at the end of `loadSkinnedModel`. `BoneCloth` never reads `model.mesh`.
- Spring chains the cloth covers are skipped by `SpringBones` (`BoneClothRig::covers`).
- Bone cloth drives the garment bones only. The "Clothing and accessories" secondary-motion
  slider no longer scales the coat.
- Do not offset gravity in the cloth's drive and keep the drive weak beyond the root: either
  holds a coat in the body's shape when the body tips over. Across the strands keep the fabric
  soft against compression and bending; a ring of stiff links stands like a tube.
- `AnimationMethods` (in `PlayerTuning`) switches each newer method back to the simpler one it
  replaced: bone cloth to VRM spring bones, inertialization to a crossfade (emotes, jumps,
  landings, slides), foot placement and locking off, body reach to limbs alone, stride warping
  to faster legs with the mannequin's gait speeds. Dev UI "Animation methods" (Advanced / Simple /
  Custom) or `--simple-animation`. A change resets the springs, cloth and inertializer. The
  checks (`--check-model`, `--check-pose`) always use the advanced methods.
- Key commands:
  - Windows build: `cmd /c build\bind-build.private.bat`
  - macOS/Linux build: `cmake --build --preset macos-debug` (or `linux-debug`)
  - Check a pose: `build/windows-release/grphx.exe --check-pose "<emote>" --character <model>`
    (or `build/macos-debug/grphx ...`)
  - Contact sheet: `build/windows-release/grphx.exe --character <model> --emote "<emote>"
    --contact-sheet build\pose.png --display 2`
  - Validation: `build/windows-debug/grphx.exe --validation --autopilot --frames 600 --display 2`
  - Regression: `grphx --check-model all`, `grphx --check-emote all`

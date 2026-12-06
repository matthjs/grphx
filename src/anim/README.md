# Animation (`src/anim`)

This directory turns motion made for the procedural mannequin into a correctly posed character of
any build, loads and fits character models, and provides the command-line checks that judge the
result. It owns model loading, retargeting, emote fitting, skin and garment binding, soft tissue,
spring bones, motion matching and the reports.

Before changing emote data or motion, read `docs/engine/13-making-emotes.md`; before changing a
model or its overrides, read `docs/engine/14-editing-models.md`. `AGENTS.md` has the code style.

## The one rule

The game and the checks must pose a character through the same code. `poseCharacter`
(`character_pose.*`) is that code: `Player::animate`, `model_check` and `pose_check` all call it.
Do not add a second pose path for a check or a special case. Put the special case in the shared
path behind a parameter, so the numbers a check prints describe what the game shows.

## Pipeline

The mannequin is the only animation source. Locomotion is baked onto its 17 bones at startup;
emotes are baked onto the same bones from the manifests. Nothing animates the target skeleton
directly except the retarget.

```
assets/motion/*.glb --bake (mannequin.cpp)--> mannequin clips
                                                   |
                                     sample + blend (Player::animate)
                                                   v
                                           source Pose (mannequin)
                                                   |
                    Retarget::apply -------------  |
                    EmoteFit::apply -------------  |  poseCharacter
                                                   v
assets/{,private}/*.vrm --load--> SkinnedModel -> target Pose
                                                   |
                              SpringBones::update  |
                              computePalette ------+
                                                   v
                                             GPU joints
```

The two halves meet at `poseCharacter`: a mannequin `Pose` and a loaded `SkinnedModel` go in, a
target `Pose` comes out.

## Core types (`animation.hpp`)

- `NodePose` is one node's local translation, rotation and scale. `Pose` is one `NodePose` per
  node in the model.
- `AnimationClip` holds channels keyed by node and path (translation, rotation, scale), sampled
  with `sampleClip`. `speed` is a gait's travel per second in the source, measured before root
  motion is removed. `blendPoses` slerps two poses.
- `PaletteEntry` is `{node, inverseBind}`. `computePalette` returns `global(node) * inverseBind`
  per entry; the vertex shader applies them.
- `SkinnedModel` is the loaded character:
  - `mesh`: CPU vertices and indices. Uploaded once, then cleared.
  - `parents`, `nodeNames`, `order` (parents first), `restPose`, `palette`, `clips`.
  - `rootFix`: scales and offsets the model to stand on y = 0 at the requested height.
  - `images`: texture data. A vertex's `texcoord.z` is `1 + index` until the model is uploaded.
  - `humanBones`: humanoid name (`hips`, `leftUpperArm`, ...) to node index. This is the contract
    retargeting, fitting and every check use. A model without the required bones is rejected.
  - `vrm`: spring chains and colliders, outfit contact nodes and expression binds.
  - `primitives`: where each glTF primitive's vertices are, with an optional explicit
    `skinRegion`; `skinPrimitive` is the body surface chosen by `SkinSurface`.
  - `tissueShapes`: whether the upper and lower soft-tissue size shapes exist.
  - `emoteTweaks`: per-emote `armSpread`, `legSpread` and `contacts` from the override file.
  - `cloth`: the cloth of the garment's bone chains (see Cloth below).
- `SkinnedVertex` (`gfx/mesh.hpp`) carries four joints and weights, facial offsets
  (`blinkPosition`, `relaxedPosition`, `mouthPosition`) and the two tissue shape offsets.

## Frame path

`Player::animate` (`game/player.cpp`) runs, in this order:

1. Sample `d_model` (the mannequin) and blend the gaits by horizontal speed.
2. Overlay motion matching when the character faces the camera and moves sideways or backwards.
3. Switch the emote in or out at full weight (`playEmote`, `blendEmote`).
4. Overlay jump, landing and slide.
5. Add turn lean and gaze.
6. `poseCharacter(...)`.
7. `inertialize`: when the emote in the pose changed, the `Inertializer` decays the difference
   from the last shown pose (see Inertialization below).
8. `plantFeet`: terrain foot placement during locomotion. The emote fitter owns held contacts.
9. `reachForLedge` and `updateLegTissue`.
10. `SecondaryAnimation::advance` simulates the spring bones (hair and soft tissue) and, in
    bone-cloth mode, the garment chains, turning their bones in the pose.
11. `SecondaryAnimation::skin` computes the palette and, in mesh-cloth mode, overwrites the
    cloth-bound entries with the simulated garment.

`SecondaryAnimation` owns the spring, bone-cloth and mesh-cloth state, so `Player::animate`, the
pose check and the model check all simulate the same secondary motion. A diagnostic can advance
the pose without skinning when it samples the rendered mesh less often.

All of it runs on the CPU: a few dozen bones per character cost microseconds, and the GPU only
skins with the palette.

The order inside `poseCharacter` matters:

- `Retarget::apply` builds the target pose starting from the target's rest pose.
- Outfit clearance (`clearOutfit`) runs **here**, before the emote contacts.
- If an emote is playing, `activeContacts` selects the contacts and their faded weights.
  `EmoteFit::apply` applies the character's tweak, kneels the hips for shin contacts, fits the
  legs, separates the arms from the head, then places the hands with `reachWithBody` (a hand may
  rest on a leg).
- The mannequin itself is posed with a null `EmoteFit`. It needs no fitting because the emote was
  authored on it.

### Retargeting (`retarget.*`)

`Retarget::create(mannequin, target)` checks the required humanoid bones once and measures rest
offsets, proportions, facing and hips scale. `apply` copies each source bone's rotation relative
to its rest pose, in model space, onto the matching target bone. This absorbs A versus T poses,
bone orientation, facing and different proportions. Only the hips' own translation offset is
copied, scaled by the ratio of hip heights; root motion stays behind.

On top of the copy:

- Arms are turned by the measured difference between the target's clear hanging angle and the
  source's, so relaxed arms clear a broad torso and hips. The source's backward hang is corrected
  forward, fading out as the arm is raised.
- Large spine and head bends are shared with the next joint instead of hinging at one joint.
- Eyes follow `gazeYaw`.
- `clearOutfit` pushes arms off clothing that declares outfit contact nodes.

## Load path

`loadSkinnedModel` (`animation.cpp`) reads glTF, GLB or VRM with fastgltf, maps humanoid bones,
reads the VRM rig and expressions, applies `ModelOverrides`, then:

1. `fitToHeight`: characters to 1.6 m, the mannequin to 1.8 m.
2. `followOuterLayers`: covered inner garment vertices take the outer layer's skin weights.
3. Choose the skin primitive (`overrides.skinMaterial`, else `SkinSurface`), then
   `followSkinTissue`. Tight clothing (within 3 cm, not moved by garment springs) takes the skin's
   weights whole; loose clothing shares the skin's tissue bones and keeps its own for swing.
   Clothing moved by garment bones (cloth or springs) takes no tissue bones: the thigh's jiggle
   would tug it off its bones and stretch it as it swings away. Then `blendGarmentSeams` smooths
   the garment bones' weights over a narrow band between strands (strands are found by their top
   bone; one spring group often holds a whole skirt), so a row on one strand's bone next to a row
   on its neighbour's doesn't tear open as they swing apart.
4. Build the Upper and Lower size shapes in the final skinning bind space. If covered body
   geometry is absent, use the outfit primitive carrying the tissue weights. With no tissue
   weights, build a small shape where the skin has suitable anatomy around the humanoid joints.
5. Configure leg tissue, fit hair colliders and measure the VRM chains' rest clearance.
6. Build mesh cloth for qualifying skirt chains and bone cloth for the other garment chains.

`EmoteFit` for a character is built in the background load (`requestCharacter` in `app.cpp`),
**before** the CPU mesh is released, because `BodyShape` and `LimbSurface` measure it. A
`CharacterOption` holds the model, retarget and fit; `Player::setAppearance` borrows them. Mesh and
image data are cleared after upload, so the fit must not depend on them afterwards.

`buildMannequin` creates the 17-bone body, bakes locomotion from `locomotion.glb` and
`strafe.glb` (falling back to procedural gaits when they are unavailable), adds the procedural
`Moonwalk`, and calls `bakeEmotes` for `emotes.json`, `emotes.private.json` and every clip of a
`.private.` motion file that no manifest names.

## Emote fitting (`emote_fit.*`, `limb_ik.*`)

`EmoteFit` measures both bodies at construction:

- `BodyShape` stores, per contact target, the bone it runs between, its length and its
  half-thickness to the side and front, in the rest pose.
- `LimbSurface` stores support points of the skin and close clothing around each bone, with their
  real four skinning influences so fingers and toes turn with their own bones.

A contact lands at the same **place on the part**: the same fraction from its start bone to its
end bone, and the same fraction of the part's thickness sideways and frontwards, as on the
mannequin. Two-bone IK (`reachLimb`) bends the limb there. The joint goes on the part's surface,
then moves out by the effector's own surface extent (`LimbSurface::extent`), so a hand's palm
touches the thigh instead of the hand joint sinking into it. Hand contacts on the ground rest the
hand's actual lowest point there, which also evens out hands of different shapes. Ground contacts
use `restOnGround`, which raises the actual lowest surface point (sampled past the joints) to the
ground in six passes. A shin contact first lowers or raises the hips so the knees reach, bending
the spine so the shoulders stay put. `Player::reachForLedge` uses the same IK for ledges.

Before the hands, `separateHeadAndArms` turns an upper arm away from the head when the pose
crowds them, using the head and arm parts from `BodyShape` as a sphere and a capsule. It only acts
on overlap, so ordinary emotes are unchanged. It must run before the hands: turning an arm moves
its hand, and in a floor pose (the head between the hands) that pushed a placed hand into the
ground.

`reachWithBody` is the full-body step: it places the hands, measures how far each hand and foot
fell short of its goal, then moves the hips by the feet's average shortfall and turns the spine
bones so each shoulder moves towards its hand's goal, and places the limbs again (three rounds,
each capped at 10 cm of hips and 10 degrees per spine bone). A build whose arms are too short for
the source pose bends towards the floor instead of leaving its hands in the air. A hand resting
on the ground is re-measured after the arm bends, and `turnToGround` turns it so the fingers stay
out of the floor (a bent elbow pitches the hand).

## Inertialization (`inertializer.*`)

Switching between animations blends nothing: the new pose plays at full weight from its first
frame, and the `Inertializer` adds the difference per node (rotation as a scaled angle-axis, and
translation) between where the old pose would be now and the new pose, and decays it with a
critically damped spring (Holden's exact form, so a long frame cannot overshoot). The offset's
rate starts as the old pose's rate less the new one's; the new one's is measured on the frame
after the switch (`measure`). Emote switches use a 0.12 s half-life; motion matching uses one for
its switches between gait cycles. `Player::emoteSettled` waits for both the emote and the switch,
for the contact sheet.

## Foot placement (`Player::plantFeet`)

Each frame rays find the static ground under each heel (ankle) and ball (toes joint), where the
foot is shown (its lock), relative to the capsule's ground; the foot rests on the higher, so on a
step's edge it stands on the step. The hips drop by the lower foot's offset, each leg reaches its
own ground with two-bone IK (soft near full extension, so the knee doesn't snap straight), and a
planted foot tilts towards the ground's normal, up to about 30 degrees. Offsets and normals are
smoothed, and the whole step fades out in the air, sliding, wall runs and ledge moves.

**Gait measurements** (`Player::measureGaits`, when a character is shown): each gait is played
on the shown character (its own legs, not the mannequin's) and its feet tracked. A foot is planted
where it is low and nearly still in the world, once the body moves at the ground speed; the
ground speed is the planted feet's median speed back, found together with the stance in a few
rounds. That gives each gait's ground speed (used for the phase) and its **contact curves**.

`Player::lockFoot` locks the ball of a planted foot: in the gaits when the contact curve says so
(a running foot's speed swings with the hips over a stance, too much for a threshold), elsewhere
when it is low and slower than 0.7 m/s. It stays where it landed, so stops, turns and a gait
off the ground speed don't slide it. The lock lets go when the foot lifts or would be held more
than 22 cm from the animation. Taking hold and letting go are smoothsteps over time (0.06 s and
0.15 s): an exponential fade starts at full speed and jolts the foot.

**Stride warping** (`Player::warpStride`): beyond the fastest gait, part of the extra speed goes
into longer strides (up to 1.4x) instead of faster legs: the feet reach that much further from
the hips along the travel direction, and the hips drop where a leg would not reach.

**Inertialized switches**: emotes, jumps, landings and slides switch at full weight and the
inertializer smooths them (`Player::switchMotion`). The jump pose waits 0.12 s off the ground
(or a real take-off), so a moment of lost footing running downhill is no jump.

`AnimationMethods` (`src/game/player.hpp`) turns each of these back to the simpler method.

Adding a contact target means adding its name to `kContactTargets` (`emote_manifest.hpp`) and its
next bone to `nextBone` (`emote_fit.cpp`); `BodyShape` measures it from the bone names
automatically. Adding a limb contact means extending `limbChain` and the ground paths in
`limb_ik.cpp`.

## Skin, garments and soft tissue

- `SkinSurface` (`skin_surface.*`) is a spatial index over the chosen body primitive: nearest
  skin triangle, barycentric sample, signed height and normal. Garment weight transfer,
  soft-tissue shapes, fitting and the checks use it. `near()` is the fast grid query.
- `garment_layers.*` does outer-layer weight transfer, skin-tissue transfer, and the
  `--show-bindings` colouring by humanoid region.
- `skin_surface.cpp` chooses the body primitive region-first (how many humanoid regions it
  reaches: head, hands, feet), then by tissue chains and distance. Do not restore a
  soft-tissue-weight-first order: a fitted garment can cover more tissue than the body does.
- `soft_tissue_shape.*` builds smoothed size morphs for Upper and Lower and fits nearby
  garments against the resized surface. A value of 1 uses the authored shape. The shader adds
  the offsets before skinning. Use `--upper-size` and `--lower-size` with `--model-sheet`
  to compare fixed sizes.
- `body_colliders.*` fits capsules to one surface of a point cloud, the innermost skin or the
  outermost clothes. This adds upper-body capsules to hair, which often ships with head
  colliders only.

## Spring bones (`spring_bones.*`, `vrm.*`)

`SpringBones::update` simulates the authored VRM hair and garment chains once a frame, in world
space. It advances a fixed 60 Hz step with a remainder accumulator (four substeps per step) and
slerps the leftover time into the final pose. A frame longer than 0.1 s is a discontinuity and
resets the state. Chain tails follow Verlet integration, are constrained to the ground, pushed
out of sphere and capsule colliders, and limited in bend and speed. Hair tests along the whole
bone; garments test only the tail, as the VRM spec does. `restClearance` records the overlap a
garment was modelled with, so it is only pushed beyond that. Soft-tissue chains use a damped
point mass instead. Call `reset()` on teleport or an appearance change.

## Garment animation

**Simple** uses crossfades and the mannequin's gait speeds. **Experimental** enables
inertialized transitions, terrain foot placement and locking, body reach for emote contacts,
and stride warping. Both default to VRM garment springs.

The Player panel's **Garments** control selects a single method. **Bone cloth** runs the
existing sewn-strand solver on garment chains. **Mesh cloth (test)** adds surface simulation
on detected skirts and long coats on top of the VRM springs, which keep carrying those chains.
Each mode uses the same uploaded mesh. Use `--simple-animation` for the older motion and
`--garments springs`, `bone-cloth` or `mesh-cloth` for captures and CPU garment checks.

- `mesh_cloth.*` detects skirts by several strands mounted to the pelvis or upper legs. It welds
  the garment's rendered surface, pins the waistband, builds stretch and bending links and
  tethers the free particles. The solver starts from the spring-driven garment and uses an
  animation drive and a distance limit in the model's fitted scale. The solver fits pelvis and
  thigh capsules from skin, and shares one capsule contact calculation between particles and
  triangle contacts. An under-layer (a dress under a robe) keeps its animation and is not
  simulated: the simulated outer layer keeps a rest offset from it through a fixed one-way
  contact, so a coat cannot cut through a dress and a dress cannot move around on its own.
- Each cloth-bound render vertex stores its original four influences, including the GPU's
  weight quantization. `computePalette` uses that original blend. `ClothSimulation` overwrites
  the reserved entries with the simulated skinning and displacement after the ordinary
  palette is computed. Mesh, shadow and motion-vector passes consume the same palette.
- `bone_cloth_rig.*` and `bone_cloth.*` use the existing spring chains as sewn strands. The
  solver turns their bones in the pose before skinning. The spring solver skips the chains bone
  cloth drives; mesh cloth keeps them.
- Contact sheets settle a held pose. The CPU pose and model reports use the requested garment method
  while playing each clip. During live jumps and slides, mesh displacement fades toward the
  skinned pose over 0.15 seconds.

See [Magica Cloth 2's movement limits](https://magicasoft.jp/en/mc2_magicacloth_movementlimit/),
[its collision setup](https://magicasoft.jp/en/mc2_collision_setup/),
[Magica Cloth 2's cloth types](https://magicasoft.jp/en/mc2_magicacloth_basic/),
[XPBD](https://matthias-research.github.io/pages/publications/XPBD.pdf),
[Small Steps in Physics Simulation](https://mmacklin.com/smallsteps.pdf), and
[Bridson et al. on cloth collision](https://graphics.stanford.edu/papers/cloth-sig02/).
Continuous collision and untangling are separate problems from the local contact used here.
[Bolt's limitations](https://arxiv.org/html/2504.17614v1#S9.SS1) describe the same distinction for
offline draping.

## Motion matching and checks

- `motion_matching.*` searches the gait cycles and standing every 0.1 s for the frame whose
  features best continue the motion when the character faces the camera: the feet's positions
  and velocities and the path (the velocity now, in 0.25 s and in 0.5 s, from the current travel
  towards the input). Each feature group is divided by its spread over the frames and weighted,
  as in Clavet's and Holden's motion matching. Simple crossfades between matching clips.
  Experimental inertializes those switches. The
  database is small (six cycles and standing, no starts, stops or turns), which is why it only
  drives sideways and backwards movement; more capture is what would let it drive everything.
  [Clavet’s motion-matching talk](https://media.gdcvault.com/gdc2016/Presentations/Clavet_Simon_MotionMatching.pdf) ·
  [Bollo’s inertialization talk](https://www.gdcvault.com/play/1025331/Inertialization)
- `motion_check.*`: `--check-emote`. `checkMotion` judges baked clips for sliding feet, ground and
  body penetration, backwards knees, balance, snaps and loop pops. `suggestContacts` proposes
  manifest contacts from the motion.
- `model_report.*`: `--inspect-model` and `findModels` (name prefix; searches `assets/` and
  `assets/private/`).
- `model_overrides.*`: reads `<model>.json` and its variants.
- `model_check.*`: `--check-model`. Checks weights, hierarchy, expressions and budget, then poses
  every clip and emote through `poseCharacter` with springs, looking for stretched skin, ground
  penetration and hair or cloth sinking into the body.
- `pose_check.*`: `--check-pose`. Poses one character at one emote moment, prints measurements and
  problems, and saves or compares a JSON snapshot.

## Commands

Build from the repository root:

```sh
cmake --preset macos-debug        # or windows-debug / linux-debug
cmake --build --preset macos-debug
```

The executable is `build/<preset>/grphx` (`.exe` on Windows).

```sh
grphx --inspect-model <name>
grphx --check-emote <name|all>
grphx --check-model <name|all>
grphx --check-pose "<emote>" --character <name> [--pose-time <s>] [--pose-save f.json]
                                                [--pose-compare f.json]
grphx --character <name> --model-sheet out.png [--show-bindings] [--display 2]
grphx --character <name> --emote "<emote>" --contact-sheet out.png [--sheet-moments 8]
    [--sheet-angle 90] [--sheet-zoom 2] [--sheet-elevation 60] [--display 2]
```

`--check-emote`, `--check-model`, `--check-pose` and `--inspect-model` need no window and exit 0
when nothing is wrong. Sheets need a display; `--display 2` keeps the test window off the primary
screen. `--character` matches the start of a character name. Models in `assets/private/` are
listed as `<stem> (private)`, so `--character <stem>` still matches them. Every `.vrm`, `.glb`
or `.gltf` in `assets/` or `assets/private/` is a character, plus one per override variant.

Test at least two builds: the mannequin (no fit) and a clothed VRM of a different build (real fit,
springs and garment layers). When one is present in `assets/private/`, use it; do not commit its
name or details, because private assets stay out of the public repository.

Regression loop after a pose, fit or garment change:

```sh
grphx --check-model all
grphx --check-emote all
grphx --validation --autopilot --frames 600 --display 2
```

## Invariants and gotchas

- `poseCharacter` is the only pose path. The game and the checks must agree.
- Outfit clearance runs before emote contacts. Reversing it lets the clearance push a hand off
  the floor after the contact placed it.
- Build `EmoteFit`, `BodyShape`, `LimbSurface` and `SkinSurface` before releasing the CPU mesh.
  The background loader owns this order; do not move the fit to the upload step.
- The mannequin runs with a null fit. Every fitting path must handle that.
- Contact weight fades over 8% of the emote at each end, capped at a quarter of the interval.
  A contact outside its interval must not move the pose.
- `LimbSurface::keepExtremes` must keep the lowest surface point. A stride-based reduction
  dropped it and made limbs float.
- Hair is simulated at 60 Hz, not at render rate; sampling it per frame pumps it. Cloth substeps
  the frame time (capped at 1/20 s).
- `BoneClothRig::build` reads the CPU mesh (sewing and body capsules); it runs while the model
  loads, before `app.cpp` releases the mesh. `BoneCloth` never reads `model.mesh`.
- A spring chain the cloth covers (`BoneClothRig::covers`) is skipped by `SpringBones`; do not
  simulate a garment bone in both.
- The checks use the game's heights (characters 1.6 m, mannequin clips at 1.8 m). Clothing
  penetration is compared against the rest pose, so a garment modelled inside the body is not
  blamed on the animation.
- Names in overrides are exactly what `--inspect-model` prints; mistakes are warnings.
- Follow `AGENTS.md`: East const, `not`/`and`/`or`, 100 columns, Allman braces, the class layout,
  and run `tools/format.sh`/`.bat` and `tools/tidy.sh`/`.bat` before finishing.
- Open problems: hip and knee correctives, and inner layers showing where the mesh cloth crosses
  itself in fast motion.

## Where to look first

| Task | Start |
| --- | --- |
| Pose is wrong in the game and the checks | `character_pose.cpp`, then `retarget.cpp` |
| A hand misses the body on another build | `emote_fit.cpp`, `limb_ik.cpp` |
| Garment sinks into the body | `skin_surface.cpp`, `garment_layers.cpp` |
| Skirt or coat hangs wrong | `mesh_cloth.cpp` |
| Hair or cloth jitters or sinks | `spring_bones.cpp`, `body_colliders.cpp` |
| A hand floats above or sinks into the body | `emote_fit.cpp` (`touch`) |
| Model name or override question | `model_overrides.cpp`, `model_report.cpp`, doc 14 |
| Add or fix an emote | `assets/motion/emotes.json`, doc 13 |
| Add a check | `pose_check.cpp` or `model_check.cpp`, reuse `poseCharacter` |

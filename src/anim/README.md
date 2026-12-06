# Animation (`src/anim`)

This directory turns motion made for the procedural mannequin into a correctly posed character of
any build, loads and fits character models, and provides the command-line checks that judge the
result. It owns model loading, retargeting, emote fitting, skin and garment binding, soft tissue,
spring bones, motion matching and the reports.

Before changing emote data or motion, read `docs/engine/13-making-emotes.md`; before changing a
model or its overrides, read `docs/engine/14-editing-models.md`. `HANDOFF.md` at the repository
root records the work in progress and what to do next. `AGENTS.md` has the code style.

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
  - `cloth`: the simulated proxy loose lower garments follow (see Cloth below).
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
8. `plantFeet`: foot placement on uneven ground.
9. `reachForLedge` and `updateLegTissue`.
10. `SpringBones::update`.
11. `computePalette` into the GPU joint buffer.
12. `ClothSim::update` (with the character's placement and the frame time, for the simulation) and
    `writeJoints`: the proxy matrices are appended after the model's joints, and the mesh's loose
    garment vertices reference them.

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
4. `buildSoftTissueShapes`: upper and lower size morph targets for the body sliders, with clothing
   conformed to the skin and pushed clear of both extreme sizes.
5. `configureLegTissue`, `fitHairColliders`, `addHairArmColliders`, `measureRestClearance`: tune
   the VRM spring chains and record their rest-pose overlap so standing still does not push them
   out.
6. `ClothRig::build`: find the loose lower garment, build its proxy, bind its vertices and cache
   the body capsules and their rest-pose overlap.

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

Each frame a ray finds the static ground under each ankle, relative to the capsule's ground. The
hips drop by the lower foot's offset, each leg reaches its own ground with two-bone IK, and a
planted foot (the animation puts its ankle near the ground) tilts towards the ground's normal,
up to about 30 degrees. Offsets and normals are smoothed, and the whole step fades out in the
air, sliding, wall runs and ledge moves.

`Player::lockFoot` locks a foot the animation holds on the ground (ankle low and slower than
0.7 m/s in the world): it stays where it landed, so stops, turns and a gait slightly off the ground
speed don't slide it. The lock lets go when the foot lifts or would be held more than 22 cm from
the animation, and fades out over about a tenth of a second. A gait played far below the ground
speed (the fast run) never has a still foot, so it isn't locked: that needs stride matching.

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
- `soft_tissue_shape.*` builds the morph targets. The vertex shader adds them in bind space
  before skinning, also for motion vectors and the shadow pass.
  `tissueGrowth(size) = cbrt(size) - 1` maps a volume slider to a length scale.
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

## Cloth (`cloth_sim.*`)

Authored spring chains cannot bend a skirt around a thigh, keep a hem out of the floor or swing
with weight. A `ClothRig`, built at load, adds a coarse simulated layer for the loose lower
garment:

- one proxy point per 3 cm cell over the selected garment vertices, linked along the garment's
  own mesh edges;
- body capsules (fitted to the skin plus the model's own VRM colliders on humanoid bones) keep
  points out of the body;
- each body collider records its rest-pose overlap per point, so a garment modelled against the
  body is not pushed out standing still;
- loose garment vertices are bound to the four nearest proxies along their own sheet, with
  weights that fade to nothing at the fifth, and packed as cloth influences, so the GPU skins
  them with the proxy matrices instead of their clothes bones.

With `dt` zero (`fit`) every point takes its representative vertex's **skinned position** and is
pushed out of the body and the ground, the links keeping their lengths: the authored drape is the
solution whenever nothing touches it. The checks' first step, a cut (`Player::freezeEmote`) and a
jump of any point by more than 0.6 m in a frame start from this fit.

With time passing the garment is simulated with **XPBD** in small substeps (about 1/600 s, one
constraint pass each; Macklin et al. 2016 and "Small Steps" 2019), in the world, so turning,
stopping and jumping swing it:

- the held top (points within 8 cm of freedom of the garment's top, `Proxy::held`) follows the
  body, interpolated across the substeps; `Proxy::freedom` runs from 0 at the waist to 1 at
  0.6 m below it;
- links along the mesh edges keep their rest length (no stretch), links across each point between
  roughly opposite neighbours resist folding (bending), and soft links join each point to the
  nearest point of an overlapping layer (a lining);
- every point hangs from its nearest held point no farther than the garment between them
  (long-range attachments, Kim et al. 2012), so the hem never stretches the coat;
- a drive pulls each point to its skinned place, stiff at the top (900/s^2) and soft at the hem
  (40/s^2), damped at 0.35 of critical relative to the animation's own velocity, and raised by
  the sag gravity would give it there, so the garment rests in its authored shape and only motion
  moves it; the hem may stray at most 25 cm;
- air pushes on each triangle against its motion (quadratic pressure drag), never reversing it;
- body capsules (interpolated across the substeps) and the ground push points out last, with
  friction relative to the body's motion.

What the skin follows (`ClothSim::show`) comes from the simulated points and the rest shape
only, never the animated goal: each point's neighbourhood (the points within 12 cm at rest, on
any layer, with a falloff) is matched to its rest shape. The point sits at the neighbourhood's
centre plus its own rest offset from it, turned by the best-fit rotation from rest to now (Müller
et al.'s robust extraction, warm-started from the last frame, or from the point's bone after a
reset). Each proxy's matrix takes its point from rest, turned about its rest place, to there. So:

- a coat and its lining, millimetres apart but separate sheets, move as one;
- the skin cannot tear where neighbouring points' animated goals disagree: in floor poses the
  coat's spring chains splay up to 20 cm apart, and a skin built from "goal plus displacement"
  inherited that as stretched seams.

`--check-pose` prints the proxy and binding counts, binding error and any proxies left in the
body. The solve costs about 0.9 ms a frame for Fern's coat (867 points) on the CPU, which is the
right place for one character: on the GPU the dispatch and readback cost more than the work.

The skinned goal is what keeps the silhouette: a free sheet with a pinned waist loses the outfit's
authored shape. Do not remove the drive. Keep link rest lengths fixed: taking them from the
animated shape lets the coat stretch with its spring bones.

The upper garment keeps its own weights: a coarse proxy pinned at the shoulders moves worse than
the authored bodice, which follows the arms. Fitted clothing (within 3 cm of the skin) is left to
the skin weight transfer.

## Motion matching and checks

- `motion_matching.*` searches the gait cycles and standing every 0.1 s for the frame whose
  features best continue the motion when the character faces the camera: the feet's positions
  and velocities and the path (the velocity now, in 0.25 s and in 0.5 s, from the current travel
  towards the input). Each feature group is divided by its spread over the frames and weighted,
  as in Clavet's and Holden's motion matching. Switches to another clip are inertialized. The
  database is small (six cycles and standing, no starts, stops or turns), which is why it only
  drives sideways and backwards movement; more capture is what would let it drive everything.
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
  the frame time (capped at 1/20 s); it is held to its skinned goal, so a long frame cannot throw
  it far.
- `ClothSim::update` and `ClothRig::writeJoints` must not read `model.mesh` at runtime: the game
  releases the CPU mesh after upload. `ClothRig` copies each proxy's representative joints,
  weights and bind position while the model loads for exactly this reason. A pin or goal built
  from `model.mesh` silently stops working in the game while the checks (which keep the mesh)
  still pass.
- `ClothRig` appends no joints to `SkinnedModel::palette`: its matrices go after the model's
  joints in the per-frame palette, and its vertex influences hold absolute indices. Any path
  that skins vertices (renderer packing, `model_check`, `pose_check`) must append them and read
  `model.cloth.influence(vertex)`; do not skin a cloth-bound vertex with its original weights.
- Cloth covers the lower garment only. The bodice keeps its own weights; extending the proxy
  above the waist needs a fade at the boundary or the mesh tears where simulation meets skinning.
- The checks use the game's heights (characters 1.6 m, mannequin clips at 1.8 m). Clothing
  penetration is compared against the rest pose, so a garment modelled inside the body is not
  blamed on the animation.
- Names in overrides are exactly what `--inspect-model` prints; mistakes are warnings.
- Follow `AGENTS.md`: East const, `not`/`and`/`or`, 100 columns, Allman braces, the class layout,
  and run `tools/format.sh`/`.bat` and `tools/tidy.sh`/`.bat` before finishing.
- Open problems and the current state of the work are in `HANDOFF.md`: hip and knee correctives,
  residual skirt stretch at the proxy's resolution, and an upper garment that still follows its
  authored weights.

## Where to look first

| Task | Start |
| --- | --- |
| Pose is wrong in the game and the checks | `character_pose.cpp`, then `retarget.cpp` |
| A hand misses the body on another build | `emote_fit.cpp`, `limb_ik.cpp` |
| Garment sinks into the body | `skin_surface.cpp`, `garment_layers.cpp` |
| Skirt or coat hangs wrong | `cloth_sim.cpp` |
| Hair or cloth jitters or sinks | `spring_bones.cpp`, `body_colliders.cpp` |
| A hand floats above or sinks into the body | `emote_fit.cpp` (`touch`) |
| Model name or override question | `model_overrides.cpp`, `model_report.cpp`, doc 14 |
| Add or fix an emote | `assets/motion/emotes.json`, doc 13 |
| Add a check | `pose_check.cpp` or `model_check.cpp`, reuse `poseCharacter` |

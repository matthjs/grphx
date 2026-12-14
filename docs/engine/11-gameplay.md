# 11. Gameplay systems

The non-rendering systems that produce what the renderer draws: the game loop and its timing,
terrain and levels, physics, player movement, and character animation.

## 11.1 Game loop (`app.cpp`)

```
input → Player::update → World::applyWaterForces → Physics::step → Player::animate
      → camera → shader hot-reload check → FrameInput → Renderer::render
```

**Frame pacing.** With vsync, frames are displayed for whole refresh intervals $T$, but CPU
wake-up times jitter. `FramePacer` rounds the step to a multiple of $T$ and carries the rounding
error into the next frame. The camera, fixed-step accumulator and interpolated positions use
this same clock. The correction stays within one refresh interval even if the display runs
faster than its reported rate.

**FPS and frame time** (F1/F2) come from the display's presentation timestamps
(`VK_GOOGLE_display_timing`, where the driver reports them), so they measure shown frames. Without
them they fall back to the render loop's interval.

**Smoothing** (`core/smoothing.hpp`). Easing towards a target uses
$x \leftarrow \operatorname{mix}(x, x^*, 1 - e^{-k\Delta t})$, the exact solution of
$\dot x = k(x^* - x)$ over $\Delta t$, so it is frame-rate independent.

## 11.2 Terrain and levels

A 256² heightmap at 2 m spacing, generated in parallel:

```math
h = h_{\text{tea hill}} + \big(18\cdot\text{fBm}_4(\mathbf{x}/260) + 0.4\cdot\text{fBm}_2(\mathbf{x}/23)\big)\cdot s(\mathbf{x}) + h_{\text{rim}}
```

- **fBm** (fractal Brownian motion): $\sum_i g^i\,\text{noise}(\lambda^i\mathbf{x})$ with
  $\lambda = 2$, $g = 0.5$, over Perlin noise.
- The tea hill is a Gaussian bump with a flat plateau; $s$ lowers nearby hills; the rim encloses
  the map.
- The lake is a bowl with a noisy shoreline. Its water level is below the lowest surrounding
  ground, and the bowl meets the hills with a smooth minimum that rounds the crease.

The same heights feed rendering, physics, grass and water.

**Levels** (`level/`, `world/world.*`, `game/level_menu.*`). Levels are data, not code: each is a
file, `assets/levels/<id>/level.json`, listed in `assets/levels/index.json` (the menu's order and
the start level). A level file holds its environment (procedural terrain settings, ground texture,
grass, the sun's elevation per checkpoint, a cloud layer, haze), its spawn, its rules (a kill
height, kill volumes, the checkpoint from which the ground is out of bounds) and its objects:
boxes, cylinders, fluted columns, surf wedges, glTF models, props built in C++ (`builtin`:
the tea set, the mirror frame, test spheres, the meadow's rocks), checkpoints, mirrors, balls and
named markers. Objects name assets by id; `assets/library.json` maps ids to files. Adding a level
is adding a folder and an index entry, without code. The format and its reasoning are in
`docs/plans/levels-as-data.md`.

One level is loaded at a time, around its own origin. `World::setLevel` reads the file
(`readLevel`) and builds a `LevelRuntime`, which owns everything the level makes: its meshes and
textures (a renderer resource scope) and its physics bodies, all freed when you leave. Primitives
are merged into one mesh per 64 m region and texture set. L opens the menu of levels; picking one
loads it. In dev mode a changed level file reloads while the game runs, as shaders do, keeping
the player where they stand. A level with terrain gives the renderer its grass, lake and mirror
when you arrive (`LevelRuntime::applyScenery`); the arena has neither grass nor water. Falling off
restarts from the last checkpoint reached, facing along the route (the checkpoint's `yaw`).

**Cloudbreak** (`assets/levels/cloudbreak`) is a course in five zones, each built around one move
set and one rendering technique: stepping stones and a ruined wall to run along across a lake
(grass, waves, ripples), a marble hall with pits, wall-run walls, a slatted roof and a tall mirror
(planar reflection, clearcoat, ambient occlusion, velvet banners), a foundry of beams, copper and
brass tiers and a chrome shaft over glowing molten metal (metals, emission), floating sky stairs
with a wall-run chain, and a neon summit with a slide to the finish. Four wall-jump shafts
climb 34 m through the clouds between the stairs and the summit. The bridge, summit and finish
all sit above the cloud tops. The sun sets as you climb: each checkpoint lowers it, eased over a
few seconds (`LevelRuntime::sun`), from afternoon at the lake to sunset at the summit, where the
neon (emissive surfaces, ch. 4) glows. Glowing strips
mark the route: cyan along walls to run on, amber along ledges to catch. Past the hall, landing on
the valley floor counts as falling off. Its jumps reuse the arena's tested distances.

The arena is a course of plain blocks, one colour per move: 0.6 m steps (jumps), 3/5/7 m platform gaps (running and sprinting jumps), a 3 m block
(vault or double jump), an 18 m gap beside a wall (wall run), a shaft climbed by wall jumps, a
15° ramp down (slide), a lane of 1 m boxes, pillars over the void, a two-tier climbing wall
(ledges), two walls (wall run, wall jump across, wall run), and a 10 m slide to the finish. Off
the start platform's right, a harder branch runs over the void: 0.5 m beams, 1 m pillars 3.5 m
apart for standing jumps, a 15 m gap, wall-run walls with a wall jump between them, a 2.6 m shaft
climbed by quick wall jumps, and a leap down. Off its left, a surf course descends along +x:
60° wedge ramps (a steep drop-in, a long ramp across a gap, two ramps offset to either side, a
checkpoint deck, a bend of six ramps turning 54°, a long jump to a final ramp) and a finish deck.
A fall 40 m restarts the course (110 m over the surf course); R respawns at the last gold pad
reached. A running jump covers about 6.5 m, a sprinting one about 10.5 m, a
sprinting double jump about 18 m.

**Golden Hour** (`assets/levels/goldenhour`) is built from photoscanned CC0 models from Poly
Haven (`assets/polyhaven.json`; `tools/fetch_assets.py` downloads them into the git-ignored
`assets/downloaded/`). An ancient sanctuary in ruins: a paved way between broken columns, a
ruined bridge of piers across the lake with a fallen column to run along, a stair collapsed in two
places (crossed on column stumps) and a temple on the hill whose front beams are the finish. The
stonework is built from primitives with photoscanned texture sets (an object's `texture`:
chamfered blocks, fluted columns); trees, shrubs and weeds are cut-out foliage
(`MeshData::masked`, one node of a set each via a model object's `part`), drawn coarser with
distance (`Renderer::setLevelOfDetail`). Craggy mountains ring the horizon
(`TerrainSettings::rimRidges`), and the terrain wears a tiling ground texture instead of the
meadow's grass (the terrain's `ground` and `grass`). Each model file is loaded once, however
often it is placed (`LevelRuntime::loadModels`), with a Jolt mesh shape for collision. Without the
downloads the level still loads, as bare terrain with its lake.

## 11.3 Physics

Jolt Physics, a rigid-body library, with static and moving object layers. Bodies in the lake get
Jolt's buoyancy impulse (Archimedes: upward force = weight of displaced water) plus linear and
angular drag.

## 11.4 Player (`game/player.*`)

A Jolt `CharacterVirtual`: a kinematic capsule (a cylinder with rounded ends, moved by code
rather than forces) for precise control of feel. All parameters are tunable in dev mode.

- **Ground:** speed and direction are smoothed separately, so turning preserves speed; excess
  speed decays slowly.
- **Slide:** gravity projected onto the slope accelerates it with low friction; steering only
  rotates the velocity.
- **Air:** steering never reduces speed.
- **Jump:** stronger gravity while falling, weaker near the apex while held; early release cuts
  the jump; coyote time, jump buffering, double jump.
- **Walls:** wall run (reduced gravity), wall jump, wall slide, found by ray casts.
- **Surf:** on a face between 50° and 68° (too steep to stand on, not yet a wall) the velocity
  keeps everything along the face: the part into it is removed, gravity pulls down it, and the
  input's part across the motion pushes up it, but only up to a small speed along itself (as CS
  air strafing). Holding into the ramp keeps the player on; speed comes from descending. A small
  push into the face and 0.05 s of grace keep the contact from step to step. The ride starts only
  when falling or moving into the face, or already moving along it: brushing a steep face at low
  speed does nothing. A jump off the face is an ordinary jump, up and away from it, followed by a
  short cooldown before a face can catch the player again.
- **Ledges:** in the air, moving towards a wall, a downward ray just past the capsule finds a top
  within the hands' reach, a horizontal ray below it finds the wall's face, and an upward ray
  checks room to stand. A top up to 1.2 m above the feet is vaulted onto; a higher one is hung
  from, feet 92% of the character's overhead reach below the top. Climbing follows a scripted
  path, up and then over, without collision. Shimmying probes a body's width ahead, so it stops
  where the ledge ends. Hands move one at a time to fixed grips; the body swings under the
  holding hand. Two-bone IK puts the hands on the edge over the jump pose, using the shown
  character's own arm lengths and the grips in its skeleton space.

**Camera:** an orbit camera with collision (ray cast); full zoom-in becomes first person. The
field of view widens with speed, and its height follows smoothly, so after a respawn or level
change it descends onto the player instead of rising from where it was.

**Emotes** (`anim/emote_manifest.*`, `game/emote_wheel.*`): holding B opens a wheel of eight
emotes a page (the scroll wheel turns pages). The mouse aims at one (it steers the wheel, not the
camera, while open), and releasing B or clicking plays it; number keys pick one directly, Esc
cancels. The emotes are listed in `assets/motion/emotes.json` (see
[chapter 13](13-emotes-and-models.md) for how to add one). Each is a clip baked onto the mannequin
at startup and blended over the locomotion pose with its own weight, fading in and out; moving,
jumping or sliding ends it. One-shots end, hold their last pose, or continue with another emote.
The talking emote drives the mouth: the VRM "aa" expression opens with a syllable rhythm gated by
slower phrase pauses, and the face relaxes into a slight smile.

The moonwalk is procedural (`moonwalkPose` in `anim/mannequin.cpp`), as the motion library has
none. Each foot spends half the cycle flat, sliding back under the body, and half on its toes;
the heel pops up and drops at the switches. The toe foot's ball stays planted while the body
glides back over it, so with a reach of ±r per foot and a cycle of T seconds the glide is
v = 4r / T. The clip stores v as its speed, and the player moves backwards at it while the emote
plays without turning to face that way.

## 11.5 Animation (`anim/`)

**Skeleton:** a joint hierarchy; global transforms are products of local ones down the tree.
Rotations are quaternions, interpolated with slerp.

**Linear blend skinning:** each vertex has up to 4 joints with weights summing to 1. With
skinning matrices $S_j = G_j B_j^{-1}$ (current global times inverse bind):

```math
\mathbf{p}' = \Big(\sum_{i=1}^4 w_i S_{j_i}\Big)\mathbf{p}
```

The CPU computes the $S_j$; the vertex shader applies them (`skinned.slang`).

**Gaits:** walk, jog and run come from mocap-style clips with root motion. Baking onto the
mannequin keeps each loop's travel per second as the clip's speed $v_i$ and removes the root
motion, so the clip plays in place. All gaits share one phase $\phi \in [0, 1)$. At ground speed
$v$ the two gaits around it blend with $t = (v - v_i)/(v_{i+1} - v_i)$; one cycle covers a stride
$s = \operatorname{mix}(v_i T_i, v_{i+1} T_{i+1}, t)$, so

```math
\Delta\phi = \frac{v\,\Delta t}{s}
```

and a planted foot moves back exactly as fast as the ground passes: no foot sliding. The $v_i$
are measured on the shown character from its planted feet. Below the slowest gait the steps also
shorten, then the gait fades into the idle. In Experimental, stride warping above the fastest gait
lengthens strides up to 1.4 times, $s' = s \cdot \min((v/v_n)^{0.6}, 1.4)$, so the legs do not
cycle ever faster. The source idle stands in a wide ready stance; the bake brings the feet closer
under the body.

**Blending:** gaits by speed, then towards jump and slide poses, slerp per joint. In first person,
moving sideways or backwards switches to motion matching over the gait cycles.

**Pose methods** (`AnimationMethods`, Player panel): **Simple** crossfades between poses.
**Experimental** replaces the crossfades with inertialization (switching at full weight and
decaying the difference with a critically damped spring), lets the hips and spine reach emote
contacts, and adds stride warping. Terrain foot placement and locking (ground raycasts, two-bone
IK, world-space foot pinning) are implemented but off by default; enable them under *Customize
animation methods*.

**Retargeting** (`retarget.cpp`): the procedural mannequin's animations drive any humanoid
character. Each bone copies the source bone's rotation relative to its rest pose, in model space,
which handles different proportions, A- versus T-pose and bone orientations; hip translation
scales with the ratio of hip heights. Relaxed arms are measured once: the smallest sideways angle
at which each target arm hangs clear of its own torso, hips and clothes, then the difference from
the source's relaxed arm is added while the arm hangs and fades as it rises. Source-idle arms
pulled back behind the torso are turned forward by the measured amount.

**Spring bones** (`spring_bones.cpp`): VRM hair and garment chains have tails that follow Verlet
integration and are pushed out of sphere and capsule colliders. A garment modelled overlapping
its colliders keeps that overlap in the rest pose and is only pushed beyond it; legs still push
it aside when they step into it. Garments test only the tail, as the VRM spec does; hair also
tests along the bone, so strands cannot slip between colliders. Hair colliders are fitted to the
upper body over the clothes, and the same rest-pose calibration lets hair lying against the back
stay there. Hair is depenetrated at most 1 m/s, so a fast arm does not snap a strand out in one
step.

**Garment layers** (`anim/garment_layers.cpp`): layers of one mesh often weight to different
spring chains, which then swing independently and pass through each other. At load, a simulated
vertex of an inner layer that lies behind another layer takes the nearest outer vertex's skin
weights: fully within 8 cm, blending back to its own by 15 cm. Garments are animated by the VRM
springs; the bone- and mesh-cloth solvers were removed, and the Garments menu and `--garments`
option remain for a future method but only offer the springs.
[Animation module notes](../../src/anim/README.md#garment-animation)

Clothing over soft tissue the springs move (chest, hips) also takes the skin's weights for those
bones, from the skin triangle under each vertex (barycentric, fully within 6 cm, fading out by
15 cm), so tight clothing jiggles with the body instead of the body passing through it.

**Soft tissue size** (`anim/soft_tissue_shape.cpp`): the Player panel's **Upper** and **Lower**
sliders weigh the size morph by `s - 1`. Morphs follow smoothed tissue weights and use the
weighted outfit surface when covered body geometry is absent; models without tissue weights use
a local skin shape fitted around the humanoid joints. Nearby layers follow the change and are
fitted at the slider endpoints. The shader applies the bind-space offsets in colour, shadows and
motion vectors. Use `--upper-size` and `--lower-size` to reproduce a setting in a sheet.

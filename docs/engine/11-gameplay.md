# 11. Gameplay systems

The non-rendering systems that produce what the renderer draws. Covers the game loop and its
timing, terrain generation, levels, physics, player movement, and character animation.

## 11.1 Game loop (`app.cpp`)

```
input → Player::update → World::applyWaterForces → Physics::step → Player::animate
      → camera → shader hot-reload check → FrameInput → Renderer::render
```

**Frame pacing.** With vsync (waiting for the display's refresh before showing a frame), frames are
displayed for whole refresh intervals $T$, but CPU wake-up times jitter. `FramePacer` rounds
$\Delta t$ to multiples of $T$ and carries the rounding error into the next frame, which removes
judder (uneven motion).

**Smoothing** (`core/smoothing.hpp`). Easing towards a target uses
$x \leftarrow \operatorname{mix}(x, x^*, 1 - e^{-k\Delta t})$, which is frame-rate independent: the
exact solution of $\dot x = k(x^* - x)$ over $\Delta t$.

## 11.2 Terrain (`world/terrain.cpp`)

A 256² heightmap at 2 m spacing, generated in parallel:

```math
h = h_{\text{tea hill}} + \big(18\cdot\text{fBm}_4(\mathbf{x}/260) + 0.4\cdot\text{fBm}_2(\mathbf{x}/23)\big)\cdot s(\mathbf{x}) + h_{\text{rim}}
```

- **fBm** (fractal Brownian motion): $\sum_i g^i\,\text{noise}(\lambda^i\mathbf{x})$ with
  $\lambda = 2$, $g = 0.5$, over Perlin noise (smooth gradient noise).
- The tea hill is a Gaussian bump with a flat plateau; $s$ lowers nearby hills; the rim encloses
  the map.
- The lake is a bowl with a noisy shoreline. The water level is set below the lowest surrounding
  ground (it can't spill), and the bowl is blended into the hills with a smooth minimum (a min that
  rounds the crease where the two surfaces meet).

The same heights feed rendering, physics, grass and water.

**Levels** (`world/level.hpp`, `game/level_menu.*`). L opens a menu of levels: the meadow and a
parkour arena. Both are built at startup in one physics world, the arena 600 m east of the
meadow and high above it, beyond its terrain, so travelling is a teleport, not a reload. Only the current level's
objects are drawn, and the meadow's grass and lake are switched off elsewhere. The arena floats
150 m up with nothing below: falling off the course (40 m down) starts it over. It is a course of
plain blocks, one colour per move: steps 0.6 m higher each (jumps), platforms with 3, 5 and 7 m gaps (running and sprinting
jumps), a block 3 m up (a vault, or a double jump), an 18 m gap beside a wall (wall run), a shaft
between two walls up to a high block (wall jumps), a 15° ramp down (a slide that speeds up
downhill), a lane of 1 m boxes, pillars over the void each 0.6 m higher (running jumps; a
sprinting one overshoots), a two-tier climbing wall (ledges), two walls over the void, the second
across from the end of the first (a wall run, a wall jump across, a second wall run), and a 10 m
slide down to a finish arch. Off the start platform's right a very hard course runs over the
void: beams 0.5 m wide, a sidestep apart; 1 m pillars 3.5 m apart (a running jump overshoots, so
they take standing jumps); a 15 m gap (a sprinting jump covers about 11.5 m, a double jump near
its top about 18); two walls to wall run along with a wall jump between them, then off the end into
a tower's ledge; a shaft 2.6 m wide climbed by quick wall jumps to a ledge 6.5 m up; and a 10 m
leap down to its finish. A fall starts over at the start; respawning on request (R) goes to the
last gold pad (checkpoint) reached, until the level is left. Pillars, a practice wall along a gap and a two-tier climbing wall (ledges) branch
off the start platform. The distances follow from the
movement: a running jump covers about 6.5 m, a sprinting one about 10.5 m, so a platform after
a sprinting jump is long enough to land and slow down.

## 11.3 Physics

Jolt Physics, a rigid-body physics library, with static and moving object layers. Bodies in the lake
get Jolt's buoyancy impulse (Archimedes: upward force = weight of displaced water) plus linear and
angular drag.

## 11.4 Player (`game/player.*`)

A Jolt `CharacterVirtual`: a kinematic capsule (a cylinder with rounded ends, moved by code rather
than by forces), for precise control of feel. All parameters are tunable in dev mode.

- **Ground:** speed and direction are smoothed separately, so turning preserves speed; excess
  speed decays slowly.
- **Slide:** gravity projected onto the slope accelerates the slide, with low friction; steering
  only rotates the velocity.
- **Air:** steering never reduces speed.
- **Jump:** higher gravity when falling, lower near the apex while held, early release cuts the
  jump, coyote time (jumping is still allowed briefly after leaving a ledge), jump
  buffering (a jump pressed just before landing still happens), double jump.
- **Walls:** wall run (reduced gravity), wall jump, wall slide, detected by ray casts (finding where
  a line first hits geometry).
- **Ledges:** in the air, moving towards a wall, a ray cast down just beyond the capsule finds a
  top within the hands' reach, a horizontal one just below it finds the wall's face (the edge
  and the way it faces), and an upward one checks there is room to stand. A top up to 1.2 m above
  the feet is vaulted onto (mantled); a higher one is hung from, with the feet 92% of the shown
  character's overhead reach (shoulder height plus arm length) below the top. Climbing
  moves the capsule along a scripted path, up first and then over the edge, without collision.
  Shimmying probes for the ledge a body's width ahead, so it stops where the ledge ends. The
  hands move hand over hand: each grips a fixed point on the edge until it lags too far behind
  its place, then lifts and moves there in an arc, the leading hand first and never both at once.
  The body moves faster while both hands hold and swings under the holding hand. No clip
  has hands on a ledge, so two-bone IK (inverse kinematics: the elbow placed by the law of
  cosines, bent towards a pole) puts them on the edge over the jump pose. The IK runs on the
  shown character itself, with its own arm lengths and the grips' positions in its skeleton
  space, so a shorter-armed character reaches the same grips without straightening; the elbows
  hang down close to the body and tuck in as the shoulders come over the hands to climb.

**Camera:** an orbit camera (circling the player at a distance) with collision (ray cast); full
zoom-in becomes first person. The field of view (FOV) widens with speed. Its height follows
smoothly, so after a respawn or travelling to a level it starts 12 m above the player and comes
down onto them rather than rising from where it was.

**Emotes** (`anim/emote_manifest.*`, `game/emote_wheel.*`): holding B opens a wheel of 8 emotes
a page (the scroll wheel turns pages); the mouse aims at one (it steers the wheel, not the camera,
while open) and releasing B or clicking plays it; number keys pick one directly, Esc cancels. The
emotes are listed in `assets/motion/emotes.json` (see [chapter 13](13-making-emotes.md) for how to
add one). Each is a clip baked onto the mannequin at startup and blended over the motion-matched
pose with its own weight, fading in and out; moving, jumping or sliding ends it. One-shot emotes
end, hold their last pose, or continue with another emote. The talking emote also drives the
mouth: the VRM's "aa" expression, baked like blink and relaxed as a per-vertex offset, opens with
a syllable rhythm (a cosine with a wobbling phase) gated by slower phrase pauses, and the face
relaxes into a slight smile.

The moonwalk is made procedurally (`moonwalkPose` in `anim/mannequin.cpp`), as the motion
library has none. Each foot spends half the cycle flat, sliding back under the body, and half on
its toes; the heel pops up and drops at the switches. The toe foot's ball stays planted while the
body glides back over it, so relative to the hips it moves forward at the glide speed, and the
flat foot slides back at the same speed relative to the hips (twice that over the ground): with a
reach of ±r per foot and a cycle of T seconds, the glide is v = 4r / T. The clip stores v as its
speed and the player moves backwards at it while the emote plays, without turning to face that
way.

## 11.5 Animation (`anim/`)

**Skeleton:** a joint hierarchy; global transforms are products of local ones down the tree.
Rotations are **quaternions**, interpolated with **slerp** (constant angular velocity).

**Linear blend skinning:** each vertex has up to 4 joints with weights summing to 1. With skinning
matrices $S_j = G_j B_j^{-1}$ (current global transform times the inverse
bind pose, the pose the mesh was modelled in):

```math
\mathbf{p}' = \Big(\sum_{i=1}^4 w_i S_{j_i}\Big)\mathbf{p}
```

The CPU computes the $S_j$; the vertex shader applies them (`skinned.slang`).

**Gaits:** the walk, jog and run come from motion capture-style clips with root motion. When
they are baked onto the mannequin, the travel per second of each loop is kept as the clip's
speed $v_i$ and the root motion itself is removed, so the clip plays in place. All gaits start
at the same foot event and share one phase $\phi \in [0, 1)$. At ground speed $v$ the two gaits
around it are blended with $t = (v - v_i)/(v_{i+1} - v_i)$. One cycle covers a stride
$s = \operatorname{mix}(v_i T_i, v_{i+1} T_{i+1}, t)$ ($T$ the clip duration), so the phase
advances by

```math
\Delta\phi = \frac{v\,\Delta t}{s}
```

and a planted foot moves back exactly as fast as the ground passes: no foot sliding. The $v_i$
are measured on the character shown (its legs differ from the mannequin's), from its planted
feet. Below the slowest gait the steps also shorten, then the blend fades into the idle. Beyond
the fastest, stride warping makes the strides up to 1.4 times longer, $s' = s \cdot
\min((v/v_n)^{0.6}, 1.4)$, so the legs don't cycle ever faster. The source idle stands in a wide,
staggered ready stance; the bake turns each leg at the hip to bring the feet closer under the
body.

**Blending:** the gaits by speed, then towards jump and slide poses; slerp per joint. In first
person, moving sideways or backwards switches to motion matching over the gait cycles.

**Retargeting** (`retarget.cpp`): the procedural mannequin's animations drive any humanoid
(glTF/VRM: 3D model formats; VRM is glTF for avatars) character. Each bone copies the source bone's
rotation relative to its rest pose, in model space. This handles different proportions, rest poses
(A- vs T-pose) and bone orientations; hip translation is scaled by the ratio of hip heights.
Copied rotations don't know the body's build: relaxed arms that clear a broad torso stick out
from a slim one. So each target arm is measured once: the smallest sideways angle at which it
hangs clear of its own torso, hips and clothes. The difference with the source's relaxed arm is
added while the arm hangs, fading out as it is raised. Some motion sets also keep the relaxed
upper arm pulled back behind the torso; the source's idle arm angle measures by how much, and
the whole arm swing is turned forward by that amount, about the torso's sideways axis.

**Spring bones** (`spring_bones.cpp`): VRM hair and garments are chains of bones whose tails
follow Verlet integration and are pushed out of sphere and capsule colliders. Garments are often
modelled overlapping their colliders, which would push them outward even standing still. Each
joint therefore keeps the overlap it has in the rest pose, and is only pushed beyond it. Leg
colliders are the exception: a leg stepping into the garment must still push it aside.
Garments test only the tail, as the VRM spec does; hair also tests along the bone, so strands
can't slip between colliders. Long hair often has only head colliders, so capsules are fitted to the
upper body over the clothes (bust, collar, sleeves) and added to the hair; the same rest-pose
calibration lets hair that was authored lying against the back stay there. A fast arm would push a
strand it sweeps through out within one step, a visible snap; as in a physics engine's
depenetration speed limit, hair is pushed aside at most 1 m/s and the rest follows over the
next steps.

**Garment layers** (`anim/garment_layers.cpp`): a garment modelled in layers, such as a robe over a
dress, often weights each layer to different spring chains. The chains swing on their own, so the
inner layer passes through the outer one when running. At load, each simulated vertex of an inner
layer that lies behind another layer of the same mesh takes the skin weights of the nearest vertex
over it: fully within 8 cm, blending back to its own weights by 15 cm. Covered layers then move as
one, as with the weight transfer clothing tools use. A spatial grid finds the nearest vertex, so
large meshes load quickly. On a long robe over a dress, the time the dress spends in front of the
robe while running fell from about 7% to 1%.

Clothing over soft tissue the spring bones move (chest, hips) also takes the skin's weights for
those bones, from the skin triangle under each garment vertex (barycentric, fully within 6 cm,
fading out by 15 cm). Tight clothing then jiggles with the body instead of the body passing
through it.

**Soft tissue size** (`anim/soft_tissue_shape.cpp`, `anim/skin_surface.cpp`): the Player panel's
upper- and lower-body sliders (0.5× to 3× the model's volume) use morph targets (blend shapes),
as body sliders in games and character creators do; the bones keep only the jiggle. At load, the
skin is found as the primitive that the most tissue chains move. For each kind of tissue the
engine builds two shapes: a fuller one, which swells the skin along its smoothed normals by as
much as the tissue stands out from its outline (where its weights fade), with upper-body tissue
sinking a little under its weight; and a slimmer one, which flattens it towards the outline along
the chain's outward direction, so the surface never folds. Clothing takes the offset of the skin
triangle under each vertex, as outfit tools conform clothes to a body, and is then pushed out
wherever the skin at the fullest or slimmest size would still pass through it. Offsets are linear
in the shape weight, so clear at both ends means clear in between. A slider at size `s` weighs
the shape by `cbrt(s) - 1`: scaling volume by `s` scales lengths by its cube root. The vertex
shader adds the shapes in bind space before skinning, also for the previous frame (motion
vectors) and the shadow pass.

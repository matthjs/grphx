# 11. Gameplay systems

The non-rendering systems that produce what the renderer draws. Covers the game loop and its
timing, terrain generation, physics, player movement, and character animation.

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

**Camera:** an orbit camera (circling the player at a distance) with collision (ray cast); full
zoom-in becomes first person. The field of view (FOV) widens with speed.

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

and a planted foot moves back exactly as fast as the ground passes: no foot sliding. Below the
slowest gait the steps also shorten, then the blend fades into the idle. The source idle stands in a wide,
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

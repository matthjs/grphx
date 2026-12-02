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

**Blending:** idle/walk/run by speed, then towards jump and slide poses; slerp per joint.

**Retargeting** (`retarget.cpp`): the procedural mannequin's animations drive any humanoid
(glTF/VRM: 3D model formats; VRM is glTF for avatars) character. Each bone copies the source bone's
rotation relative to its rest pose, in model space. This handles different proportions, rest poses
(A- vs T-pose) and bone orientations; hip translation is scaled by the ratio of hip heights.

# 1. Overview

Each frame the CPU updates the game (input, movement, physics, animation), then records a list of
GPU commands that build the image in **passes**. A pass is one step of the frame: GPU work that
reads some images and writes others, such as the shadow pass rendering the shadow map. This chapter
covers three things: the GPU pipeline those passes run on, the passes themselves, and how the code
is organised around them.

## 1.1 The GPU pipeline

A GPU offers a few fixed **pipelines**: chains of stages that work is pushed through. Some stages
run your **shaders**, small programs that the GPU runs in parallel on every vertex, pixel or thread.
The rest are fixed hardware you only configure. In Vulkan, a *pipeline object* bundles the shaders
with that configuration (ch. 3). There are three kinds: graphics, compute and ray tracing.

### Graphics pipeline

Turns triangles into pixels. Solid boxes are used by grphx; dashed boxes are not (yet).

```mermaid
flowchart TB
    CMD["Draw command<br/>direct or indirect"] --> IA
    CMD -.-> TASK
    IA["Input assembly<br/>(index buffer)"] --> VS["Vertex shader"]
    VS -.-> TESS["Tessellation<br/>control → tessellator → evaluation"]
    TESS -.-> GS["Geometry shader"]
    VS --> PA
    GS -.-> PA
    TASK["Task shader"] -.-> MESH["Mesh shader"]
    MESH -.-> PA
    PA["Primitive assembly, clipping,<br/>perspective divide, viewport"] --> RAST
    RAST["Rasterisation<br/>(MSAA, variable rate shading)"] --> EZ["Early depth test"]
    EZ --> FS["Fragment shader"]
    FS --> LZ["Late depth test"]
    LZ --> BLEND["Blending → render targets"]

    classDef unused stroke-dasharray: 5 5,color:#888
    class TASK,MESH,TESS,GS unused
```

**Stages used by grphx**, in order:

1. **Draw command.** `vkCmdDraw*` says how many vertices or *instances* (copies of a mesh) to draw.
   In an *indirect* draw the GPU reads these counts from a buffer, so a compute shader can decide
   what is drawn (grass, ch. 7).
2. **Input assembly.** Groups vertices into triangles via the index buffer. grphx binds nothing
   else: the vertex shader *pulls* its vertex data through a buffer pointer (ch. 3).
3. **Vertex shader.** Runs per vertex; outputs its position in *clip space* (camera-relative, before
   the perspective divide, ch. 2).
4. **Clipping and viewport** (fixed). Cuts triangles to the view frustum (the pyramid the camera
   sees), divides by $w$, maps to pixels, and skips triangles facing away (*back-face culling*).
5. **Rasterisation** (fixed). Finds the pixels each triangle covers and interpolates the vertex
   outputs across them. Each covered pixel yields a *fragment*.
6. **Early depth test** (fixed). The depth buffer holds the nearest surface per pixel; fragments
   behind it are dropped before shading (reverse-Z, ch. 2).
7. **Fragment shader.** Computes the fragment's colour, possibly into several *render targets*
   (images being drawn into) at once. The scene pass writes four.
8. **Blending and output** (fixed). Combines the new colour with the stored one and writes it.
   grphx doesn't use hardware blending; water composites itself in its shader (ch. 8). Targets are
   bound per pass with *dynamic rendering* (ch. 3).

**Not used (yet).** Optional features must be checked at startup and need a fallback that works on
MoltenVK (Vulkan on macOS, via Metal).

- **Task and mesh shaders**: the modern replacement for steps 2–3. Task shaders cull clusters of
  ~64–128 triangles (*meshlets*); mesh shaders emit triangles directly. On the roadmap.
- **Tessellation** (subdividing patches into triangles on the GPU) and **geometry shaders**
  (emitting new primitives per triangle): legacy, superseded by mesh shaders.
- **MSAA** (multisample anti-aliasing: coverage tested at several points per pixel) and
  **variable rate shading** (one shader run for a block of pixels where detail matters less).

### Compute and ray tracing

- **Compute** (used heavily): one shader stage and no fixed hardware. Threads run in *workgroups*
  (e.g. 8 × 8 threads sharing fast on-chip memory) and read and write buffers and images freely.
  grphx uses it for the sky, clouds, grass culling, waves, AO, exposure and bloom.
- **Ray tracing** (not yet, roadmap): rays are traced against an *acceleration structure*, a
  GPU-built tree over the scene's triangles. The full pipeline (`VK_KHR_ray_tracing_pipeline`) runs
  separate shaders on hit and miss; *ray queries* (`VK_KHR_ray_query`) allow the same test from any
  shader, a likely first step for ray-traced shadows or AO.

### Around the pipelines

Used (ch. 3):

- **Render graph**: passes declare what they read and write; the graph derives every barrier and
  layout transition, culls unused passes, and lets frame-local images that are never alive
  together share memory.
- **Barriers** order passes: "finish writing this image before the next pass reads it".
- **Timeline semaphores**: counters the GPU raises per submission, which other queues and the CPU
  wait on.
- **Async compute**: the sky, clouds and grass culling can run on a second queue beside the shadow
  pass. On by default only on GPUs with a compute-only queue (it measured slower on Apple's).
- **Bindless descriptors**: every texture handle in one global table, indexed by shaders; nothing
  is rebound per draw.
- **MetalFX** temporal and spatial upscaling on macOS, through Metal objects exported from
  MoltenVK (`VK_EXT_metal_objects`). It and DLSS (Windows and Linux, opt-in) render below the
  window's resolution and reconstruct from earlier frames, from the same inputs as TAA:
  *motion vectors* (per-pixel movement since the last frame) and a sub-pixel camera *jitter*.
- **Device-generated commands**: the GPU writing whole command sequences, not only draw counts.

## 1.2 The passes

`Renderer::render` declares these passes to the render graph, which records them in this order
(ch. 3). *Async* passes may run on the compute queue.

| Pass | Kind | Purpose |
| --- | --- | --- |
| Atmosphere LUTs, Clouds, Environment | compute, async | The sky's lookup tables, the clouds, the sky as a light source (ch. 5) |
| Shadows | graphics, depth only | Depth from the sun's view (ch. 6) |
| Grass culling | compute, async | Selects the visible grass blades and writes an indirect draw (ch. 7) |
| Mirror reflection, Water reflection (+ mips) | graphics | The scene from mirrored cameras (ch. 8) |
| Scene | graphics | Sky, meshes, characters and grass, lit by the sun; writes 4 targets and motion vectors (ch. 4, 12) |
| Ambient occlusion | compute | How much sky each pixel sees (ch. 6) |
| Indirect light | compute | Adds sky light, attenuated by occlusion (ch. 6) |
| Waves, Scene copy, Water | compute, copy, graphics | Wave simulation, then the lake surface (ch. 8) |
| TAA, DLSS or MetalFX | compute | Anti-aliasing: blends the jittered frame into its history, or DLSS / MetalFX upscales it to the window (ch. 12) |
| Exposure, Bloom | compute | Meters brightness and adds glow (ch. 9) |
| Present + UI | graphics | Tonemaps into the window's image; draws the UI (ch. 9) |

Passes that don't apply to a frame (no lake in view, shadows off, Retro shading) aren't declared.

Shading is a **hybrid**. *Forward* rendering lights each object completely while drawing it.
*Deferred* rendering first stores surface properties per pixel, then computes lighting in a later
pass. The scene pass shades sunlight directly, as in forward rendering. It also stores the inputs
for sky light in extra render targets, which the AO and indirect-light passes use once ambient
occlusion (AO) is known, as in deferred rendering.

Light is in **physical units** (the sun is ~128 000 lux), so the image needs a virtual camera
exposure at the end, then **tonemapping**: compressing unbounded brightness into the display's
range (ch. 9).

## 1.3 Code: what calls what

```
main()                                  main.cpp: start; command_line.cpp parses options
└─ run(options)                         app.cpp: SDL and the window, then a Session
   └─ Session.run()                      game_loop.cpp: paced frames, fixed updates
      ├─ Context, Renderer, DevUI        Vulkan device; GPU resources and shaders; ImGui
      ├─ Physics, World, Player, PlayerCamera
      └─ per frame (the phases are in session.cpp):
         ├─ FramePacer.step             smooth the frame time dt
         ├─ processInput()              SDL events → PlayerCamera.look/zoom, key toggles
         ├─ update(dt)                  Player.update (Jolt character), World.applyWaterForces,
         │                              Physics.step(dt)
         ├─ Player.animate, PlayerCamera.update, DevUI.build
         ├─ World.collectDraws → FrameInput (camera, settings, draws, joints)
         └─ Renderer.render(frameInput)
         ├─ RenderGraph.beginFrame      wait for the GPU to finish frame N−2
         ├─ readExposure, acquire a swapchain image
         ├─ updateSceneData             camera, sun, cascades → SceneData buffer
         ├─ declareFrame                import resources; addSkyPasses, addGeometryPasses, ...
         ├─ RenderGraph.execute         barriers, recordSky..., submissions per queue
         └─ present
```

The game knows nothing about Vulkan, and the renderer knows nothing about the game. They meet in
`FrameInput`, which the game fills each frame. At startup, `World` uploads its meshes through
`Renderer::uploadMesh`, and `Session` passes the world's grass field and lake to the renderer.

```
src/
  main.cpp, app.cpp   entry point and game loop (above)
  core/               logging, paths, parallelFor, smoothing
  gfx/                the renderer: everything Vulkan
  physics/            Jolt wrapper
  level/              levels as data: file format, asset library, the loaded level
  world/              the current level and the ball gun, terrain, meshes, glTF models
  scene/              camera maths, projection
  game/               player and player camera
  anim/               skinned models, animation, retargeting
  dev/                dev mode UI (F1)
shaders/              Slang shaders, hot-reloaded
```

| Class | Role |
| --- | --- |
| `Renderer` (`gfx/renderer.cpp`) | Records all passes; owns GPU images, buffers and pipelines |
| `Context` | Vulkan instance, device and queue; creates buffers and images |
| `Swapchain` | The window's presentable images |
| `Bindless` | Global texture table and the one pipeline layout (ch. 3) |
| `RenderGraph` | Orders, synchronises and records the declared passes; async compute (ch. 3) |
| `TransientMemory` | Places frame-local images so those never alive together share memory (ch. 3) |
| `ShaderCompiler` | Slang → SPIR-V at runtime, cached on disk; watches files for hot reload |
| `texture_compression.cpp` | BC7 mip chains for textures, cached on disk (ch. 2) |
| `vertex_packing.cpp` | Packs character vertices to 48 bytes for the GPU (ch. 2) |
| `pipelines.cpp` | Builds graphics and compute pipeline objects from a small description |
| `WaveSimulation` | FFT ocean simulation, recorded by the water pass (ch. 8) |
| `World` | Builds terrain, lake and props: meshes plus physics bodies |
| `Physics` | Owns the Jolt world; `step(dt)` advances it |
| `Player`, `PlayerCamera` | Character movement and animation; the follow camera |

**Dev mode (F1)** exposes most parameters in this guide as sliders, plus per-pass GPU timings.
Shaders reload on save.

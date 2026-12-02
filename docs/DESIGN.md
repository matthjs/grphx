# grphx design

## The game
- **Concept:** fast, flowing third-person movement across a dreamlike grassy meadow. Rolling green hills, a big bright sky, wind through the grass. Calm atmosphere, exhilarating speed.
- **World:** one large, finite area of rolling hills.
- **Gameplay:** free roam. Run, jump, and slide downhill to build momentum. Extra moves (glide, dash, ...) later.
- **Camera:** third-person, with a first-person toggle.
- **Style:** stylized / anime-like to start, built so the look is easy to experiment with.
- **Character:** a capsule first, a model with animations later.

### Design pillars
1. Movement feels great.
2. The world is beautiful: grass, sky and light are the stars.
3. Keep it small: a simple world, done well.

## Dev mode (F1)
Live sliders for rendering and gameplay values, Slang shader hot-reload, shading style switching, debug views, a free camera, frame timings, Tracy profiling and (later) saveable presets.

## Tech stack
- C++23 (headers, no modules for now)
- Vulkan 1.4: dynamic rendering, synchronization2, timeline semaphores, buffer device address
- Slang shaders, compiled at runtime (hot reload)
- SDL3 (window, input, gamepad, audio)
- GLM, VMA, vk-bootstrap, Dear ImGui, Tracy, stb
- Later: fastgltf, Jolt, EnTT, KTX2/Basis Universal
- CMake presets + Ninja + FetchContent; clang-format, clang-tidy, clangd

## Renderer architecture
- **Bindless:** all textures, samplers and storage images in one descriptor set, accessed by index.
- **GPU pointers:** buffers are accessed through buffer device addresses; no vertex buffer bindings ("vertex pulling").
- **One pipeline layout** for everything: the bindless set plus 128 bytes of push constants.
- **HDR → present:** the scene renders to an HDR target, then a final pass tonemaps it into the swapchain.
- **Reverse-Z** with an infinite far plane, for precision across a large open world.
- **Anti-aliasing and upscaling:** a jittered camera, motion vectors and a render resolution separate from the window's; our own TAA (k-DOP history clipping) everywhere, NVIDIA DLSS (opt-in build) on RTX GPUs, MetalFX later (`docs/engine/12-anti-aliasing.md`).
- **Render graph:** passes declare what they read and write; barriers, layout transitions, async compute and memory sharing between frame-local images follow from that (`gfx/render_graph.*`). GPU-driven rendering for grass.
- **Optional advanced features** (ray tracing, mesh shaders) behind capability checks, with fallbacks on platforms without them (e.g. macOS via MoltenVK).

## Platforms
- Windows (primary development, native MSVC build)
- macOS via MoltenVK
- Linux

## Roadmap
0. Setup
1. Foundation: window, Vulkan 1.4, Slang, ImGui, bindless, dev mode foundation, CI
2. Blockout: noise hills, lighting, sky and fog, free camera
3. Movement: capsule player, run/jump/slide, third- and first-person camera
4. Grass: GPU-driven, wind, LOD; render graph
5. Sky & light: atmosphere, sun, shadows, clouds
6. Character: model and animation
7. Polish: grass interaction, particles, post-processing, audio
8. Extras: DLSS/FSR, ray tracing, macOS tuning

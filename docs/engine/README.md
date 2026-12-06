# How the grphx engine works

How the engine renders a frame, and the maths behind each technique. Assumes linear algebra,
calculus and some probability; graphics concepts are introduced as needed.

| # | Chapter | Covers |
| --- | --- | --- |
| 1 | [Overview](01-overview.md) | The GPU pipeline (used and not yet), the passes, what calls what |
| 2 | [From a triangle to a pixel](02-triangle-to-pixel.md) | Meshes, transforms, projection, depth, shaders, culling |
| 3 | [Vulkan](03-vulkan.md) | The API: devices, memory, pipelines, descriptors, commands, synchronisation |
| 4 | [Light and surfaces](04-light-and-surfaces.md) | Rendering equation, BRDFs, PBR |
| 5 | [Sky, clouds and sky light](05-sky-and-clouds.md) | Atmospheric scattering, fog, volumetric clouds, image-based lighting |
| 6 | [Shadows and occlusion](06-shadows-and-occlusion.md) | Cascaded shadow maps, screen-space AO |
| 7 | [Grass](07-grass.md) | GPU-driven procedural geometry |
| 8 | [Water and reflections](08-water-and-reflections.md) | Planar reflections, FFT waves, ripples, water shading |
| 9 | [From light to screen](09-light-to-screen.md) | Exposure, bloom, tonemapping |
| 10 | [Rendering modes](10-rendering-modes.md) | Shading styles, debug views |
| 11 | [Gameplay systems](11-gameplay.md) | Game loop, terrain, physics, movement, animation |
| 12 | [Anti-aliasing and upscaling](12-anti-aliasing.md) | Jitter, motion vectors, render size, TAA with k-DOP clipping, DLSS and MetalFX |
| 13 | [Making emotes](13-making-emotes.md) | Emote manifest, motion sources, contact sheets, motion checks |
| 14 | [Editing models](14-editing-models.md) | Model report, model sheets, override files and variants, Blender editing |

Also: [glossary](glossary.md), [reference](reference.md) (constants, resources, shader list, how to
extend, sources).

Each section gives the problem, the idea, the maths, and where it lives in the code. Shorthand
used throughout: $\operatorname{mix}(a, b, t) = a + t(b - a)$ (`lerp` in shaders),
$\operatorname{saturate}(x)$ = clamp to $[0, 1]$.

# Reference

Exact details for working on the engine: conventions, resources, pass order, shaders, constants,
how to add things, and the sources of every technique. For explanations, see the
[chapters](README.md).

## Conventions

| Topic | Convention |
| --- | --- |
| Units | Metres, seconds, radians (degrees only in UI settings). The atmosphere code uses kilometres. |
| Axes | Right-handed, +Y up. Yaw 0 looks down −Z. Sun azimuth is measured from −Z towards +X. |
| Matrices | Column-major, column vectors: $p_{clip} = P\,V\,M\,p$ (GLM, and `mul(M, v)` in Slang). |
| Clip space | Vulkan: +y points down, depth in [0, 1]. The projection flips y. |
| Depth | Reverse-Z, infinite far plane: depth = near / distance. Clear to 0, compare `GREATER_OR_EQUAL`. Shadow maps use ordinary depth (`LESS_OR_EQUAL`, 0 nearest the sun). |
| Light | Physical: sun ~128 000 lux, pre-exposed. Lambert's $1/\pi$ is folded into the light, so specular terms carry a factor $\pi$. |
| Colour | Linear Rec.709 everywhere; sRGB only when writing the swapchain. |
| Roughness | Perceptual $r$ in vertices and settings; $\alpha = r^2$ in formulas. |

## Code map

| Path | Contents |
| --- | --- |
| `src/main.cpp` | Entry point: hands the command line to `app/command_line.*` |
| `src/app/command_line.*` | Command-line options → `CommandLine` (the game's `AppOptions`, or a check that needs no window) |
| `src/app/app.*` | SDL init and the window; creates the `Session` |
| `src/app/session.*` | One run of the game: renderer, world, player, character loading, the loop's phases |
| `src/core/game_loop.*` | The game loop: frame pacing, fixed-step updates, input/update/render phases |
| `src/core/` | `log.hpp`, `paths.*` (incl. the per-user cache folder), `parallel.hpp` (`parallelFor`), `smoothing.hpp`, `cache.*` (files kept between runs), `hash.*` (FNV-1a cache keys) |
| `src/gfx/context.*` | Vulkan instance/device/queue, VMA, `Buffer`/`Image` creation, `imageBarrier`, `memoryBarrier` |
| `src/gfx/swapchain.*` | Presentation images |
| `src/gfx/bindless.*` | Global descriptor set and the single pipeline layout |
| `src/gfx/shader_compiler.*` | Slang → SPIR-V on up to four threads, SPIR-V disk cache, change detection |
| `src/gfx/pipelines.*` | `createGraphicsPipeline` (dynamic rendering), `createComputePipeline` |
| `src/gfx/renderer.*` | Every pass, render target and per-frame resource; `SceneData` and all `...Push` structs |
| `src/gfx/render_graph.*` | `RenderGraph`: pass declarations, culling, barriers, async compute, timestamps |
| `src/gfx/transient_memory.*` | `TransientMemory`: frame-local images placed to share memory |
| `src/gfx/render_settings.hpp` | `RenderSettings`: everything the dev mode tweaks; `ShadingStyle`, `DebugView`, `Tonemapper`, `AoMethod`, `ShadowDepth` |
| `src/gfx/mesh.hpp` | `Vertex`, `SkinnedVertex`, `MeshData`, `DrawItem` |
| `src/gfx/texture_compression.*` | BC7 encoding of textures, colour and data (linear-light mip chain), cached on disk |
| `src/gfx/vertex_packing.*` | `packSkinnedVertices`: 48-byte character vertices and sparse expression offsets for the GPU |
| `src/gfx/wave_simulation.*` | Lake FFT and ripple simulation (CPU planning, GPU recording) |
| `src/gfx/cloud_noise.*` | Tileable 3D Worley noise for clouds |
| `src/physics/` | Jolt wrapper, object layers, ray casts |
| `src/world/` | `Terrain`, `World`, `MeshBuilder`, `PerlinNoise` |
| `src/scene/` | `infiniteReverseZ`, `FlyCamera` |
| `src/game/` | `Player`, `PlayerCamera` |
| `src/anim/` | `SkinnedModel` loading (fastgltf), clip sampling, blending, palette, `Retarget`, mannequin |
| `src/dev/` | `DevUI` (ImGui) |

## Pass order

The render graph passes in declaration order (`addSkyPasses`, `addGeometryPasses`,
`addLightingPasses`, `addOutputPasses`); the dev mode shows each one's GPU time.

| Pass | Kind | Shaders | Function |
| --- | --- | --- | --- |
| Atmosphere LUTs | compute, async | `sky_luts` | `recordAtmosphere` |
| Clouds | compute, async | `clouds` | `recordClouds` |
| BRDF LUT (after a shader reload) | compute, async | `environment` (`brdfLutMain`) | `recordBrdfLut` |
| Environment | compute, async | `environment` | `recordEnvironment` |
| Shadows | graphics | `mesh`, `skinned` (`shadowVertexMain`) | `recordShadowPass` |
| Grass culling | compute, async | `grass` (`cullMain`) | `recordGrassCulling` |
| Mirror reflection, Water reflection | graphics | `sky`, `mesh`, `skinned`, `grass` | `recordReflection` |
| Water reflection mips | copy | (blits) | `generateMips` |
| Scene | graphics | `sky`, `mesh`, `skinned`, `grass` | `recordScenePass`, `recordDraws`, `recordGrass` |
| Ambient occlusion | compute | `ambient_occlusion` | `recordAmbientOcclusion` |
| Indirect light | compute | `indirect` | `recordIndirect` |
| Waves | compute | `waves` | `WaveSimulation::record` |
| Scene copy | copy | | `recordSceneCopy` |
| Water | graphics | `water` | `recordWater` |
| TAA | compute | `taa` | `recordTaa` |
| DLSS (instead of TAA) | compute (NGX) | | `recordDlss`, `Dlss::evaluate` |
| MetalFX motion (temporal) | copy | (blit) | `recordMetalFxMotion` |
| MetalFX (instead of TAA) | external (MetalFX) | | `MetalFx::schedule`, `ExternalSubmission` |
| Exposure | compute | `exposure` | `recordExposure` |
| Bloom | compute | `bloom` | `recordBloom` |
| Present + UI | graphics | `present` | `recordPresentPass` |
| Screenshot (on request), CPU readback, Present | copy, none | | `recordCapture` |

Retro shading skips shadows, AO, reflections, exposure and bloom.

## Render targets and GPU resources

| Resource | Format / size | Contents |
| --- | --- | --- |
| HDR colour | RGBA16F, screen | Sunlight + fog; alpha: packed normal for bounce light |
| Indirect diffuse | RGBA16F, screen | Diffuse sky light; a: $\mathbf{n}\cdot\mathbf{v}$ |
| Indirect specular | RGBA16F, screen | Sky reflection; a: roughness |
| Indirect reflectance | RGBA16F, screen | Diffuse reflectance, for bounce light |
| Depth | D32F, screen | Reverse-Z |
| AO | RGBA16F, ½ screen | rgb: bounce light, a: visibility |
| Clouds | ½ screen | rgb: cloud light, a: transmittance |
| Shadow map | D32F (or D16), 5 layers × 2048² | One layer per cascade, then the characters' map |
| Transmittance LUT | 256 × 64 | Atmosphere |
| Sky-view LUT | 192 × 108 | Atmosphere |
| Cloud shadow | 512², 6 km around the camera | Sunlight through the clouds |
| Environment | 128² octahedral, 6 mips | Sky + clouds + ground; mip $m$ = roughness $m/5$ |
| Sky irradiance | 9 × 1 | SH coefficients |
| BRDF LUT | 64² | Split-sum $A$, $B$; sheen albedo |
| Bloom | ½ screen, 6 mips | Blur chain |
| Water reflection | ½ screen, 7 mips | Planar reflection, blurred mips |
| Mirror reflection | up to 1024 × 1536 | Planar reflection, sized to the mirror's screen area |
| Wave textures | 3 cascades × 256², 9 mips | Displacement, derivatives, moments + foam |
| Ripples | 3 layers × 256² over 32 m | Two past states and the newest |

Frames in flight: 2. Per frame slot: command pool, `SceneData` (+ mirrored copies for the mirror
and water), joint palette (up to 4096 matrices), grass blade list and indirect commands, exposure
readback.

## Shaders

| Module | Entry points | Purpose |
| --- | --- | --- |
| `common.slang` | – | Bindless arrays, `SceneData`, vertex layouts, fullscreen triangle, AO upsampling |
| `atmosphere.slang` | – | Medium, phase functions, LUT mappings, `skyLuminance`, `sunLight`, `sunDisk` |
| `sky_luts.slang` | `transmittanceMain`, `skyViewMain` | Atmosphere lookup tables |
| `clouds.slang` | `computeMain`, `shadowMain`, `environmentMain` | Clouds on screen, cloud shadows, clouds for the environment map |
| `environment_map.slang` | – | Octahedral mapping, SH basis |
| `environment.slang` | `captureMain`, `prefilterMain`, `irradianceMain`, `brdfLutMain` | Image-based lighting |
| `sampling.slang` | – | Hammersley points, GGX importance sampling |
| `shading.slang` | – | Shading models (Soft, Toon, Lambert, PBR), EON, sheen, clearcoat |
| `shadows.slang` | – | Cascade selection, PCF, cloud shadow lookup |
| `lighting.slang` | – | `shadeSurface`, `SceneOutput`, sky light, fog, specular AA, furnace test |
| `meadow.slang` | – | Meadow colour field, wind |
| `retro.slang` | – | Retro fixed-function lighting, fog, sky |
| `sky.slang` | `vertexMain`, `fragmentMain` | Sky, sun and clouds on screen |
| `mesh.slang` | `vertexMain`, `fragmentMain`, `shadowVertexMain` | Static meshes, terrain, mirror glass |
| `skinned.slang` | `vertexMain`, `fragmentMain`, `shadowVertexMain` | Animated characters |
| `grass.slang` | `cullMain`, `vertexMain`, `fragmentMain` | Grass |
| `ambient_occlusion.slang` | `ssaoMain`, `bitmaskMain` | Ambient occlusion and bounce light |
| `indirect.slang` | `computeMain` | Adds sky light with occlusion |
| `waves.slang` | `initialMain`, `spectrumMain`, `fftMain`, `assembleMain`, `rippleMain` | Wave simulation |
| `water.slang` | `vertexMain`, `fragmentMain`, `underwaterVertex`, `underwaterFragment` | Water surface, under water |
| `exposure.slang` | `computeMain` | Metering and adaptation |
| `bloom.slang` | `downsampleMain`, `upsampleMain` | Bloom chain |
| `present.slang` | `vertexMain`, `fragmentMain` | Tonemapping, grading, sRGB, retro 16-bit output |

Compute shaders use 8 × 8 thread groups unless they need otherwise (exposure 16 × 16, grass culling
64, FFT 128 per row, SH 64).

## Constants worth knowing

| Constant | Value | Where |
| --- | --- | --- |
| Near plane | 0.05 m | `CameraView::nearPlane` |
| Shadow cascades / resolution / range | 4 / 2048² / 160 m, split blend λ = 0.8 | `computeCascades` |
| Shadow bias | constant 1.5, slope 2.0; normal offset 1.5 texels | `buildPipelines`, `shadows.slang` |
| Atmosphere | ground 6360 km, top 6460 km, meadow 0.3 km; scale heights 8 km / 1.2 km | `atmosphere.slang` |
| Sky raymarch steps | transmittance 40, sky view 32 | `sky_luts.slang` |
| Clouds | 64 steps on screen, 32 environment, 8 shadow; light march 4 × 220 m; extinction 0.012/m | `clouds.slang` |
| Environment prefilter / BRDF LUT samples | 128 / 256 | `environment.slang` |
| SSAO samples / bitmask slices × steps × sectors | 12 / 3 × 2 × 8 × 32 | `ambient_occlusion.slang` |
| Grass rings | see chapter 7; blade = 16 bytes | `kGrassRings` |
| Wave cascades | 57, 16.3, 4.66 m; 256²; loops every 200 s | `wave_simulation.hpp`, `waves.slang` |
| Ripples | 256² over 32 m, step 1/120 s, damping 0.996 | `wave_simulation.*` |
| Water | $F_0$ = 0.02, IOR 1.33, grid 288², absorption (0.40, 0.11, 0.075)/m | `water.slang`, `render_settings.hpp` |
| Exposure | 128 × 72 samples, 256 bins over $\log_2 L \in [-6, 22]$, percentiles 50–95% | `exposure.slang` |
| Bloom | 6 mips | `kBloomMips` |
| Push constants | 128 bytes max | `Bindless::kPushConstantSize` |

## Extending the engine

**A new render pass**
1. Write the shader in `shaders/` with its push-constant struct.
2. Mirror the struct in `renderer.cpp`; `static_assert` its offsets and that it fits in 128 bytes.
3. Add the module and entry points to `buildPipelines`, and the pipeline to `destroyPipelines`.
4. Write a `record...` function with no barriers to other passes; take attachment layouts from
   `d_graph.layout(image)`.
5. Declare it with `d_graph.addPass(...)` in one of the `add...Passes` functions: every image and
   buffer it reads (`read`), overwrites (`write`) or updates (`modify`), with its `Access`. A
   forgotten `read` of a texture is the one mistake no tool reliably catches.
6. Check: `grphx --sync-validation --autopilot --frames 600` must report nothing, also with
   `--no-async-compute` and `--async-compute`; `--full-barriers` helps to tell whether a glitch
   is a missing declaration.

**A new shading style**
1. Implement `IShadingModel` in `shading.slang`.
2. Add it to `reflectedSun` and `reflectedSky`.
3. Add the enum value and its name in `render_settings.hpp`; `Retro` must stay last.

**A new value in `SceneData`**: add it in `renderer.cpp` *and* `common.slang` at the same place.
Keep 16-byte alignment: fill to a multiple of 16 bytes before any `vec4` or `mat4`.

**A new slider**: a field in `RenderSettings` (or `PlayerTuning`) and a widget in `dev/dev_ui.cpp`.

**Optional GPU features** (ray tracing, mesh shaders) must be checked at startup and have a fallback
that runs on macOS (MoltenVK).

## Sources

| Technique | Source |
| --- | --- |
| Rendering equation | Kajiya, *The Rendering Equation*, SIGGRAPH 1986 |
| Atmosphere | Hillaire, *A Scalable and Production Ready Sky and Atmosphere Rendering Technique*, EGSR 2020 |
| Clouds | Schneider and Vos, *The Real-Time Volumetric Cloudscapes of Horizon Zero Dawn*, SIGGRAPH 2015; Wrenninge et al., *Oz: The Great and Volumetric*, 2013 |
| Split sum, sphere lights | Karis, *Real Shading in Unreal Engine 4*, SIGGRAPH 2013 |
| Smith visibility, VNDF sampling | Heitz, JCGT 2014 and 2018 |
| Bounded VNDF sampling | Eto and Tokuyoshi, SIGGRAPH Asia 2023 |
| Multiple-scattering compensation | Fdez-Agüera, JCGT 2019 |
| EON diffuse | Portsmouth, Kutz and Hill, 2024 (OpenPBR) |
| Sheen | Estevez and Kulla, *Production Friendly Microfacet Sheen BRDF*, 2017 |
| Specular anti-aliasing | Tokuyoshi and Kaplanyan, I3D 2019 |
| Exposure, specular occlusion | Lagarde and de Rousiers, *Moving Frostbite to PBR*, SIGGRAPH 2014 |
| SH irradiance | Ramamoorthi and Hanrahan, 2001 |
| Visibility bitmask AO | Therrien, Levesque and Gilet, 2023 |
| Bloom filter | Jimenez, *Next Generation Post Processing in Call of Duty: Advanced Warfare*, 2014 |
| Ocean waves | Tessendorf, *Simulating Ocean Water*, 2001; JONSWAP (Hasselmann et al. 1973); Donelan-Banner spreading |
| LEAN mapping | Olano and Baker, I3D 2010 |
| Oblique near plane | Lengyel, *Oblique View Frustum Depth Projection and Clipping*, 2005 |
| Frustum planes | Gribb and Hartmann, 2001 |
| Tonemapping | Sobotka (AgX); Narkowicz, *ACES Filmic Tone Mapping Curve*, 2016 |
| Temporal anti-aliasing | Karis, *High Quality Temporal Supersampling*, SIGGRAPH 2014; Salvi, *An Excursion in Temporal Supersampling*, GDC 2016; Jimenez, *Filmic SMAA*, SIGGRAPH 2016; Yang, Liu and Salvi, *A Survey of Temporal Antialiasing Techniques*, EG 2020 |
| DLSS Super Resolution / DLAA | NVIDIA, *DLSS Programming Guide* (SDK 310.9.16, 2026): motion vectors, jitter, mip bias, presets |
| k-DOP history clipping | Ikkala, Lauttia, Jääskeläinen and Mäkitalo, *k-DOP Clipping: Robust Ghosting Mitigation in Temporal Antialiasing*, SIGGRAPH Asia 2024 (22-DOP axes and clipping code: supplementary material, CC0) |
| Frame pacing | Ladavac, *The Elusive Frame Timing*, GDC 2018 |
| Render graph | O'Donnell, *FrameGraph: Extensible Rendering Architecture in Frostbite*, GDC 2017; Unreal Engine Render Dependency Graph; Wihlidal, *Halcyon + Vulkan*, 2018 |
| Barrier placement | Malyshau, *Global Pass Barriers Without Per-Resource RHI Tracking*, arXiv 2607.26506, 2026; Rákos, *Vulkan memory barriers and image layouts explained*, 2026 |
| Unified image layouts | Khronos, `VK_KHR_unified_image_layouts` proposal, 2025 |
| Async compute | NVIDIA, *Advanced API Performance: Async Compute and Overlap*, 2021; AMD/NVIDIA, *Asynchronous Compute Deep Dive*, GDC 2017 |

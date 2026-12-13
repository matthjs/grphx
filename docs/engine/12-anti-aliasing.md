# 12. Anti-aliasing and upscaling

The rasteriser decides per pixel, at one point, whether a triangle covers it: edges come out as
stairs, and detail finer than a pixel (grass blades, distant fences) flickers as it moves
(*aliasing*, ch. 2). Specular highlights are handled where they are shaded (ch. 4.8); this chapter
covers the geometry. grphx offers two temporal methods and MetalFX's spatial upscaler, chosen in
dev mode (Anti-aliasing):

- **TAA**, our own (`shaders/taa.slang`), on every GPU;
- **NVIDIA DLSS** (`gfx/dlss.*`), on NVIDIA RTX GPUs when built in, which can also render below
  the window's resolution and upscale;
- **MetalFX** (`gfx/metal_fx.*`), on macOS through MoltenVK, temporal or spatial, which can also
  render below the window's resolution and upscale.

The temporal methods spread the samples of each pixel over time: every frame looks at a slightly
different point inside each pixel, and the frames are combined along the scene's motion. They
share the jitter (12.1), the motion vectors (12.2) and the render size (12.3).

## 12.1 Jitter (`updateMotionData`)

Each frame shifts the whole image by a sub-pixel offset $\mathbf{j} \in [-\tfrac12, \tfrac12)^2$
pixels, a translation applied after the projection:

```math
VP_\text{jittered} = T\!\left(\tfrac{2 j_x}{w}, \tfrac{2 j_y}{h}, 0\right) \cdot P \cdot V
```

($w \times h$ is the render size; NDC spans 2 units across the screen, and in Vulkan its $y$ points
down, like pixels.) The offsets follow the **Halton sequence** in bases 2 and 3: points that cover
the pixel evenly however many are taken. TAA cycles through 8; DLSS through
$\max(16, \lceil 8 s^2 \rceil)$ and MetalFX through $\max(8, \lceil 8 s^2 \rceil)$, where $s$ is
the upscaling factor (output width / render width), so that each output pixel still gets about 8
(NVIDIA's and Apple's guidance).

Only the main camera jitters. The shadow cascades and the planar reflections don't (a jittered
shadow map would make shadows shimmer). The rasterizer applies the jittered `viewProj` matrix.
The fragment shader uses `SceneData.pixelToNdc` to scale the pixel centre into normalized device
coordinates and subtract jitter. This saves the second projection and the interpolated current
clip position on every mesh, blade and water vertex.

## 12.2 Motion vectors (the scene pass's fifth target)

To find where a pixel was last frame, every scene shader also writes a **motion vector**: how far
its surface point moved on screen since the last frame, in UV units:

```math
\mathbf{m} = \tfrac12\left(\frac{\mathbf{c}_{xy}}{c_w} - \frac{\mathbf{p}_{xy}}{p_w}\right)
```

where $\mathbf{c}$ is the point through this frame's camera without jitter and $\mathbf{p}$ the same
point, *where it was*, through last frame's camera (`motionVector` in `common.slang`). The history of
a pixel at $\mathbf{u}$ is then found at $\mathbf{u} - \mathbf{m}$. Without jitter in either term,
the vectors show only what really moved. They go to an RG16F target, the scene pass's fifth
(`SceneOutput` in `lighting.slang`; Vulkan only promises four, every desktop GPU and Apple's has
eight, so `Renderer` checks at startup). Where "where it was" comes from:

| Geometry | Last frame's position |
| --- | --- |
| Meshes | Last frame's model matrix. Draws that move carry a `motionKey` (a physics body's id, or the player's); the renderer remembers each key's transform. Model matrices live in a per-frame buffer of `DrawTransforms` {model, previous}, since two matrices don't fit in 128 bytes of push constants. |
| Characters | Last frame's skinning matrices, kept after this frame's in the joint buffer. |
| Grass | `bladeVertex` builds each blade twice: at this frame's time, wind and player, and at last frame's. Wind and the player's push are the main motion in the meadow. |
| Sky | Infinitely far away, so it moves only with the camera's rotation: the view direction through last frame's camera, as a direction ($w = 0$, so translation drops out). |
| Water | The camera's motion only. Last frame's waves are gone (the wave textures hold this frame's); clipping (12.4) covers their own motion. Under water, `underwaterFragment` leaves the motion of what lies behind untouched (its pipeline masks that target: Vulkan's `independentBlend`). |

Debug view 8 (*Motion vectors*, `--debug-view 8`) shows them: direction as hue, speed as
brightness. A wrong vector shows up there as a patch that doesn't match its surroundings.

## 12.3 Render size (`applyRenderSize`, `scaledExtent`)

The scene and lighting targets have the **render size**; exposure, bloom and present work on the
finished light, whatever its size, and present stretches it to the window. With DLSS the render
size is DLSS's for its mode (12.5); otherwise the window's times the **render scale** (dev mode, or
`--render-scale s`), a plain bilinear stretch. A change recreates the targets (as a resize does).

Textures sampled at a lower resolution pick blurrier mips. DLSS recovers the detail, so its
textures get NVIDIA's **mip bias**

```math
b = \log_2\frac{w_\text{render}}{w_\text{display}} - 1
```

(-2 at Performance mode's half resolution). It is passed in `SceneData.jitter.z` and used where
material textures are sampled (`skinned.slang`).

## 12.4 TAA (`taa.slang`, `recordTaa`)

TAA keeps a **history**: the result of all earlier frames, in two images written in turn (rgb:
light, a: depth). Each frame blends a little of the new frame into it. Every step below fights one
way that blending goes wrong. The recipe follows Karis (2014), Salvi (2016), Pedersen (2016) and
Jimenez (2016), as surveyed by Yang, Liu and Salvi (2020), with the history clipping of Ikkala et
al. (2024).

**Working space.** Colours are first **tonemapped reversibly**, $c' = c / (1 + \max(c_r, c_g, c_b))$,
and converted to **YCoCg** (luma and two chroma axes). Blending tonemapped values weighs each
sample by $1/(1 + \text{brightness})$, so a single bright sample can't dominate a pixel and flicker;
YCoCg makes the neighbourhood's colours a compact cloud, which clips better.

**This frame.** The 3 × 3 neighbourhood $\{c_i\}$ is loaded. Because of the jitter, neighbour $i$ at
offset $\mathbf{o}_i$ shows the point $\mathbf{o}_i - \mathbf{j}$ from the pixel's centre; filtering
the neighbours with a Blackman-Harris window (as a Gaussian fit)

```math
\tilde c = \frac{\sum_i w_i c_i}{\sum_i w_i}, \qquad w_i = e^{-2.29\,|\mathbf{o}_i - \mathbf{j}|^2}
```

reconstructs the pixel at its centre, rather than at wherever this frame's sample landed.

**Velocity dilation.** The motion vector is taken from the *nearest* surface in the 3 × 3 (largest
reverse-Z depth), so an object's edge pixels move with the object, not with the background.

**History.** Sampled at $\mathbf{u} - \mathbf{m}$ with a **Catmull-Rom** filter, built from 5
bilinear taps instead of 16 reads. Bilinear would blur the history a little every frame it moves;
Catmull-Rom keeps it sharp. Its negative lobes can undershoot, so the result is clamped at 0. The
history is multiplied by $\text{preExposure}_\text{now} / \text{preExposure}_\text{then}$, since
the scene's light is pre-exposed (ch. 9.1) and the exposure moves.

**Disocclusion.** Where something moved away, the history shows the wrong surface. The nearest
point's depth is projected through last frame's camera to the depth it should have had, and
compared with the depths the history stored in the 2 × 2 texels around $\mathbf{u} - \mathbf{m}$.
If none is within 5 % (reverse-Z depth is $\propto 1/\text{distance}$, so relative differences in
depth equal those in distance), the history is dropped and the filtered frame used alone.

**Clipping.** History that survives can still be stale (lighting changed, an animated texture, the
water's waves). It is compared with the neighbourhood: if it lies outside the range of colours
around the pixel now, it is moved along the line towards $\tilde c$ until it is inside. The range is
statistical, **variance clipping** (Salvi): on each axis, the neighbourhood's mean $\mu$ and
standard deviation $\sigma$ give $\mu \pm \gamma\sigma$ with $\gamma = 1$, widened to include
$\tilde c$. The *shape* is the choice (dev mode: History clipping, or `--taa-box`):

- **Box**: the three YCoCg axes, an axis-aligned box.
- **k-DOP** (default; Ikkala, Lauttia, Jääskeläinen and Mäkitalo, SIGGRAPH Asia 2024): eleven axes,
  the box's three plus eight more, a polytope with 22 faces. A box fits a cloud of colours loosely;
  its corners hold colours no neighbour has, and stale history landing there passes for current,
  which is ghosting. The k-DOP cuts the corners off. The axes are the paper's general-purpose set,
  optimised for the tightest fit around a sphere, so they suit any scene.

Both are one function (`clipHistory`, the paper's code), the axis count being the only difference.
Per axis $\mathbf{a}$ it intersects the line from $\tilde c$ to the history $h$ with the slab
between the two bounds, like a ray against a box:

```math
t_{0,1} = \frac{\text{bound}_{0,1} - \mathbf{a}\cdot\tilde c}{\mathbf{a}\cdot(h - \tilde c)},
\qquad
h' = \tilde c + \operatorname{saturate}(t)\,(h - \tilde c)
```

with $t$ the entry into the intersection of all slabs (or 1 if $h$ is inside).

**Blend.** $\text{result} = \operatorname{mix}(h', \tilde c, \alpha)$ with $\alpha = 0.08$ where
nothing moves, rising to $0.2$ at 6 pixels per frame: each resampling of a moving history blurs a
little, so moving pixels rely more on the current frame. At $\alpha = 0.08$ a pixel averages about
$1/\alpha \approx 12$ frames. The result is tonemapped back and stored with this pixel's depth (for
the next frame's disocclusion test). TAA starts over (no history) after a resize, when it is
switched on, and in Retro shading it is off: aliased edges belong to the 90s look.

## 12.5 DLSS (`gfx/dlss.*`, `cmake/Dlss.cmake`)

NVIDIA DLSS does the same job with a neural network, trained on the same inputs: the jittered
frame, depth, motion vectors and its own history. DLAA runs it at the window's resolution; the
other modes render smaller and upscale.

**Build.** Opt-in: `-DGRPHX_DLSS=ON` downloads only the files needed from NVIDIA's DLSS SDK
(310.9.16; headers, import library, `nvngx_dlss.dll`), checked against their SHA-256. The SDK is
under NVIDIA's license, which whoever downloads it accepts, so it is off by default; the
`windows-package` preset turns it on and release zips ship the DLL with NVIDIA's license. Without
it, `dlss.cpp` compiles to a stub that reports DLSS as unavailable, and the rest of the renderer
doesn't change.

**Startup.** NGX (NVIDIA's SDK for its neural features) needs some Vulkan extensions: `Context`
asks `Dlss::instanceExtensions` and `deviceExtensions` before creating the instance and the device,
and enables those present. `Dlss` then initialises NGX with a project id (a GUID, as NVIDIA asks of
custom engines) and checks whether this GPU and driver can run DLSS; if not, dev mode says why.

**Per frame.** `applyRenderSize` asks DLSS the render size for the mode, and `Dlss::prepare`
(re)creates the *feature* (DLSS's state for one combination of sizes, mode and preset) when any of
them changed. The **DLSS** pass replaces TAA in the render graph: it reads the light, depth and
motion vectors as sampled images and writes a window-sized storage image, which exposure, bloom and
present read. DLSS records its work into our command buffer with its own pipelines and descriptor
sets, so the pass binds the bindless set again afterwards.

**Conventions.** Most of an integration is matching DLSS's expectations:

| Input | grphx has | DLSS gets |
| --- | --- | --- |
| Motion vectors | current − previous, UV units | scale $(-w, -h)$: pixels towards last frame |
| Jitter | how far the projection moved the image, pixels, $y$ down | the same (checked by eye: the other sign leaves still edges stair-stepped) |
| Depth | reverse-Z | flag `DepthInverted` |
| Colour | HDR, pre-exposed | flag `IsHDR`, and `InPreExposure` each frame |
| Exposure | metered after anti-aliasing | flag `AutoExposure` (DLSS meters it; presets L and M always do) |
| History | | `InReset` when ours would start over |

**Modes and presets.** The mode sets the render scale per axis; the preset, the network:

| Mode | Render scale |
| --- | --- |
| DLAA | 1 |
| Quality | 0.67 |
| Balanced | 0.58 |
| Performance | 0.5 |
| Ultra Performance | 0.33 |

| Preset | Network |
| --- | --- |
| Recommended | NVIDIA's choice per mode: K for DLAA to Balanced, M for Performance, L for Ultra Performance (SDK 310.9) |
| J, K | transformer models (DLSS 4); J has a little less ghosting and more flicker than K |
| L, M | second-generation transformer (DLSS 4.5), made for the lower render scales |

The SDK removed presets A to D and deprecated E and F (the older convolutional networks).

## 12.6 MetalFX (`gfx/metal_fx.*`)

Apple's MetalFX has the same shape as DLSS: a **temporal** scaler that reconstructs from colour,
depth, motion vectors, jitter and its own history, and a **spatial** one that only upscales the
current frame. Both are Metal APIs and need Metal textures and a Metal command buffer, and Vulkan
cannot encode into the command buffer MoltenVK uses for a submission. The integration therefore
exports the images to Metal with `VK_EXT_metal_objects` and commits the scaler's own command
buffer to the `MTLCommandQueue` MoltenVK runs the graphics queue on (also exported; the instance
must allow that at creation, which `Context` adds through vk-bootstrap's loader entry). On other
platforms `metal_fx_stub.cpp` reports it as unavailable; on macOS, CMake
compiles `metal_fx.mm` as Objective-C++ and links Metal and MetalFX.

**Ordering.** MetalFX must read the scene after Vulkan wrote it, and the passes after it must not
read the result before MetalFX wrote it. The render graph's **external pass**
(`ExternalSubmission`) submits the Vulkan work before it, which signals a Vulkan timeline
semaphore exported as an `MTLSharedEvent`; the MetalFX command buffer waits for it (in case
MoltenVK commits a submission later than `vkQueueSubmit2` returns). The other direction needs
nothing: on one Metal queue, command buffers start in the order they were committed and Metal
orders their access to the (hazard-tracked) textures, so the next Vulkan submission sees the
upscaled image.

Without the shared queue, MetalFX gets a queue of its own and signals a second exported semaphore
that the next Vulkan submission waits for on the GPU. Validation can't see that signal (Metal
raises it) and reports the present as depending on unsubmitted work, so under validation the CPU
waits instead. An earlier version always waited on the CPU, which stalled every frame until the
GPU caught up: on a 120 Hz display MetalFX missed every other vsync, slower than rendering at full
size without it.

**Inputs.** The temporal scaler takes RGBA16F colour and output, D32F depth and RG16F motion
vectors (the spatial one only colour and output). The scene's motion target is RGBA16F because
its `.zw` channels hold smooth surface normals, so a blit packs `.xy` into a separate RG16F image
for MetalFX. Conventions:

| Input | grphx has | MetalFX gets |
| --- | --- | --- |
| Jitter | pixels the projection moved the image by, $y$ down | the same |
| Motion | current − previous, UV units | scale $(-w, -h)$: pixels towards last frame |
| Depth | reverse-Z | `depthReversed` |
| Exposure | HDR, already pre-exposed by the renderer | `preExposure` stays 1: the exposure pass expects those pre-exposed units |

**Modes and cost.** Temporal uses the render scale for its input size; Apple's scalers accept
output/input factors from 1 to 3 (M5 Pro), so a render scale below $\tfrac13$ falls back to TAA.
Spatial uses MetalFX's HDR colour processing and no jitter or motion. On Apple GPUs the game
starts in MetalFX temporal at Quality (0.67); the dev panel's Anti-aliasing section switches it,
and its MetalFX quality presets (Native 1, Quality 0.67, Balanced 0.58, Performance 0.5) set the
render scale. Choosing MetalFX as the method starts it at Quality, and Off or TAA at full size:
MetalFX at render scale 1 only anti-aliases, and costs more than TAA.

## 12.7 Choosing and cost

Dev mode, Anti-aliasing: Method (Off, TAA, DLSS, MetalFX), then History clipping for TAA, DLSS
mode and preset for DLSS, or Temporal/Spatial for MetalFX. The Render scale slider applies
without DLSS and to MetalFX. The line below shows the render size and the window's. On the command
line: `--no-taa`, `--taa-box`, `--render-scale s`, `--dlss <mode>`, `--dlss-preset <p>`,
`--metalfx <mode>`.

Measured at 1600 × 900 on an RTX 4090 (GPU time of the pass):

| | GPU time |
| --- | --- |
| TAA, k-DOP | 0.07 to 0.1 ms |
| DLSS, DLAA (preset K) | 0.37 ms |
| DLSS, Performance (K) | 0.61 ms |
| DLSS, Ultra Performance (K) | 1.07 ms |

DLSS's own pass costs more than TAA; with upscaling, the scene and lighting passes before it render
a quarter to a ninth of the pixels. The graph reports MetalFX as External upscale using the Metal command
buffer's start and end times. This interval sits inside the GPU span. Adding it to that span
would count it twice. Measured on an M5 Pro at 2418 × 1360 (autopilot, no vsync, median frame):

| | Frame | MetalFX's own GPU time |
| --- | --- | --- |
| No anti-aliasing, full size | 9.7 ms | |
| TAA at 0.67 | 8.4 ms | |
| MetalFX temporal, Quality (0.67) | 8.9 ms | 0.5 ms |
| MetalFX temporal, Performance (0.5) | 8.4 ms | 0.4 ms |

Upscaling saves less here than the pixel count suggests: the grass is geometry, about 3.5 ms of
the scene and water reflection whatever the resolution.

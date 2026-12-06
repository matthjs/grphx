# Glossary

Graphics terms used in this guide, with the chapter that explains them.

| Term | Meaning | Chapter |
| --- | --- | --- |
| **Albedo** ($\rho$) | The fraction of light a surface reflects diffusely, per colour channel: its base colour. | 4 |
| **Aliasing** | Detail finer than the pixel grid shows up as flicker, crawling edges or moiré patterns. | 2 |
| **Ambient occlusion (AO)** | How much of the sky is blocked from a point by nearby geometry. | 6 |
| **Async compute** | Compute work on a second queue, running beside graphics work to use idle GPU units. | 3 |
| **Barrier** | A GPU command meaning "finish writing this before anyone reads it". | 3 |
| **Beer-Lambert law** | Light through a medium fades exponentially: $T = e^{-\sigma_t d}$. | 5 |
| **Bindless** | All textures in one big table; shaders use them by index. | 3 |
| **Bloom** | Bright light glowing softly into its surroundings. | 9 |
| **BRDF** | *Bidirectional reflectance distribution function*: reflected radiance per unit incident irradiance, as a function of incoming and outgoing direction (units sr⁻¹). Describes the material. | 4 |
| **Buffer device address (BDA)** | A buffer's raw 64-bit GPU pointer, usable directly in shaders. | 3 |
| **Cascade** | One of several shadow maps covering slices of the view at growing distances; also one of the three wave grids of the lake. | 6, 8 |
| **Clip space** | The coordinates the vertex shader outputs, before the perspective divide. | 2 |
| **Command buffer** | A recorded list of GPU commands; nothing runs until it is submitted to a queue. | 3 |
| **Compute shader** | A GPU program not tied to drawing triangles. | 2 |
| **Cosine law** | Light on a surface is multiplied by $\mathbf{n}\cdot\mathbf{l}$, the cosine of its angle to the light. | 4 |
| **Culling** | Skipping work that can't be visible (off-screen objects, back faces, hidden blades). | 2 |
| **Deferred rendering** | First storing surface properties per pixel, then lighting them in a later pass. | 1 |
| **Depth buffer** | One distance value per pixel, so nearer things hide farther ones. | 2 |
| **Descriptor** | A GPU-side handle through which a shader reaches a texture or buffer. | 3 |
| **Disocclusion** | Something that was hidden last frame comes into view: there is no history for it. | 12 |
| **Dispersion** | Waves of different lengths travel at different speeds ($\omega = \sqrt{gk}$ in deep water). | 8 |
| **Dithering** | Adding a fine pattern before reducing colour precision, to hide banding. | 10 |
| **DLSS** | *Deep Learning Super Sampling*: NVIDIA's neural network for temporal anti-aliasing (DLAA) and upscaling. | 12 |
| **Environment map** | A picture of everything around, in every direction, used to light surfaces. | 5 |
| **EV100** | Exposure value at ISO 100; each +1 halves the light the camera lets in. | 9 |
| **Exposure** | The factor that maps physical light to image brightness. | 9 |
| **Extinction** ($\sigma_t$) | Light lost from a beam per metre: absorption + scattering. | 5 |
| **fBm** | *Fractal Brownian motion*: noise at several scales added together, each finer and weaker. | 5, 11 |
| **Fetch** | How far wind has blown over open water; longer fetch, bigger waves. | 8 |
| **FFT** | *Fast Fourier transform*: a fast way to add up many sine waves at many points. | 8 |
| **Forward rendering** | Lighting each object completely while drawing it. | 1 |
| **Fragment** | A triangle's candidate for one pixel; the depth test decides which survives. | 2 |
| **Fragment shader** | Runs once per covered pixel and computes its colour. | 2 |
| **Frames in flight** | The CPU prepares the next frame while the GPU renders the current one. | 3 |
| **Fresnel effect** | Surfaces reflect more at grazing angles. | 4 |
| **Frustum** | The pyramid-shaped region a camera sees. | 2 |
| **Fullscreen triangle** | One triangle covering the whole screen, for per-pixel passes. | 2 |
| **GGX** | The microfacet distribution grphx uses for highlights. | 4 |
| **Gouraud shading** | Lighting computed at vertices and blended across triangles. | 10 |
| **Half vector** ($\mathbf{h}$) | Halfway between the directions to the light and to the camera. | 4 |
| **Hash** | A function that scrambles numbers into random-looking ones, the same every time. | 7 |
| **HDR / LDR** | High / low dynamic range: brightness above 1 allowed or not. | 9 |
| **Heightmap** | A grid of heights describing terrain. | 11 |
| **Homogeneous coordinates** | Points as $(x, y, z, 1)$ and directions as $(x, y, z, 0)$, so a 4×4 matrix can also move points. | 2 |
| **Image-based lighting (IBL)** | Lighting surfaces with a picture of the surroundings. | 5 |
| **Indirect draw** | A draw whose count is read from GPU memory, so the GPU decides how much to draw. | 7 |
| **Irradiance** ($E$) | Total light landing on a surface. | 4 |
| **Jacobian** | Here: how much the waves' sideways motion squeezes the surface; low means a breaking crest. | 8 |
| **Jitter** | Shifting the image by a different sub-pixel offset every frame, so frames sample different points of each pixel. | 12 |
| **k-DOP** | A convex shape bounded by k planes in parallel pairs; a box is a 6-DOP. TAA clips history against a 22-DOP. | 12 |
| **LEAN mapping** | Turning the variation of tiny wave slopes into roughness, so distant water doesn't sparkle. | 8 |
| **Level of detail (LOD)** | Simpler versions of things far away. | 7 |
| **Linear blend skinning** | Moving mesh vertices by a weighted mix of joint matrices. | 11 |
| **Lookup table (LUT)** | A precomputed image of answers, read instead of computing them. | 5 |
| **Lux** | Unit of illuminance (light on a surface). The sun gives ~128 000 lux. | 4 |
| **Memory aliasing** | Images that are never alive at the same time sharing the same memory. | 3 |
| **Microfacets** | The tiny mirror-like facets PBR imagines every surface is made of. | 4 |
| **MetalFX** | Apple's upscaler: a temporal one that reconstructs from motion vectors and jitter, and a spatial one that only scales the current frame. | 12 |
| **Mip levels** | Smaller copies of an image (½, ¼, ...), used for distant or blurred lookups. | 2 |
| **Motion vector** | How far a pixel's surface moved on screen since the last frame. | 12 |
| **MSAA** | *Multisample anti-aliasing*: testing triangle coverage at several points per pixel. | 1 |
| **Noise** (value, Perlin, Worley) | Smooth random-looking patterns. *Value*: random numbers at grid points, blended. *Perlin*: random slopes at grid points, smoother. *Worley*: distance to the nearest random point, giving cell- or blob-like shapes. | 5, 11 |
| **Normal** ($\mathbf{n}$) | Unit vector straight out of a surface. | 2, 4 |
| **Octahedral map** | Storing every direction of a sphere in one square image. | 5 |
| **Optical depth** ($\tau$) | How much stuff light passed through; transmittance is $e^{-\tau}$. | 5 |
| **Orthographic projection** | Projection without perspective; used for the sun's shadow maps. | 6 |
| **Pass** | One step of the frame: GPU work that reads some images and writes others. | 1 |
| **PBR** | *Physically based rendering*: shading built on how light really behaves. | 4 |
| **PCF** | *Percentage-closer filtering*: averaging several shadow tests for soft edges. | 6 |
| **Phase function** | Which directions scattered light goes. | 5 |
| **Pipeline (object)** | Compiled shaders plus fixed GPU state (depth test, blending, target formats). | 3 |
| **Planar reflection** | Rendering the scene again from a mirrored camera. | 8 |
| **Pre-exposure** | Applying exposure to the lights before shading, to keep values in range. | 9 |
| **Push constants** | Up to 128 bytes of data attached directly to a draw. | 3 |
| **Quaternion** | Four numbers describing a rotation; blends smoothly. | 11 |
| **Queue ownership transfer** | Handing a resource from one queue family to another: a release barrier, then an acquire barrier. | 3 |
| **Radiance** ($L$) | Brightness of a single ray of light; what a pixel measures. | 4 |
| **Rasterisation** | Finding the pixels a triangle covers and interpolating vertex outputs across them. | 2 |
| **Raymarching** | Stepping along a ray, adding up what happens at each step. | 5 |
| **Render graph** | The frame as passes that declare their inputs and outputs; barriers and scheduling are derived from that. | 3 |
| **Render scale** | Rendering below the window's resolution, then upscaling to it. | 12 |
| **Render target** | An image the GPU draws into. | 2 |
| **Rendering equation** | Light leaving a point = emitted + all incoming light reflected towards the viewer. | 4 |
| **Reverse-Z** | Storing depth as 1 near and 0 far, for better precision. | 2 |
| **Roughness** ($r$, $\alpha = r^2$) | How rough a surface is: 0 is a mirror, 1 fully rough. | 4 |
| **Shader** | A small program the GPU runs in parallel on many vertices, pixels or threads. | 2 |
| **Shadow acne** | Stripes from a surface wrongly shadowing itself. | 6 |
| **Shadow map** | Depth image rendered from the light, for shadow tests. | 6 |
| **Skinning** | Deforming a mesh with a skeleton. | 11 |
| **Slerp** | Smooth interpolation between two rotations. | 11 |
| **Snell's window** | From under water, the world above appears inside a ~97° circle. | 8 |
| **Specular** | The shiny, mirror-like part of reflection. | 4 |
| **Spherical harmonics (SH)** | Basic patterns on a sphere; 9 of them describe soft sky light. | 5 |
| **Split sum** | Approximating sky reflections as (blurred sky) × (BRDF table). | 5 |
| **sRGB** | The non-linear colour encoding screens expect. | 9 |
| **Swapchain** | The ring of images that take turns being shown in the window. | 3 |
| **TAA** | *Temporal anti-aliasing*: blending jittered frames along motion vectors, so each pixel averages many samples. | 12 |
| **Texture** | An image that shaders read from, addressed by UV coordinates in $[0, 1]^2$. | 2 |
| **Timeline semaphore** | A counter the GPU raises as work completes; the CPU can wait for a value. | 3 |
| **Tonemapping** | Smoothly mapping HDR brightness into the 0–1 a screen can show. | 9 |
| **Transmittance** ($T$) | Fraction of light that gets through a medium. | 5 |
| **Vertex pulling** | Shaders reading their own vertex data from memory. | 3 |
| **Vertex shader** | Runs once per vertex and positions it on screen. | 2 |
| **View-projection matrix** ($VP$) | The camera's matrix: from world space to clip space. | 2 |
| **Wave vector** ($\mathbf{k}$) | Direction a wave travels; its length is $2\pi$/wavelength. | 8 |
| **White furnace test** | White surfaces under a white sky: a correct material disappears. | 4, 10 |
| **Workgroup** | A group of compute threads (e.g. 8 × 8) that run together and share fast memory. | 3 |

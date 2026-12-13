# 3. Vulkan

Vulkan is the API between the CPU and the GPU. It is **explicit**: the application does what older
APIs (OpenGL, DirectX 11) left to the driver. That covers allocating memory, deciding when data is
safe to read, and building GPU state up front. The cost is more code. The benefit is predictable
performance, no hidden driver work in the middle of a frame, and command recording on several
threads.

**No global state machine.** OpenGL draws with whatever global state is currently set (bound
texture, blending on or off). Vulkan has no global state: GPU state is fixed in immutable
**pipeline objects** (§3.3) and passed explicitly. *Why:* the driver can validate and compile each
state combination once, up front, instead of at draw time (no mid-frame stalls), and with no
shared state, several threads can record commands at once.

The mental model: the CPU **records** commands into a buffer, **submits** it to a queue, and the
GPU executes it later, asynchronously. Nothing is ordered or kept alive unless the application
says so.

This chapter covers the objects created at startup, memory, pipelines, how shaders get their data,
recording and submitting commands, synchronisation, the render graph that does the synchronising,
and one frame as Vulkan calls.

## 3.1 Startup objects (`gfx/context.cpp`)

Created once, in this order; vk-bootstrap removes most of the boilerplate.

| Object | What it is | grphx |
| --- | --- | --- |
| **Instance** | The connection to the Vulkan library. *Layers* (such as validation) and *extensions* (such as window support) are enabled here. | Vulkan 1.4; validation in debug builds or with `--validation` |
| **Surface** | The window to draw into, created by SDL for the platform | |
| **Physical device** | A GPU as found on the system, with its features and limits | Required: 1.4 plus the features below; a discrete GPU is preferred |
| **Logical device** | Your session with that GPU, with chosen features enabled. Almost every other object is created from it. | `Context::device()` |
| **Queue** | Where command buffers are submitted. Queues come in *families* (graphics, compute, transfer). | A graphics queue (also compute and copies), plus a compute queue from another family if there is one |
| **Swapchain** | A ring of images that take turns being shown on screen. The *present mode* decides when they are shown: FIFO waits for the display refresh (vsync); IMMEDIATE and MAILBOX don't. | `gfx/swapchain.cpp` |

**Features** are opt-in capabilities. grphx requires: dynamic rendering and synchronization2
(§3.5–3.6), buffer device address, timeline semaphores, descriptor indexing (bindless), scalar
block layout (C-like struct packing in shaders), and `discard` support. All are core in Vulkan
1.3–1.4 and work on MoltenVK. Used when present: unified image layouts (§3.7), line fill for the
wireframe view, and a second queue for async compute (§3.7).

## 3.2 Memory: buffers and images

- **Buffer:** a linear range of bytes (vertices, indices, per-frame data, indirect draw counts).
- **Image:** a grid of texels with a format (such as `R16G16B16A16_SFLOAT`), mip levels and array
  layers. Its memory arrangement is opaque, usually tiled for cache locality. Shaders see an image
  through an **image view**, which selects a format interpretation and a range of mips or layers.

GPU memory comes from **heaps** with different properties. *Device-local* memory is fast VRAM the
CPU cannot write directly. *Host-visible* memory the CPU can write, but the GPU reads it more
slowly. Vulkan makes you allocate memory and bind it to buffers and images yourself; **VMA**
(Vulkan Memory Allocator) does this, choosing heaps and suballocating large blocks.

| Data | Memory | How it gets there |
| --- | --- | --- |
| Meshes, textures | device-local | Written to a host-visible *staging* buffer, then copied by a GPU command. Load time only; the CPU waits on a fence. |
| `SceneData`, joint matrices | host-visible, persistently mapped | The CPU writes through a pointer each frame. One copy per frame in flight (§3.6), so it never overwrites data the GPU is still reading. |
| Render targets, LUTs, grass buffers | device-local | Written only by the GPU |
| Exposure result | host-visible (*readback*) | Copied by the GPU; the CPU reads it two frames later |

**Image layouts.** An image is in a *layout* suited to its current use, which lets the hardware
compress or rearrange it. Examples: `COLOR_ATTACHMENT_OPTIMAL` while rendered to,
`SHADER_READ_ONLY_OPTIMAL` while sampled, `GENERAL` for compute shaders writing to it,
`PRESENT_SRC` for display. Barriers (§3.6) move an image between layouts.

## 3.3 Shaders and pipelines (`gfx/pipelines.cpp`, `gfx/shader_compiler.cpp`)

Vulkan consumes **SPIR-V**, a binary intermediate shader language. grphx compiles Slang to SPIR-V
at runtime, one shader per thread.

A **pipeline** is a compiled bundle: shaders plus all the fixed-function state of ch. 1. For
graphics, that state is the vertex topology, rasterisation (cull mode, depth bias), the depth
test, blending, and the formats of the render targets. The driver compiles it into GPU code up
front, so there is no hidden recompilation mid-frame. It is immutable: drawing with different
blending means a different pipeline. `pipelines.cpp` builds them from a small description struct
(`GraphicsPipelineDesc`).

**Hot reload:** when a shader file changes, the whole set of pipelines is rebuilt on a background
thread and swapped in at the start of the next frame. On a compile error the old set stays.

A **pipeline layout** declares what resources a pipeline's shaders receive: descriptor set
layouts and push constant ranges. grphx has exactly one, shared by every pipeline (`Bindless`).

## 3.4 Getting data to shaders

Classically, a shader's textures and buffers are passed through **descriptors**: small GPU-side
records pointing at a resource. They are grouped into **descriptor sets**, which are bound before
each draw. Many draws mean many sets, and a lot of CPU bookkeeping. grphx avoids this:

- **Bindless:** all textures, samplers and storage images live in one global descriptor set,
  bound once per frame. Shaders index it with plain integers (`gTextures[i]`,
  `gfx/bindless.hpp`). A material's textures are just numbers.
- **Buffer device addresses (BDA):** buffers need no descriptors at all; they are passed as raw
  64-bit GPU pointers. The vertex shader reads `vertices[SV_VertexID]` itself (**vertex pulling**);
  only the index buffer is bound.
- **Push constants:** up to 128 bytes written directly into the command buffer with each
  draw or dispatch. They carry pointers plus a few values such as the model matrix (the `...Push`
  structs).
- **`SceneData`:** ~1 KB of per-frame values (matrices, sun, fog, shadow matrices, table indices),
  reached through a pointer in the push constants.

`SceneData` and every `...Push` struct are defined in both C++ and Slang and must match byte for
byte; `vec4` and `mat4` are 16-byte aligned on the GPU.

## 3.5 Recording and submitting commands

A **command buffer** is a list of commands: bind a pipeline, push constants, draw, dispatch, copy,
barrier. Recording only writes the list; nothing runs until it is **submitted** to a queue.
Command buffers come from a **command pool**: one per queue and frame in flight, reset at the start
of each frame. The render graph (§3.7) records the passes into a few command buffers per frame,
one per *submission*.

**Dynamic rendering.** Draws happen between `vkCmdBeginRendering` and `vkCmdEndRendering`. The
begin call names the render targets, plus a *load op* and *store op* per target: clear it, keep
it, or don't care on the way in; keep or discard it on the way out. These ops matter on tiled GPUs
(mobile, Apple), which render into small on-chip tiles and need to know what to load from and
write back to memory. The older alternative, render pass and framebuffer objects declared in
advance, is not used.

**Dispatch.** Compute work is launched with `vkCmdDispatch(x, y, z)`: a grid of workgroups,
typically 8 × 8 threads each, one thread per pixel.

**Submit and present.** `vkQueueSubmit2` sends the command buffer with semaphores to wait on and
to signal. `vkQueuePresentKHR` then hands the finished swapchain image to the display.

## 3.6 Synchronisation

The GPU executes commands in parallel and out of order wherever it can, and the CPU runs ahead of
the GPU. Three mechanisms restore order:

**Pipeline barriers (GPU → GPU, within a queue).** A barrier says: "work in *these* pipeline
stages, with *these* memory accesses, must finish before work in *those* stages may do *those*
accesses". For example: compute shader storage writes (AO) must finish before compute shader reads
(indirect light). This creates two dependencies:

- an *execution* dependency: the later work waits;
- a *memory* dependency: caches are flushed so the writes are visible to the readers.

An image barrier can also change the image's layout. With synchronization2, each barrier is one
struct naming stage and access on both sides. In grphx the render graph (§3.7) derives every
barrier between passes; a pass only synchronises its own steps (e.g. one bloom mip before the
next).

**Binary semaphores (GPU → GPU, between submissions and presentation).** One signals "the
swapchain image is acquired", and rendering waits on it. Another signals "rendering finished", and
present waits on it.

**Timeline semaphores (GPU → GPU and GPU → CPU).** A 64-bit counter per queue: every submission
raises it to the next value. Another queue can wait for a value (async compute, §3.7), and so can
the CPU. With two **frames in flight**, the CPU records frame $N$ while the GPU may still execute
frame $N-1$:

```
CPU:  record N−1 │ record N   │ record N+1 (first waits until the GPU reached N−1)
GPU:             │ execute N−1│ execute N
```

Before reusing frame slot $N \bmod 2$, the CPU waits until each queue's counter reaches the value
frame $N-2$ ended with. Then that slot's command pools, `SceneData` and readback buffers are free
to reuse.

## 3.7 The render graph (`gfx/render_graph.*`)

Hand-written barriers don't scale: each one depends on which passes ran before, and passes come
and go with settings (shadows off, Retro mode, water out of view). A **render graph** turns this
around, as in Frostbite's FrameGraph and Unreal's Render Dependency Graph. Each frame, every pass
*declares* what it reads and writes, and the graph derives the synchronisation:

```cpp
d_graph.addPass("Indirect light", PassType::Compute)
    .modify(res.hdr, Access::StorageReadWrite)  // read and written
    .read(res.ao, Access::Sampled)
    .read(res.depth, Access::Sampled)
    .record([this, &settings](VkCommandBuffer cmd) { recordIndirect(cmd, settings); });
```

`read` keeps the previous contents, `write` overwrites them (so they may be discarded), `modify`
does both. An `Access` (sampled, storage, colour or depth attachment, copy, indirect, ...) tells
the graph the pipeline stages, memory accesses and image layout. Images and buffers are
*imported*; the graph keeps each one's state (layout, last access, owning queue) across frames.
*Persistent* ones (the exposure, the wave history) keep contents a later frame reads; the rest are
frame-local.

![The frame as a render graph](images/render-graph.svg)

*One frame with the lake and the mirror in view. Time runs downwards. On a GPU with a compute-only
queue, the sky and grass culling run beside the shadow pass. The graphics queue then waits for
them, and the images and buffers they made are handed over to it. The frame takes three graphics
submissions: before that wait, after it, and from the swapchain image on. Without a compute queue,
the same passes run in the same order on the graphics queue alone.*

**Compile.** Before recording, the graph:

1. **culls** passes nothing needs: walking backwards, a pass stays if it has side effects, writes
   something persistent or the swapchain, or writes what a later needed pass reads;
2. **combines** a pass's uses of one resource (two layouts in one pass become `GENERAL`);
3. **links** every use to the resource's next user, to hand it to another queue early.

**Barriers.** Before each pass the graph compares each resource's state with the new use:
read-after-write needs the write made visible; write-after-read or write-after-write needs the
earlier work to finish; a new layout needs a transition. Following current practice (Blade study,
Malyshau 2026; RasterGrid 2026), all memory dependencies at one pass boundary go into **one
global memory barrier**, and image barriers are used only for layout transitions and queue
transfers. Passes that don't depend on each other get no barrier and can overlap on the GPU.

**Unified image layouts.** With `VK_KHR_unified_image_layouts` (2025), images may stay in
`GENERAL` for almost every use, so layout transitions disappear: on KosmicKrisp a frame needs 9
image barriers instead of 25 (the swapchain's, and those resetting images that share memory).
grphx enables it when the driver has it (KosmicKrisp on macOS does; MoltenVK doesn't), and
otherwise tracks layouts per use. Bindless descriptors store the layout a texture is sampled in,
so they ask the graph (`sampledLayout`).

**Async compute.** Compute passes marked `.async()` (atmosphere, clouds, environment, BRDF table,
grass culling) can run on a second queue, overlapping the shadow pass. Where a resource crosses
queues, the graph:

- splits the work into **submissions** and lets the consumer's submission wait on the producer's
  timeline value (only if it doesn't wait for that already);
- moves **ownership** between queue families when the contents matter: a *release* barrier right
  after the producing pass, an *acquire* barrier before the consuming one.

A frame then needs 4 submissions. Measured on an M5 Pro (MoltenVK), async compute was about 5%
*slower* than one queue: MoltenVK's second queue family runs on the same hardware, so there is
only the synchronisation cost. Vendors advise profiling per GPU, so async compute is on by default
only when the GPU has a compute-only queue family (as AMD and NVIDIA GPUs do), and otherwise
available as a switch.

**Transient memory** (`gfx/transient_memory.*`). Frame-local images that are never alive at the
same time can share memory (*aliasing*): the mirror's targets are dead before the scene pass, the
indirect-light targets after it. The graph reports which images a frame keeps alive together;
`TransientMemory` places the images in one allocation (first fit, largest first) so that those
never overlap. Until a frame has shown the lifetimes, nothing is shared. The initial planning graph
includes water and reflections even when off screen. This keeps the first view of the lake or
mirror from forcing a render target rebuild. Only visible passes execute. When a frame shows two
sharing images alive together (e.g. the AO debug view keeps AO until present), the images are
placed again before that frame runs. An image's first write waits for the images it overlaps, and
starts from the `UNDEFINED` layout so the driver resets what it keeps per image (such as
compression state). Images used on the async queue keep memory of their own: nothing orders uses
across queues. At 2418 × 1360 this took the frame-local images from 245 MB to 136 MB, at no
measurable GPU cost.

![Memory shared between frame-local images](images/memory-aliasing.svg)

*The shared memory over one frame (2418 × 1360). Each box is an image: as wide as it lives, as
tall as it is big. Boxes at the same height use the same memory at different times. This example predates
the single-colour reflection pipelines, which removed the unused outputs. The scene copy
can still reuse the indirect diffuse target once the indirect-light pass is done.*

Because a frame may be declared twice (when images are placed again), declaring a pass must not
change renderer state; only recording it may.

**Switches** (dev mode → Performance → Render graph, and command-line options): async compute,
pass culling, aliasing, and *full barriers*, a debug mode that puts a full barrier before every
pass. If a glitch disappears with full barriers, a declaration is missing. On the M5 Pro, full
barriers cost only about 0.6%: how much barrier precision matters depends strongly on the GPU.

## 3.8 One frame in Vulkan calls (`Renderer::render`)

1. `vkWaitSemaphores`: wait until the GPU finished frame $N-2$ (on every queue); read its timings
   and exposure.
2. `vkAcquireNextImageKHR`: get a swapchain image; recreate the swapchain if the window changed.
3. Write `SceneData` through its mapped pointer.
4. Declare the passes and compile the graph; place the transient images again if needed.
5. Record: per pass, one `vkCmdPipelineBarrier2` if needed, then its
   `vkCmdDispatch`, `vkCmdBeginRendering` + draws or copies.
6. `vkQueueSubmit2` per submission, each raising its queue's timeline; the last one signals the
   swapchain's "rendering finished" semaphore. Then `vkQueuePresentKHR`.

The normal frame uses two timestamps. Opening the developer panel, running async compute or
reaching the final three frames of a limited run enables per-pass timestamps. The CPU reads
one contiguous range per queue when the frame slot retires.

In a `--frame-log` CSV, `gpu_ms` spans the first and last GPU timestamps, including gaps
between submissions. Older logs counted only the union of timed Vulkan passes. The optional
`external_gpu_ms` measures MetalFX inside that span and reads zero when unavailable. Both
columns lag CPU measurements by two frames. The current frame's `submit_ms` measures CPU
time inside `vkQueueSubmit2`, already included in Record + submit. The `submit_cpu_ms` column uses a thread clock on macOS and Linux
and reads zero where unavailable. It excludes time the thread spends asleep or descheduled.
Compare it with `submit_ms` to distinguish active work from blocking. Driver workers can run
on other threads. The `raw_ms` interval ends at the start of the row's frame, so check the
preceding row for a stall. The `occluded` column records when SDL reports the window as
covered. Use `--offscreen` to remove presentation waits from a benchmark.

With VSync off the Apple GPU path requests two swapchain images. On the M5 Pro, requesting
three introduced intermittent waits in the submission that first touched the display image.
VSync and other GPUs retain the three-image request. The surface can supply more images than
requested. The startup log records the actual count and presentation mode.

The scene pipelines write two attachments for direct output (HDR and motion), four with AO
(adding diffuse and specular light) and five when gathering bounced light (adding reflectance).
Motion is always last. The fragment entry, pipeline formats and rendering attachments must use
the same order. Only the active targets enter the graph as scene writes, so other passes can
reuse transient memory. Grass culling rejects whole 8 × 8 patches outside each ring before
generating the jittered roots. The remaining cells still undergo individual visibility tests.

Static buffers prefer device memory. If the allocator can map that memory, the loader writes
and flushes it directly. Otherwise it copies through a staging buffer. Pipeline builds reuse
driver data from a local Vulkan cache keyed by GPU, driver, pointer size and pipeline cache UUID.
A missing or corrupt entry falls back to a fresh build.

## 3.9 Debugging and portability

**Validation layers** check every API call at runtime: wrong layouts, invalid parameters. They are
slow, so they are off in release builds. A change isn't done until
`grphx --validation --autopilot --frames 600` reports no errors (`AGENTS.md`).

**Synchronization validation** (`--sync-validation`) also checks the barriers: it reports a
hazard when, say, a copy reads an image before the write to it is visible. It has a blind spot
with bindless resources: it can't see which textures a shader reads, so it misses a forgotten
`read` of a sampled texture. The graph partly covers that gap: it warns when a pass reads a
frame-local resource that nothing wrote earlier in the frame.

**MoltenVK** runs Vulkan on macOS by translating it to Metal. It supports a subset of Vulkan:
everything grphx requires, but at the time of writing not ray tracing or mesh shaders. Hence the
rule that every feature beyond the portable core is optional, checked at startup, and has a
fallback.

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
recording and submitting commands, synchronisation, and one frame as Vulkan calls.

## 3.1 Startup objects (`gfx/context.cpp`)

Created once, in this order; vk-bootstrap removes most of the boilerplate.

| Object | What it is | grphx |
| --- | --- | --- |
| **Instance** | The connection to the Vulkan library. *Layers* (such as validation) and *extensions* (such as window support) are enabled here. | Vulkan 1.4; validation in debug builds or with `--validation` |
| **Surface** | The window to draw into, created by SDL for the platform | |
| **Physical device** | A GPU as found on the system, with its features and limits | Required: 1.4 plus the features below; a discrete GPU is preferred |
| **Logical device** | Your session with that GPU, with chosen features enabled. Almost every other object is created from it. | `Context::device()` |
| **Queue** | Where command buffers are submitted. Queues come in *families* (graphics, compute, transfer). | One graphics queue, which also runs compute and copies |
| **Swapchain** | A ring of images that take turns being shown on screen. The *present mode* decides when they are shown: FIFO waits for the display refresh (vsync); IMMEDIATE and MAILBOX don't. | `gfx/swapchain.cpp` |

**Features** are opt-in capabilities. grphx requires: dynamic rendering and synchronization2
(§3.5–3.6), buffer device address, timeline semaphores, descriptor indexing (bindless), scalar
block layout (C-like struct packing in shaders), and `discard` support. All are core in Vulkan
1.3–1.4 and work on MoltenVK.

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
Command buffers come from a **command pool**. grphx has one pool per frame in flight, reset at the
start of each frame, and records all passes into a single command buffer.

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
struct naming stage and access on both sides. grphx writes its barriers by hand, between passes; a
render graph could derive them (ch. 1).

**Binary semaphores (GPU → GPU, between submissions and presentation).** One signals "the
swapchain image is acquired", and rendering waits on it. Another signals "rendering finished", and
present waits on it.

**Timeline semaphore (GPU → CPU).** A 64-bit counter the GPU raises: frame $N$ signals $N$ when it
completes. With two **frames in flight**, the CPU records frame $N$ while the GPU may still execute
frame $N-1$:

```
CPU:  record N−1 │ record N   │ record N+1 (first waits until the GPU reached N−1)
GPU:             │ execute N−1│ execute N
```

Before reusing frame slot $N \bmod 2$, the CPU waits until the counter reaches $N-2$. Then that
slot's command pool, `SceneData` and readback buffers are free to reuse.

## 3.7 One frame in Vulkan calls (`Renderer::render`)

1. `vkWaitSemaphores`: wait until the GPU finished frame $N-2$; read its timings and exposure.
2. `vkAcquireNextImageKHR`: get a swapchain image; recreate the swapchain if the window changed.
3. Write `SceneData` through its mapped pointer.
4. `vkResetCommandPool`, `vkBeginCommandBuffer`; bind the bindless set once.
5. Record the passes, each a mix of `vkCmdDispatch`, `vkCmdBeginRendering` + draws, and barriers.
   Timestamp queries between passes measure GPU time per pass.
6. `vkQueueSubmit2`, which signals the timeline value $N$; then `vkQueuePresentKHR`.

## 3.8 Debugging and portability

**Validation layers** check every API call at runtime: missing barriers, wrong layouts, invalid
parameters. They are slow, so they are off in release builds. A change isn't done until
`grphx --validation --autopilot --frames 600` reports no errors (`AGENTS.md`).

**MoltenVK** runs Vulkan on macOS by translating it to Metal. It supports a subset of Vulkan:
everything grphx requires, but at the time of writing not ray tracing or mesh shaders. Hence the
rule that every feature beyond the portable core is optional, checked at startup, and has a
fallback.

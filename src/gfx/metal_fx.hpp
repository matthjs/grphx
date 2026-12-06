#pragma once

#include "gfx/context.hpp"
#include "gfx/render_graph.hpp"
#include "gfx/render_settings.hpp"

#include <glm/glm.hpp>

#include <memory>
#include <string>

namespace grphx::gfx
{

// What MetalFX reads and writes in one frame. The inputs have the render size, the output the
// window's.
struct MetalFxFrame
{
    Image const *color = nullptr;  // HDR light, pre-exposed
    Image const *depth = nullptr;  // reverse-Z; temporal only
    Image const *motion = nullptr; // RG16F, current minus previous, UV units; temporal only
    Image const *output = nullptr; // the window's size
    glm::vec2    jitter{0.0f};     // pixels the projection moved the image by (y down)
    bool         reset = false;    // nothing in the history matches this frame
};

// Apple's MetalFX upscaler (spatial and temporal), through Metal objects exported from
// MoltenVK (VK_EXT_metal_objects). macOS only: elsewhere available() is false and status() says
// why. Vulkan has no way to encode into MoltenVK's own Metal command buffer, so the upscale runs
// on a Metal command queue of its own, ordered between two Vulkan submissions by timeline
// semaphores exported to Metal.
class MetalFx
{
    struct Impl; // the Metal objects, kept out of this header

    std::unique_ptr<Impl> d_impl;
    bool                  d_available = false;
    bool                  d_cpuWait = false; // see schedule()
    std::string           d_status;

    public:
        explicit MetalFx(Context &context);
        ~MetalFx();
        MetalFx(MetalFx const &) = delete;
        MetalFx &operator=(MetalFx const &) = delete;

        bool available() const { return d_available; }
        std::string const &status() const { return d_status; }

        // Whether the factor this render scale asks for (input size / output size; 1 = none) is
        // one MetalFX takes.
        bool supportsRenderScale(MetalFxMode mode, float renderScale) const;

        // Makes MetalFX ready for these images (temporal reads `motion`, spatial doesn't). False
        // if the scaler could not be made, with status() saying why; MetalFX is then off.
        bool prepare(
            Image const &color,
            Image const &depth,
            Image const *motion,
            Image const &output,
            MetalFxMode mode);
        // Forgets the scaler and the exported textures, before the images are destroyed.
        void release();

        // This frame's external pass for the render graph. The returned callback starts the
        // upscale once the submission before it is done.
        ExternalSubmission schedule(MetalFxFrame const &frame);
};

} // namespace grphx::gfx

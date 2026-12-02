#pragma once

#include "gfx/context.hpp"
#include "gfx/render_settings.hpp"

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include <memory>
#include <string>
#include <vector>

namespace grphx::gfx
{

// What DLSS reads and writes in one frame. The inputs have the render size, the output the
// window's; the render graph puts them in the layouts DLSS expects (sampled / storage).
struct DlssFrame
{
    Image const *color = nullptr;  // HDR light, pre-exposed
    Image const *depth = nullptr;  // reverse-Z
    Image const *motion = nullptr; // current minus previous position, in UV units
    Image const *output = nullptr; // storage image, the window's size
    glm::vec2    jitter{0.0f};     // pixels the projection moved the image by (y down)
    float        preExposure = 1.0f;
    bool         reset = false;    // nothing in the history matches this frame
};

// NVIDIA DLSS Super Resolution and DLAA, through the NGX SDK (github.com/NVIDIA/DLSS; see
// cmake/Dlss.cmake). Built only with GRPHX_DLSS, and working only on NVIDIA RTX GPUs; otherwise
// available() is false and status() says why.
class Dlss
{
    struct Ngx; // the SDK's objects, kept out of this header

    std::unique_ptr<Ngx> d_ngx;
    bool                 d_available = false;
    std::string          d_status;

    public:
        explicit Dlss(Context &context);
        ~Dlss();
        Dlss(Dlss const &) = delete;
        Dlss &operator=(Dlss const &) = delete;

        // Vulkan extensions DLSS needs, to enable where present when the instance and device are
        // made (before any Dlss exists).
        static std::vector<std::string> instanceExtensions();
        static std::vector<std::string> deviceExtensions(VkInstance instance, VkPhysicalDevice gpu);

        bool available() const { return d_available; }
        std::string const &status() const { return d_status; }

        // The size to render at for an output of `output` pixels in this mode.
        VkExtent2D renderExtent(VkExtent2D output, DlssMode mode) const;
        // Makes DLSS ready for these sizes, mode and preset; does nothing if it is already. Waits
        // for the GPU when it has to start over.
        void prepare(VkExtent2D render, VkExtent2D output, DlssMode mode, DlssPreset preset);
        // Records the upscale into `cmd`.
        void evaluate(VkCommandBuffer cmd, DlssFrame const &frame);
};

} // namespace grphx::gfx

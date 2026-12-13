#pragma once

#include "gfx/context.hpp"

#include <vector>

namespace grphx::gfx
{

class Swapchain
{
    Context                  &d_context;
    vkb::Swapchain            d_swapchain;
    std::vector<VkImage>      d_images;
    std::vector<VkImageView>  d_views;
    std::vector<VkSemaphore>  d_renderFinished;
    std::vector<Image>        d_targets;
    bool                      d_offscreen;
    bool                      d_vsync = true;

    public:
        Swapchain(Context &context, VkExtent2D extent, bool vsync, bool offscreen);
        ~Swapchain();
        Swapchain(Swapchain const &) = delete;
        Swapchain &operator=(Swapchain const &) = delete;

        // Call after a resize or when presentation reports the swapchain is out of date.
        void recreate(VkExtent2D extent, bool vsync);

        VkSwapchainKHR handle() const { return d_swapchain.swapchain; }
        VkFormat format() const { return d_swapchain.image_format; }
        VkExtent2D extent() const { return d_swapchain.extent; }
        uint32_t imageCount() const { return static_cast<uint32_t>(d_images.size()); }
        bool offscreen() const { return d_offscreen; }
        bool vsync() const { return d_vsync; }

        VkImage image(uint32_t index) const { return d_images[index]; }
        VkImageView view(uint32_t index) const { return d_views[index]; }
        // One "rendering finished" semaphore per image: presentation of an image waits on its own
        // semaphore.
        VkSemaphore renderFinished(uint32_t index) const { return d_renderFinished[index]; }

    private:
        void create(VkExtent2D extent, bool vsync);
        void destroyPerImageObjects();
};

} // namespace grphx::gfx

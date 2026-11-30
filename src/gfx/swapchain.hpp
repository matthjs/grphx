#pragma once

#include "gfx/context.hpp"

#include <vector>

namespace grphx::gfx {

class Swapchain {
public:
    Swapchain(Context& context, VkExtent2D extent, bool vsync);
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    // Call after a resize or when presentation reports the swapchain is out of date.
    void recreate(VkExtent2D extent, bool vsync);

    VkSwapchainKHR handle() const { return swapchain_.swapchain; }
    VkFormat format() const { return swapchain_.image_format; }
    VkExtent2D extent() const { return swapchain_.extent; }
    uint32_t imageCount() const { return static_cast<uint32_t>(images_.size()); }
    bool vsync() const { return vsync_; }

    VkImage image(uint32_t index) const { return images_[index]; }
    VkImageView view(uint32_t index) const { return views_[index]; }
    // One "rendering finished" semaphore per image: presentation of an image waits on its own semaphore.
    VkSemaphore renderFinished(uint32_t index) const { return renderFinished_[index]; }

private:
    void create(VkExtent2D extent, bool vsync);
    void destroyPerImageObjects();

    Context& context_;
    vkb::Swapchain swapchain_;
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
    std::vector<VkSemaphore> renderFinished_;
    bool vsync_ = true;
};

} // namespace grphx::gfx

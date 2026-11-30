#include "gfx/swapchain.hpp"

#include "core/log.hpp"

namespace grphx::gfx {

Swapchain::Swapchain(Context& context, VkExtent2D extent, bool vsync) : context_(context) { create(extent, vsync); }

Swapchain::~Swapchain() {
    context_.waitIdle();
    destroyPerImageObjects();
    vkb::destroy_swapchain(swapchain_);
}

void Swapchain::recreate(VkExtent2D extent, bool vsync) {
    context_.waitIdle();
    destroyPerImageObjects();
    create(extent, vsync);
}

void Swapchain::create(VkExtent2D extent, bool vsync) {
    vsync_ = vsync;

    vkb::SwapchainBuilder builder{context_.vkbDevice};
    // UNORM format: the final pass encodes sRGB itself, which keeps ImGui's colors correct too.
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_extent(extent.width, extent.height)
        .set_image_usage_flags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        .set_old_swapchain(swapchain_);
    if (vsync) {
        builder.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    } else {
        builder.set_desired_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
            .add_fallback_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
            .add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    }

    auto result = builder.build();
    if (!result)
        fatal(std::format("Failed to create swapchain: {}", result.error().message()));

    vkb::destroy_swapchain(swapchain_); // the old one (no-op on first creation)
    swapchain_ = result.value();
    images_ = swapchain_.get_images().value();
    views_ = swapchain_.get_image_views().value();

    renderFinished_.resize(images_.size());
    VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& semaphore : renderFinished_)
        VK_CHECK(vkCreateSemaphore(context_.device, &semaphoreInfo, nullptr, &semaphore));
}

void Swapchain::destroyPerImageObjects() {
    for (VkSemaphore semaphore : renderFinished_)
        vkDestroySemaphore(context_.device, semaphore, nullptr);
    renderFinished_.clear();
    swapchain_.destroy_image_views(views_);
    views_.clear();
    images_.clear();
}

} // namespace grphx::gfx

#include "gfx/swapchain.hpp"

#include "core/log.hpp"

namespace grphx::gfx
{

Swapchain::Swapchain(Context &context, VkExtent2D extent, bool vsync, bool offscreen) :
    d_context(context),
    d_offscreen(offscreen)
{
    create(extent, vsync);
}

Swapchain::~Swapchain()
{
    d_context.waitIdle();
    destroyPerImageObjects();
    vkb::destroy_swapchain(d_swapchain);
}

void Swapchain::recreate(VkExtent2D extent, bool vsync)
{
    d_context.waitIdle();
    destroyPerImageObjects();
    create(extent, vsync);
}

void Swapchain::create(VkExtent2D extent, bool vsync)
{
    d_vsync = vsync;

    // A spare image lets the GPU render ahead instead of waiting for the display. With only two,
    // fullscreen on macOS stalls for whole refreshes waiting for a drawable.
    vkb::SwapchainBuilder builder{d_context.vkbDevice()};
    // UNORM format: the final pass encodes sRGB itself, which keeps ImGui's colors correct too.
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
        .set_desired_extent(extent.width, extent.height)
        .set_desired_min_image_count(3)
        .set_image_usage_flags(
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        .set_old_swapchain(d_swapchain);
    if (vsync)
        builder.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    else
    {
        // No vsync: render as fast as possible (immediate; on Windows, mailbox in a window is
        // still paced by the compositor).
        builder.set_desired_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
            .add_fallback_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
            .add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    }

    auto result = builder.build();
    if (not result)
        fatal(std::format("Failed to create swapchain: {}", result.error().message()));

    vkb::destroy_swapchain(d_swapchain); // the old one (no-op on first creation)
    d_swapchain = result.value();
    log::info(
        "Swapchain {}x{}, present mode {}, {} images",
        d_swapchain.extent.width,
        d_swapchain.extent.height,
        static_cast<int>(d_swapchain.present_mode),
        d_swapchain.image_count);
    // Keep the exact surface format, extent and image count, but never borrow a drawable.
    if (d_offscreen)
    {
        d_targets.resize(d_swapchain.image_count);
        for (Image &target : d_targets)
        {
            target = d_context.createImage(
                d_swapchain.extent,
                d_swapchain.image_format,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT);
            d_images.push_back(target.image);
            d_views.push_back(target.view);
        }
        d_renderFinished.resize(d_images.size(), VK_NULL_HANDLE);
        return;
    }
    d_images = d_swapchain.get_images().value();
    d_views = d_swapchain.get_image_views().value();

    d_renderFinished.resize(d_images.size());
    VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto &semaphore : d_renderFinished)
        VK_CHECK(vkCreateSemaphore(d_context.device(), &semaphoreInfo, nullptr, &semaphore));
}

void Swapchain::destroyPerImageObjects()
{
    for (VkSemaphore semaphore : d_renderFinished)
        vkDestroySemaphore(d_context.device(), semaphore, nullptr);
    d_renderFinished.clear();
    if (d_offscreen)
    {
        for (Image &target : d_targets)
            d_context.destroyImage(target);
        d_targets.clear();
    }
    else
        d_swapchain.destroy_image_views(d_views);
    d_views.clear();
    d_images.clear();
}

} // namespace grphx::gfx

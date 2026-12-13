#include "gfx/metal_fx.hpp"

#include "core/log.hpp"

#include <Metal/Metal.h>
#include <MetalFX/MetalFX.h>

#include <algorithm>
#include <atomic>
#include <format>
#include <memory>

namespace grphx::gfx
{

struct MetalFx::Impl
{
    PFN_vkExportMetalObjectsEXT exportObjects = nullptr;
    VkDevice                    vulkanDevice = VK_NULL_HANDLE;
    id<MTLDevice>               device = nil;
    id<MTLCommandQueue>         queue = nil;
    bool                        sharedQueue = false; // `queue` is MoltenVK's graphics queue
    id<MTLSharedEvent>          readyEvent = nil;
    id<MTLSharedEvent>          doneEvent = nil;
    VkSemaphore                 ready = VK_NULL_HANDLE; // exported as readyEvent
    VkSemaphore                 done = VK_NULL_HANDLE;  // exported as doneEvent
    id<MTLFXTemporalScaler>     temporal = nil;
    id<MTLFXSpatialScaler>      spatial = nil;
    id<MTLTexture>              color = nil;
    id<MTLTexture>              depth = nil;
    id<MTLTexture>              motion = nil;
    id<MTLTexture>              output = nil;
    uint64_t                    sequence = 0;
    float                       minScale = 1.0f; // output/input, as Apple reports them
    float                       maxScale = 1.0f;
    bool                        temporalSupported = false;
    bool                        spatialSupported = false;
    std::atomic<bool>           failed{false};
};

namespace
{

id<MTLTexture> exportTexture(
    PFN_vkExportMetalObjectsEXT exportObjects, VkDevice device, Image const &image)
{
    VkExportMetalTextureInfoEXT textureInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT};
    textureInfo.image = image.image;
    // Single-plane images export as plane 0, whatever their aspect (the spec asks for it).
    textureInfo.plane = VK_IMAGE_ASPECT_PLANE_0_BIT;
    VkExportMetalObjectsInfoEXT objectsInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &textureInfo};
    exportObjects(device, &objectsInfo);
    return [textureInfo.mtlTexture retain];
}

} // namespace

MetalFx::MetalFx(Context &context) :
    d_impl(std::make_unique<Impl>()),
    d_cpuWait(context.validation())
{
    @autoreleasepool
    {
        if (@available(macOS 13.0, *))
        {
            // MetalFX exists on this macOS; check the API and the GPU below.
        }
        else
        {
            d_status = "MetalFX needs macOS 13 or newer";
            return;
        }

        d_impl->exportObjects = reinterpret_cast<PFN_vkExportMetalObjectsEXT>(
            vkGetDeviceProcAddr(context.device(), "vkExportMetalObjectsEXT"));
        if (not d_impl->exportObjects)
        {
            d_status = "VK_EXT_metal_objects is not available";
            return;
        }
        d_impl->vulkanDevice = context.device();

        // VK_EXT_metal_objects exports the MTLDevice only when the VkInstance asked for it at
        // creation, which vk-bootstrap cannot chain. A texture knows its device, so borrow one
        // from a 1x1 image and throw the image away.
        Image probe = context.createImage(
            {1, 1},
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            1,
            1,
            true);
        id<MTLTexture> probeTexture = exportTexture(d_impl->exportObjects, context.device(), probe);
        if (probeTexture)
            d_impl->device = [probeTexture.device retain];
        [probeTexture release];
        context.destroyImage(probe);
        if (not d_impl->device)
        {
            d_status = "the Vulkan device did not export a Metal device";
            return;
        }

        // Run the upscale on the MoltenVK graphics queue when it exports one: the work then
        // stays on the queue that already has the frame's command buffers, and the `done` event
        // below hands it back to Vulkan. Only if MoltenVK doesn't export its queue does MetalFX
        // get a queue of its own.
        VkExportMetalCommandQueueInfoEXT queueInfo{
            .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT,
            .queue = context.graphicsQueue()};
        VkExportMetalObjectsInfoEXT queueObjects{
            .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &queueInfo};
        d_impl->exportObjects(context.device(), &queueObjects);
        d_impl->sharedQueue = queueInfo.mtlCommandQueue != nil;
        d_impl->queue = d_impl->sharedQueue ? [queueInfo.mtlCommandQueue retain]
                                            : [d_impl->device newCommandQueue];
        if (not d_impl->queue)
        {
            d_status = "could not create a Metal command queue";
            return;
        }

        // Two Vulkan timeline semaphores exported to Metal. The submission before MetalFX raises
        // `ready`, which MetalFX waits for (in case MoltenVK commits its work later than
        // vkQueueSubmit returns). MetalFX raises `done` and the submission after it waits for
        // that on the GPU. Waiting on the CPU instead stalled every frame until the GPU caught
        // up, so the CPU could not prepare the next frame meanwhile.
        auto exportEvent = [&](VkSemaphore &semaphore) -> id<MTLSharedEvent>
        {
            VkExportMetalObjectCreateInfoEXT exportObject{
                .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT,
                .exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT};
            VkSemaphoreTypeCreateInfo typeInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                .pNext = &exportObject,
                .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                .initialValue = 0};
            VkSemaphoreCreateInfo createInfo{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &typeInfo};
            VK_CHECK(vkCreateSemaphore(context.device(), &createInfo, nullptr, &semaphore));
            VkExportMetalSharedEventInfoEXT eventInfo{
                .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT,
                .semaphore = semaphore};
            VkExportMetalObjectsInfoEXT objectsInfo{
                .sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT, .pNext = &eventInfo};
            d_impl->exportObjects(context.device(), &objectsInfo);
            return [eventInfo.mtlSharedEvent retain];
        };
        d_impl->readyEvent = exportEvent(d_impl->ready);
        d_impl->doneEvent = exportEvent(d_impl->done);
        if (not d_impl->readyEvent or not d_impl->doneEvent)
        {
            d_status = "could not export the Metal shared events";
            return;
        }

        d_impl->temporalSupported =
            [MTLFXTemporalScalerDescriptor supportsDevice:d_impl->device];
        d_impl->spatialSupported = [MTLFXSpatialScalerDescriptor supportsDevice:d_impl->device];
        if (not d_impl->temporalSupported and not d_impl->spatialSupported)
        {
            d_status = "this GPU has no MetalFX scaler";
            return;
        }
        // The availability guard cannot be combined with a runtime condition.
        if (@available(macOS 14.0, *)) // NOLINT(readability-redundant-nested-if): see above
        {
            if (d_impl->temporalSupported)
            {
                d_impl->minScale = [MTLFXTemporalScalerDescriptor
                    supportedInputContentMinScaleForDevice:d_impl->device];
                d_impl->maxScale = [MTLFXTemporalScalerDescriptor
                    supportedInputContentMaxScaleForDevice:d_impl->device];
            }
        }
        d_available = true;
        d_status = std::format(
            "available on {} (temporal {}, spatial {}; upscale {:.2f} to {:.2f}; {})",
            d_impl->device.name.UTF8String,
            d_impl->temporalSupported ? "yes" : "no",
            d_impl->spatialSupported ? "yes" : "no",
            static_cast<double>(d_impl->minScale),
            static_cast<double>(d_impl->maxScale),
            d_impl->sharedQueue ? "on the graphics queue" : "on its own queue");
        log::info("MetalFX: {}", d_status);
    }
}

MetalFx::~MetalFx()
{
    @autoreleasepool
    {
        release();
        if (d_impl->ready)
            vkDestroySemaphore(d_impl->vulkanDevice, d_impl->ready, nullptr);
        if (d_impl->done)
            vkDestroySemaphore(d_impl->vulkanDevice, d_impl->done, nullptr);
        [d_impl->queue release];
        [d_impl->readyEvent release];
        [d_impl->doneEvent release];
        [d_impl->device release];
    }
}

bool MetalFx::supportsRenderScale(MetalFxMode mode, float renderScale) const
{
    if (not d_available or renderScale <= 0.0f)
        return false;
    if (mode == MetalFxMode::Spatial)
        return d_impl->spatialSupported and renderScale <= 1.0f;
    if (not d_impl->temporalSupported)
        return false;
    // Apple's scaler reports the output/input factor; the render scale is its inverse.
    float const upscale = 1.0f / renderScale;
    return upscale >= d_impl->minScale and upscale <= d_impl->maxScale;
}

bool MetalFx::prepare(
    Image const &color,
    Image const &depth,
    Image const *motion,
    Image const &output,
    MetalFxMode mode)
{
    if (not d_available)
        return false;
    @autoreleasepool
    {
        release();
        d_impl->color = exportTexture(d_impl->exportObjects, d_impl->vulkanDevice, color);
        d_impl->depth = exportTexture(d_impl->exportObjects, d_impl->vulkanDevice, depth);
        if (motion)
            d_impl->motion = exportTexture(d_impl->exportObjects, d_impl->vulkanDevice, *motion);
        d_impl->output = exportTexture(d_impl->exportObjects, d_impl->vulkanDevice, output);
        if (not d_impl->color or not d_impl->depth or (motion and not d_impl->motion) or
            not d_impl->output)
        {
            release();
            d_available = false;
            d_status = "a texture could not be exported to Metal";
            log::error("MetalFX: {}", d_status);
            return false;
        }

        if (mode == MetalFxMode::Temporal)
        {
            if (not [MTLFXTemporalScalerDescriptor supportsDevice:d_impl->device])
            {
                release();
                d_available = false;
                d_status = "this GPU has no MetalFX temporal scaler";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            MTLFXTemporalScalerDescriptor *descriptor =
                [[MTLFXTemporalScalerDescriptor alloc] init];
            descriptor.inputWidth = color.extent.width;
            descriptor.inputHeight = color.extent.height;
            descriptor.outputWidth = output.extent.width;
            descriptor.outputHeight = output.extent.height;
            descriptor.colorTextureFormat = d_impl->color.pixelFormat;
            descriptor.depthTextureFormat = d_impl->depth.pixelFormat;
            descriptor.motionTextureFormat = d_impl->motion.pixelFormat;
            descriptor.outputTextureFormat = d_impl->output.pixelFormat;
            descriptor.autoExposureEnabled = NO;
            descriptor.requiresSynchronousInitialization = YES;
            id<MTLFXTemporalScaler> scaler =
                [descriptor newTemporalScalerWithDevice:d_impl->device];
            [descriptor release];
            if (not scaler)
            {
                release();
                d_available = false;
                d_status = "the MetalFX temporal scaler could not be created";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            scaler.colorTexture = d_impl->color;
            scaler.depthTexture = d_impl->depth;
            scaler.motionTexture = d_impl->motion;
            scaler.outputTexture = d_impl->output;
            scaler.inputContentWidth = color.extent.width;
            scaler.inputContentHeight = color.extent.height;
            scaler.depthReversed = YES;
            // The HDR image is pre-exposed and the exposure pass expects those units; MetalFX's
            // own pre-exposure would scale them a second time.
            scaler.preExposure = 1.0f;
            // The shaders store motion in UV units, current minus previous, y down. MetalFX
            // wants pixels from the current pixel to where it was: the negative, times the size.
            scaler.motionVectorScaleX = -static_cast<float>(color.extent.width);
            scaler.motionVectorScaleY = -static_cast<float>(color.extent.height);
            if ((d_impl->color.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage or
                (d_impl->depth.usage & scaler.depthTextureUsage) != scaler.depthTextureUsage or
                (d_impl->motion.usage & scaler.motionTextureUsage) != scaler.motionTextureUsage or
                (d_impl->output.usage & scaler.outputTextureUsage) != scaler.outputTextureUsage)
            {
                [scaler release];
                release();
                d_available = false;
                d_status = "the render targets lack a texture usage MetalFX needs";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            d_impl->temporal = scaler;
        }
        else
        {
            if (not [MTLFXSpatialScalerDescriptor supportsDevice:d_impl->device])
            {
                release();
                d_available = false;
                d_status = "this GPU has no MetalFX spatial scaler";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            MTLFXSpatialScalerDescriptor *descriptor =
                [[MTLFXSpatialScalerDescriptor alloc] init];
            descriptor.inputWidth = color.extent.width;
            descriptor.inputHeight = color.extent.height;
            descriptor.outputWidth = output.extent.width;
            descriptor.outputHeight = output.extent.height;
            descriptor.colorTextureFormat = d_impl->color.pixelFormat;
            descriptor.outputTextureFormat = d_impl->output.pixelFormat;
            descriptor.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
            id<MTLFXSpatialScaler> scaler = [descriptor newSpatialScalerWithDevice:d_impl->device];
            [descriptor release];
            if (not scaler)
            {
                release();
                d_available = false;
                d_status = "the MetalFX spatial scaler could not be created";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            scaler.colorTexture = d_impl->color;
            scaler.outputTexture = d_impl->output;
            scaler.inputContentWidth = color.extent.width;
            scaler.inputContentHeight = color.extent.height;
            if ((d_impl->color.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage or
                (d_impl->output.usage & scaler.outputTextureUsage) != scaler.outputTextureUsage)
            {
                [scaler release];
                release();
                d_available = false;
                d_status = "the render targets lack a texture usage MetalFX needs";
                log::error("MetalFX: {}", d_status);
                return false;
            }
            d_impl->spatial = scaler;
        }

        d_status = std::format(
            "ready: {} {}x{} -> {}x{}",
            mode == MetalFxMode::Temporal ? "temporal" : "spatial",
            color.extent.width,
            color.extent.height,
            output.extent.width,
            output.extent.height);
        log::info("MetalFX: {}", d_status);
        return true;
    }
}

void MetalFx::release()
{
    @autoreleasepool
    {
        [d_impl->temporal release];
        [d_impl->spatial release];
        [d_impl->color release];
        [d_impl->depth release];
        [d_impl->motion release];
        [d_impl->output release];
        d_impl->temporal = nil;
        d_impl->spatial = nil;
        d_impl->color = nil;
        d_impl->depth = nil;
        d_impl->motion = nil;
        d_impl->output = nil;
        d_impl->failed.store(false);
    }
}

ExternalSubmission MetalFx::schedule(MetalFxFrame const &frame)
{
    ExternalSubmission submission;
    if (not d_available or (not d_impl->temporal and not d_impl->spatial))
        return submission;

    uint64_t const value = ++d_impl->sequence;
    submission.ready = d_impl->ready;
    submission.readyValue = value;
    // Validation cannot see Metal raise `done`, so it reports the frame's present as waiting on
    // work never submitted. Under validation the CPU waits for MetalFX instead (slower, as every
    // frame then stalls until the GPU catches up), so validation still checks all the rest.
    // The handoff is explicit even on the shared queue: the textures are MoltenVK's and may not
    // be hazard tracked, so Metal's queue order alone does not order MetalFX's write against the
    // Vulkan submission that reads the upscaled image (which showed as torn frames).
    if (not d_cpuWait)
    {
        submission.done = d_impl->done;
        submission.doneValue = value;
    }
    else
        submission.wait = [this, value]
        {
            @autoreleasepool
            {
                id<MTLSharedEvent> doneEvent = d_impl->doneEvent;
                if (doneEvent.signaledValue < value and
                    not [doneEvent waitUntilSignaledValue:value timeoutMS:UINT64_MAX])
                    log::error("MetalFX did not finish before the next Vulkan submission");
            }
        };
    submission.gpuMs = std::make_shared<std::atomic<float>>(0.0f);
    submission.encode = [this, frame, value, duration = submission.gpuMs] -> bool
    {
        @autoreleasepool
        {
            Impl &impl = *d_impl;
            if (impl.failed.load())
            {
                impl.doneEvent.signaledValue = std::max<uint64_t>(
                    impl.doneEvent.signaledValue, value);
                return false;
            }
            id<MTLCommandBuffer> buffer = [impl.queue commandBuffer];
            if (not buffer)
            {
                impl.doneEvent.signaledValue = std::max<uint64_t>(
                    impl.doneEvent.signaledValue, value);
                return false;
            }
            [buffer encodeWaitForEvent:impl.readyEvent value:value];
            if (impl.temporal)
            {
                impl.temporal.jitterOffsetX = frame.jitter.x;
                impl.temporal.jitterOffsetY = frame.jitter.y;
                impl.temporal.reset = frame.reset;
                [impl.temporal encodeToCommandBuffer:buffer];
            }
            else
                [impl.spatial encodeToCommandBuffer:buffer];
            [buffer encodeSignalEvent:impl.doneEvent value:value];

            id<MTLSharedEvent> doneEvent = impl.doneEvent;
            Impl *state = &impl;
            [buffer addCompletedHandler:^(id<MTLCommandBuffer> completed)
            {
                if (completed.status != MTLCommandBufferStatusError)
                {
                    double const start = completed.GPUStartTime;
                    double const end = completed.GPUEndTime;
                    if (start > 0.0 and end >= start)
                        duration->store(static_cast<float>((end - start) * 1000.0));
                    return;
                }
                char const *message = completed.error
                    ? completed.error.localizedDescription.UTF8String
                    : "unknown error";
                log::error("MetalFX command failed: {}", message);
                state->failed.store(true);
                // Let the Vulkan submission waiting for it go on; otherwise the frame hangs.
                doneEvent.signaledValue = std::max<uint64_t>(
                    doneEvent.signaledValue, value);
            }];
            [buffer commit];
            return true;
        }
    };
    return submission;
}

} // namespace grphx::gfx

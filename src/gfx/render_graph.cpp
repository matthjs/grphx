#include "gfx/render_graph.hpp"

#include "core/log.hpp"

#include <tracy/Tracy.hpp>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <string>
#include <unordered_set>

namespace grphx::gfx
{

namespace
{

constexpr VkPipelineStageFlags2 kAllStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
constexpr VkAccessFlags2 kWriteAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

double threadSeconds()
{
    // Platform clock, unavailable platforms leave the measurement at zero.
#if defined(__APPLE__) || defined(__linux__)
    timespec stamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &stamp) == 0)
        return static_cast<double>(stamp.tv_sec) + static_cast<double>(stamp.tv_nsec) * 1e-9;
#endif
    return 0.0;
}

bool writes(Access access)
{
    switch (access)
    {
        case Access::StorageWrite:
        case Access::StorageReadWrite:
        case Access::ColorAttachment:
        case Access::DepthAttachment:
        case Access::TransferWrite:
            return true;
        default:
            return false;
    }
}

// The pipeline stages and memory accesses of one use.
struct Scope
{
    VkPipelineStageFlags2 stages = 0;
    VkAccessFlags2        access = 0;
};

Scope scopeOf(Access access, PassType type, bool image, bool reads)
{
    VkPipelineStageFlags2 const shaders = type == PassType::Graphics
        ? VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
        : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    switch (access)
    {
        case Access::Sampled:
            return {
                shaders,
                image ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
        case Access::StorageRead:
            return {shaders, VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
        case Access::StorageWrite:
            return {shaders, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        case Access::StorageReadWrite:
            return {
                shaders,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        case Access::ColorAttachment:
            return {
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                    (reads ? VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT : VK_ACCESS_2_NONE)};
        case Access::DepthAttachment:
            return {
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
        case Access::DepthRead:
            return {
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | shaders,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
        case Access::TransferRead:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        case Access::TransferWrite:
            return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        case Access::IndirectRead:
            return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
        case Access::HostRead:
            return {VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
        case Access::Present:
            return {VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE};
    }
    return {};
}

} // namespace

// --- PassBuilder ---

RenderGraph::PassBuilder::PassBuilder(RenderGraph &graph, uint32_t pass) :
    d_graph(graph),
    d_pass(pass)
{
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::read(ImageHandle image, Access access)
{
    return use(image.index, true, access, true, writes(access));
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::read(BufferHandle buffer, Access access)
{
    return use(buffer.index, false, access, true, writes(access));
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::modify(ImageHandle image, Access access)
{
    return use(image.index, true, access, true, true);
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::modify(BufferHandle buffer, Access access)
{
    return use(buffer.index, false, access, true, true);
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::write(ImageHandle image, Access access)
{
    return use(image.index, true, access, false, true);
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::write(BufferHandle buffer, Access access)
{
    return use(buffer.index, false, access, false, true);
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::async()
{
    d_graph.d_passes[d_pass].async = true;
    return *this;
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::sideEffects()
{
    d_graph.d_passes[d_pass].sideEffects = true;
    return *this;
}

RenderGraph::PassBuilder &
RenderGraph::PassBuilder::record(std::function<void(VkCommandBuffer)> record)
{
    d_graph.d_passes[d_pass].record = std::move(record);
    return *this;
}

RenderGraph::PassBuilder &RenderGraph::PassBuilder::external(ExternalSubmission submission)
{
    d_graph.d_passes[d_pass].external = std::move(submission);
    return *this;
}

RenderGraph::PassBuilder &
RenderGraph::PassBuilder::use(uint32_t resource, bool image, Access access, bool reads, bool writes)
{
    if (resource != ~0u) // an invalid handle: the resource doesn't exist this frame
        d_graph.d_passes[d_pass].uses.push_back({resource, image, access, reads, writes});
    return *this;
}

// --- RenderGraph ---

RenderGraph::RenderGraph(Context &context) :
    d_context(context)
{
    createQueue(
        d_queues[static_cast<size_t>(QueueType::Graphics)],
        context.graphicsQueue(),
        context.graphicsQueueFamily());
    d_hasAsyncQueue = context.computeQueue() != VK_NULL_HANDLE;
    if (d_hasAsyncQueue)
        createQueue(
            d_queues[static_cast<size_t>(QueueType::AsyncCompute)],
            context.computeQueue(),
            context.computeQueueFamily());
    // On by default only with a compute-only queue family: separate hardware queues that can fill
    // idle units. Another family of the same kind (e.g. MoltenVK's) measured slower here.
    d_options.asyncCompute = d_hasAsyncQueue and context.computeDedicated();
}

// Only Vulkan calls; if those throw during shutdown there is nothing left to recover.
// NOLINTNEXTLINE(bugprone-exception-escape)
RenderGraph::~RenderGraph()
{
    d_context.waitIdle();
    for (QueueContext &queue : d_queues)
        destroyQueue(queue);
}

void RenderGraph::createQueue(QueueContext &queue, VkQueue handle, uint32_t family)
{
    VkDevice const device = d_context.device();
    queue.queue = handle;
    queue.family = family;

    // Timeline semaphore: each submission signals the next value.
    VkSemaphoreTypeCreateInfo timelineInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0};
    VkSemaphoreCreateInfo semaphoreInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timelineInfo};
    VK_CHECK(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &queue.timeline));

    for (VkCommandPool &pool : queue.pools)
    {
        VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = family};
        VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &pool));
    }

    VkQueryPoolCreateInfo queryInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2 * kMaxPasses * kFramesInFlight};
    VK_CHECK(vkCreateQueryPool(device, &queryInfo, nullptr, &queue.timestamps));
}

void RenderGraph::destroyQueue(QueueContext &queue)
{
    VkDevice const device = d_context.device();
    for (VkCommandPool pool : queue.pools)
        if (pool)
            vkDestroyCommandPool(device, pool, nullptr);
    if (queue.timestamps)
        vkDestroyQueryPool(device, queue.timestamps, nullptr);
    if (queue.timeline)
        vkDestroySemaphore(device, queue.timeline, nullptr);
    queue = {};
}

uint32_t RenderGraph::family(QueueType queue) const
{
    return d_queues[static_cast<size_t>(queue)].family;
}

void RenderGraph::waitForSlot(uint32_t slot)
{
    TimingSlot const &frame = d_timing[slot];
    if (not frame.submitted)
        return;
    ZoneScopedN("Wait for GPU");
    std::array<VkSemaphore, kQueueCount> semaphores{};
    std::array<uint64_t, kQueueCount> values{};
    uint32_t count = 0;
    for (size_t idx = 0; idx != kQueueCount; ++idx)
    {
        if (not d_queues[idx].timeline or frame.lastValue[idx] == 0)
            continue;
        semaphores[count] = d_queues[idx].timeline;
        values[count] = frame.lastValue[idx];
        ++count;
    }
    VkSemaphoreWaitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = count,
        .pSemaphores = semaphores.data(),
        .pValues = values.data()};
    VK_CHECK(vkWaitSemaphores(d_context.device(), &waitInfo, UINT64_MAX));
}

void RenderGraph::waitIdle()
{
    for (uint32_t slot = 0; slot != kFramesInFlight; ++slot)
        waitForSlot(slot);
}

void RenderGraph::readTimings(uint32_t slot)
{
    TimingSlot &frame = d_timing[slot];
    if (not frame.submitted)
        return;
    float const toMs = d_context.properties().limits.timestampPeriod / 1e6f;
    // Slots retire in queue order. Read the contiguous range once per queue instead of
    // entering the driver for every pass. Query counts belong to the retired slot.
    std::array<std::array<uint64_t, 2uz * kMaxPasses>, kQueueCount> stamps{};
    uint32_t const base = slot * 2 * kMaxPasses;
    uint64_t first = UINT64_MAX;
    uint64_t last = 0;
    for (size_t idx = 0; idx != kQueueCount; ++idx)
    {
        uint32_t const count = frame.queryCounts[idx];
        if (count == 0)
            continue;
        VkResult const result = vkGetQueryPoolResults(
            d_context.device(),
            d_queues[idx].timestamps,
            base,
            count,
            sizeof(stamps[idx]),
            stamps[idx].data(),
            sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT);
        if (result != VK_SUCCESS)
        {
            if (result != VK_NOT_READY)
                VK_CHECK(result);
            frame.queryCounts[idx] = 0;
            continue;
        }
        for (size_t query = 0; query < count; query += 2)
        {
            first = std::min(first, stamps[idx][query]);
            last = std::max(last, stamps[idx][query + 1]);
        }
    }
    d_gpuFrameMs = last > first ? static_cast<float>(last - first) * toMs : 0.0f;
    d_externalMs = frame.externalMs ? frame.externalMs->load() : 0.0f;
    d_timings.clear();
    for (size_t idx = 0; idx != frame.names.size(); ++idx)
    {
        auto const queue = static_cast<size_t>(frame.queues[idx]);
        uint32_t const query = frame.firstQuery[idx] - base;
        float ms = 0.0f;
        if (query < frame.queryCounts[queue])
            ms = static_cast<float>(stamps[queue][query + 1] - stamps[queue][query]) * toMs;
        d_timings.push_back({frame.names[idx], ms, frame.queues[idx] == QueueType::AsyncCompute});
    }
    if (frame.externalMs)
        d_timings.push_back({"External upscale", d_externalMs});
}

void RenderGraph::beginFrame(uint32_t slot)
{
    d_slot = slot;
    waitForSlot(slot);
    readTimings(slot);
    for (QueueContext &queue : d_queues)
    {
        if (not queue.queue)
            continue;
        VK_CHECK(vkResetCommandPool(d_context.device(), queue.pools[slot], 0));
        queue.nextBuffer = 0;
        queue.queries = 0;
        queue.queriesReset = false;
        queue.open = VK_NULL_HANDLE;
        queue.waits.clear();
        queue.externalWaits.clear();
    }
    TimingSlot &timing = d_timing[slot];
    timing.names.clear();
    timing.queues.clear();
    timing.firstQuery.clear();
    timing.externalMs.reset();
    timing.submitted = false;
    restart();
}

void RenderGraph::restart()
{
    d_passes.clear();
    d_images.clear();
    d_buffers.clear();
    d_swapchainImage = {};
    d_acquireWaited = false;
    d_compiled = false;
}

ImageHandle RenderGraph::importImage(char const *name, ImageDesc const &desc)
{
    auto const key = reinterpret_cast<uint64_t>(desc.image);
    if (not d_states.contains(key) and desc.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED)
    {
        State initial;
        initial.layout = desc.initialLayout;
        initial.owned = true; // filled on the graphics queue (an upload)
        d_states.emplace(key, initial);
    }
    d_images.push_back({desc, name});
    return {static_cast<uint32_t>(d_images.size() - 1)};
}

BufferHandle RenderGraph::importBuffer(char const *name, BufferDesc const &desc)
{
    d_buffers.push_back({desc, name});
    return {static_cast<uint32_t>(d_buffers.size() - 1)};
}

ImageHandle RenderGraph::importSwapchain(VkImage image, VkSemaphore acquired, VkSemaphore finished)
{
    // A freshly acquired image: whatever it held is gone, and writing it must wait for the
    // acquisition, which the first use's submission waits for at the colour output stage.
    State fresh;
    fresh.writeStages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    d_states[reinterpret_cast<uint64_t>(image)] = fresh;
    d_acquired = acquired;
    d_finished = finished;
    d_swapchainImage = importImage("Swapchain", {.image = image});
    return d_swapchainImage;
}

RenderGraph::PassBuilder RenderGraph::addPass(char const *name, PassType type)
{
    d_passes.push_back({.name = name, .type = type});
    return {*this, static_cast<uint32_t>(d_passes.size() - 1)};
}

void RenderGraph::forget(VkImage image)
{
    d_states.erase(reinterpret_cast<uint64_t>(image));
}

void RenderGraph::forget(VkBuffer buffer)
{
    d_states.erase(reinterpret_cast<uint64_t>(buffer));
}

uint64_t RenderGraph::handleOf(Use const &use) const
{
    if (use.image)
        return reinterpret_cast<uint64_t>(d_images[use.resource].desc.image);
    return reinterpret_cast<uint64_t>(d_buffers[use.resource].desc.buffer);
}

VkImageLayout RenderGraph::sampledLayout(bool storage) const
{
    if (unifiedLayouts() or storage)
        return VK_IMAGE_LAYOUT_GENERAL;
    return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

VkImageLayout RenderGraph::depthReadLayout() const
{
    return unifiedLayouts() ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
}

VkImageLayout RenderGraph::targetLayout(Use const &use) const
{
    if (use.access == Access::Present)
        return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    if (unifiedLayouts())
        return VK_IMAGE_LAYOUT_GENERAL;
    switch (use.access)
    {
        case Access::Sampled:
            return sampledLayout(d_images[use.resource].desc.storage);
        case Access::ColorAttachment:
            return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case Access::DepthAttachment:
            return VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        case Access::DepthRead:
            return depthReadLayout();
        case Access::TransferRead:
            return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case Access::TransferWrite:
            return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        default:
            return VK_IMAGE_LAYOUT_GENERAL;
    }
}

VkImageLayout RenderGraph::layout(ImageHandle image) const
{
    return layout(d_images[image.index].desc.image);
}

VkImageLayout RenderGraph::layout(VkImage image) const
{
    auto const found = d_states.find(reinterpret_cast<uint64_t>(image));
    return found == d_states.end() ? VK_IMAGE_LAYOUT_UNDEFINED : found->second.layout;
}

// Marks the passes whose results are used: walking backwards, a pass is needed if it has side
// effects, writes something kept beyond the frame, or writes what a needed pass reads.
void RenderGraph::cull()
{
    std::unordered_set<uint64_t> wanted; // resources a later needed pass reads
    for (size_t idx = d_passes.size(); idx-- != 0;)
    {
        Pass &pass = d_passes[idx];
        bool needed = pass.sideEffects or not d_options.cullPasses;
        for (Use const &use : pass.uses)
        {
            bool const persistent = use.image ? d_images[use.resource].desc.persistent
                                              : d_buffers[use.resource].desc.persistent;
            bool const swapchain = use.image and use.resource == d_swapchainImage.index;
            if (use.writes and (persistent or swapchain or wanted.contains(handleOf(use))))
                needed = true;
        }
        pass.needed = needed;
        if (not needed)
            continue;
        for (Use const &use : pass.uses) // a full overwrite ends the need for older contents
            if (use.writes and not use.reads)
                wanted.erase(handleOf(use));
        for (Use const &use : pass.uses)
            if (use.reads)
                wanted.insert(handleOf(use));
    }
}

// Combines a pass's declared uses per resource: stages and accesses add up, and a resource
// used in two different layouts (e.g. sampled and written by blits) gets GENERAL.
void RenderGraph::combineUses(Pass &pass) const
{
    pass.resources.clear();
    for (Use const &use : pass.uses)
    {
        Scope const scope = scopeOf(use.access, pass.type, use.image, use.reads);
        VkImageLayout const layout = use.image ? targetLayout(use) : VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t const handle = handleOf(use);
        auto const same = std::ranges::find_if(
            pass.resources,
            [&](Resource const &resource)
            { return resource.handle == handle and resource.image == use.image; });
        if (same == pass.resources.end())
        {
            pass.resources.push_back(
                {.handle = handle,
                 .index = use.resource,
                 .image = use.image,
                 .reads = use.reads,
                 .writes = use.writes,
                 .stages = scope.stages,
                 .access = scope.access,
                 .layout = layout});
            continue;
        }
        same->stages |= scope.stages;
        same->access |= scope.access;
        same->reads = same->reads or use.reads;
        same->writes = same->writes or use.writes;
        if (same->layout != layout)
            same->layout = VK_IMAGE_LAYOUT_GENERAL;
    }
}

// Links every resource use to the next needed pass that uses it, so a pass can hand what it
// made to another queue right after making it.
void RenderGraph::linkNextUses()
{
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> last; // pass, resource
    for (uint32_t passIndex = 0; passIndex != d_passes.size(); ++passIndex)
    {
        Pass &pass = d_passes[passIndex];
        if (not pass.needed)
            continue;
        for (uint32_t idx = 0; idx != pass.resources.size(); ++idx)
        {
            Resource const &resource = pass.resources[idx];
            auto const found = last.find(resource.handle);
            if (found != last.end())
            {
                Resource &previous = d_passes[found->second.first].resources[found->second.second];
                previous.nextPass = passIndex;
                previous.nextResource = idx;
            }
            last[resource.handle] = {passIndex, idx};
        }
    }
}

void RenderGraph::compile()
{
    if (d_compiled)
        return;
    cull();
    bool const async = d_hasAsyncQueue and d_options.asyncCompute;
    for (Pass &pass : d_passes)
    {
        // Images sharing memory stay on one queue: nothing would order their uses otherwise.
        bool const shares = std::ranges::any_of(
            pass.uses,
            [&](Use const &use) { return use.image and d_images[use.resource].desc.transient; });
        pass.queue = async and pass.async and pass.type == PassType::Compute and not shares
            ? QueueType::AsyncCompute
            : QueueType::Graphics;
        combineUses(pass);
    }
    linkNextUses();
    d_compiled = true;
}

std::vector<std::pair<char const *, char const *>> RenderGraph::aliveTogether() const
{
    // Each transient image's first and last use, in pass order.
    std::vector<std::pair<uint32_t, uint32_t>> lifetime(d_images.size(), {~0u, 0});
    for (uint32_t passIndex = 0; passIndex != d_passes.size(); ++passIndex)
    {
        if (not d_passes[passIndex].needed)
            continue;
        for (Use const &use : d_passes[passIndex].uses)
        {
            if (not use.image or not d_images[use.resource].desc.transient)
                continue;
            auto &[first, last] = lifetime[use.resource];
            first = std::min(first, passIndex);
            last = std::max(last, passIndex);
        }
    }
    std::vector<std::pair<char const *, char const *>> together;
    for (size_t first = 0; first != d_images.size(); ++first)
    {
        for (size_t second = first + 1; second != d_images.size(); ++second)
        {
            auto const [aBegin, aEnd] = lifetime[first];
            auto const [bBegin, bEnd] = lifetime[second];
            if (aBegin == ~0u or bBegin == ~0u or aBegin > bEnd or bBegin > aEnd)
                continue;
            together.emplace_back(d_images[first].name, d_images[second].name);
        }
    }
    return together;
}

// The queue's open command buffer, started (with the frame's query reset) if there is none.
VkCommandBuffer RenderGraph::commandBuffer(QueueType type)
{
    QueueContext &queue = d_queues[static_cast<size_t>(type)];
    if (queue.open)
        return queue.open;
    std::vector<VkCommandBuffer> &buffers = queue.buffers[d_slot];
    if (queue.nextBuffer == buffers.size())
    {
        VkCommandBufferAllocateInfo allocInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = queue.pools[d_slot],
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1};
        VkCommandBuffer buffer = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateCommandBuffers(d_context.device(), &allocInfo, &buffer));
        buffers.push_back(buffer);
    }
    queue.open = buffers[queue.nextBuffer++];
    queue.openValue = queue.value + 1;
    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK_CHECK(vkBeginCommandBuffer(queue.open, &beginInfo));
    if (not queue.queriesReset)
    {
        vkCmdResetQueryPool(queue.open, queue.timestamps, d_slot * 2 * kMaxPasses, 2 * kMaxPasses);
        queue.queriesReset = true;
        if (not d_options.timePasses and type == QueueType::Graphics)
        {
            vkCmdWriteTimestamp2(
                queue.open,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                queue.timestamps,
                d_slot * 2 * kMaxPasses);
            queue.queries = 2;
        }
    }
    if (d_setup)
        d_setup(queue.open, type);
    return queue.open;
}

// Ends and submits the queue's open command buffer; it signals the queue's next timeline value.
void RenderGraph::submit(
    QueueType type, bool lastOfFrame, VkSemaphore extraSignal, uint64_t extraValue)
{
    QueueContext &queue = d_queues[static_cast<size_t>(type)];
    // Work outside Vulkan (MetalFX) that the commands in this submission read: wait for it on
    // the CPU. A Vulkan wait on a signal Metal produces would never be resolved as far as
    // validation can see.
    for (std::function<void()> const &wait : queue.externalWaits)
        wait();
    queue.externalWaits.clear();
    if (not queue.open)
        return;
    if (lastOfFrame and not d_options.timePasses)
        vkCmdWriteTimestamp2(queue.open, kAllStages, queue.timestamps, d_slot * 2 * kMaxPasses + 1);
    VK_CHECK(vkEndCommandBuffer(queue.open));

    std::vector<VkSemaphoreSubmitInfo> signals{
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = queue.timeline,
         .value = queue.openValue,
         .stageMask = kAllStages}};
    if (extraSignal != VK_NULL_HANDLE)
        signals.push_back(
            {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
             .semaphore = extraSignal,
             .value = extraValue,
             .stageMask = kAllStages});
    if (lastOfFrame and d_finished)
        signals.push_back(
            {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
             .semaphore = d_finished,
             .stageMask = kAllStages});
    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = queue.open};
    VkSubmitInfo2 submitInfo{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submitInfo.waitSemaphoreInfoCount = static_cast<uint32_t>(queue.waits.size());
    submitInfo.pWaitSemaphoreInfos = queue.waits.data();
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdInfo;
    submitInfo.signalSemaphoreInfoCount = static_cast<uint32_t>(signals.size());
    submitInfo.pSignalSemaphoreInfos = signals.data();
    double const cpuStart = d_options.measureSubmitCpu ? threadSeconds() : 0.0;
    auto const start = std::chrono::steady_clock::now();
    VK_CHECK(vkQueueSubmit2(queue.queue, 1, &submitInfo, VK_NULL_HANDLE));
    d_stats.submitMs +=
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();

    double const cpuEnd = d_options.measureSubmitCpu ? threadSeconds() : 0.0;
    if (cpuStart > 0.0 and cpuEnd >= cpuStart)
        d_stats.submitCpuMs += static_cast<float>((cpuEnd - cpuStart) * 1000.0);
    queue.value = queue.openValue;
    queue.open = VK_NULL_HANDLE;
    queue.waits.clear();
    ++d_stats.submits;
}

// A barrier on the whole of a resource, with no stages or layouts filled in yet.
VkImageMemoryBarrier2 RenderGraph::imageBarrier(Resource const &resource) const
{
    VkImageMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = d_images[resource.index].desc.image;
    barrier.subresourceRange = {
        d_images[resource.index].desc.aspect,
        0,
        VK_REMAINING_MIP_LEVELS,
        0,
        VK_REMAINING_ARRAY_LAYERS};
    return barrier;
}

VkBufferMemoryBarrier2 RenderGraph::bufferBarrier(Resource const &resource) const
{
    VkBufferMemoryBarrier2 barrier{.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = d_buffers[resource.index].desc.buffer;
    barrier.size = VK_WHOLE_SIZE;
    return barrier;
}

// For the resources another queue used last: makes sure that work is submitted and lets this
// pass's submission wait for it (one wait per queue). When the contents matter and the queues
// are in different families, ownership moves too: released by the other queue (right after its
// pass, see releaseEarly, or now if that wasn't possible) and acquired here.
void RenderGraph::waitForOtherQueues(
    Pass &pass,
    std::vector<VkImageMemoryBarrier2> &images,
    std::vector<VkBufferMemoryBarrier2> &buffers,
    std::vector<bool> &acquired)
{
    QueueType const to = pass.queue;
    std::array<std::vector<VkImageMemoryBarrier2>, kQueueCount> lateImages;
    std::array<std::vector<VkBufferMemoryBarrier2>, kQueueCount> lateBuffers;
    std::vector<size_t> crossing;
    for (size_t idx = 0; idx != pass.resources.size(); ++idx)
    {
        Resource const &resource = pass.resources[idx];
        State &state = d_states[resource.handle];
        if (state.queue == to or (state.submission == 0 and not state.owned))
            continue;
        crossing.push_back(idx);
        QueueType const from = state.queue;
        if (not resource.reads or not state.owned or family(from) == family(to))
            continue;
        // Ownership transfer: release (if not done yet) and acquire with the same layouts.
        if (not state.released)
        {
            state.releasedFrom = state.layout;
            state.releasedLayout = resource.layout;
        }
        auto const queueIndex = static_cast<size_t>(from);
        if (resource.image)
        {
            VkImageMemoryBarrier2 barrier = imageBarrier(resource);
            barrier.oldLayout = state.releasedFrom;
            barrier.newLayout = state.releasedLayout;
            barrier.srcQueueFamilyIndex = family(from);
            barrier.dstQueueFamilyIndex = family(to);
            if (not state.released)
            {
                VkImageMemoryBarrier2 release = barrier;
                release.srcStageMask = state.writeStages | state.readStages;
                release.srcAccessMask = state.writeAccess;
                lateImages[queueIndex].push_back(release);
            }
            barrier.dstStageMask = resource.stages;
            barrier.dstAccessMask = resource.access;
            images.push_back(barrier);
        }
        else
        {
            VkBufferMemoryBarrier2 barrier = bufferBarrier(resource);
            barrier.srcQueueFamilyIndex = family(from);
            barrier.dstQueueFamilyIndex = family(to);
            if (not state.released)
            {
                VkBufferMemoryBarrier2 release = barrier;
                release.srcStageMask = state.writeStages | state.readStages;
                release.srcAccessMask = state.writeAccess;
                lateBuffers[queueIndex].push_back(release);
            }
            barrier.dstStageMask = resource.stages;
            barrier.dstAccessMask = resource.access;
            buffers.push_back(barrier);
        }
        acquired[idx] = true;
        ++d_stats.queueTransfers;
    }
    if (crossing.empty())
        return;

    // Late releases, batched per queue: in that queue's open (or a new) command buffer.
    for (size_t queueIndex = 0; queueIndex != kQueueCount; ++queueIndex)
    {
        if (lateImages[queueIndex].empty() and lateBuffers[queueIndex].empty())
            continue;
        auto const from = static_cast<QueueType>(queueIndex);
        VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = static_cast<uint32_t>(lateImages[queueIndex].size());
        dependency.pImageMemoryBarriers = lateImages[queueIndex].data();
        dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(lateBuffers[queueIndex].size());
        dependency.pBufferMemoryBarriers = lateBuffers[queueIndex].data();
        vkCmdPipelineBarrier2(commandBuffer(from), &dependency);
        ++d_stats.barriers;
        d_stats.imageBarriers +=
            dependency.imageMemoryBarrierCount + dependency.bufferMemoryBarrierCount;
        for (size_t idx : crossing)
        {
            State &state = d_states[pass.resources[idx].handle];
            if (state.queue == from and acquired[idx])
                state.submission = d_queues[queueIndex].openValue;
        }
    }

    // What to wait for on each other queue: nothing this queue already waits for (a wait covers
    // all later work on the queue). Waits for work the GPU already finished still go in (they
    // make its writes visible here) but cost nothing, so they don't need a submission of their
    // own.
    QueueContext &queue = d_queues[static_cast<size_t>(to)];
    std::array<uint64_t, kQueueCount> waitFor{};
    for (size_t idx : crossing)
    {
        State const &state = d_states[pass.resources[idx].handle];
        auto const queueIndex = static_cast<size_t>(state.queue);
        if (state.submission > queue.waited[queueIndex])
            waitFor[queueIndex] = std::max(waitFor[queueIndex], state.submission);
    }
    bool stalls = false;
    for (size_t queueIndex = 0; queueIndex != kQueueCount; ++queueIndex)
    {
        QueueContext const &source = d_queues[queueIndex];
        if (waitFor[queueIndex] == 0)
            continue;
        uint64_t reached = 0;
        if (waitFor[queueIndex] <= source.value)
            VK_CHECK(vkGetSemaphoreCounterValue(d_context.device(), source.timeline, &reached));
        stalls = stalls or waitFor[queueIndex] > reached;
        if (source.open and waitFor[queueIndex] == source.openValue) // still being recorded
            submit(static_cast<QueueType>(queueIndex), false);
    }
    // This queue's work so far shouldn't wait: if the wait may stall, it starts a submission.
    if (stalls)
        submit(to, false);
    commandBuffer(to);
    for (size_t queueIndex = 0; queueIndex != kQueueCount; ++queueIndex)
    {
        if (waitFor[queueIndex] == 0)
            continue;
        queue.waits.push_back(
            {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
             .semaphore = d_queues[queueIndex].timeline,
             .value = waitFor[queueIndex],
             .stageMask = kAllStages});
        queue.waited[queueIndex] = waitFor[queueIndex];
    }
    resetCrossing(pass, crossing, acquired);
}

// On the new queue the crossing resources start clean: the semaphore ordered everything before.
void RenderGraph::resetCrossing(
    Pass const &pass, std::vector<size_t> const &crossing, std::vector<bool> const &acquired)
{
    for (size_t idx : crossing)
    {
        Resource const &resource = pass.resources[idx];
        State &state = d_states[resource.handle];
        State fresh;
        if (acquired[idx])
            fresh.layout = state.releasedLayout;
        else
            fresh.layout = resource.reads ? state.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        fresh.queue = pass.queue;
        fresh.owned = acquired[idx];
        state = fresh;
    }
}

// Hands this pass's results to the queue of their next user, if that's another queue family
// and it reads them: the release barrier goes right after the pass, in the same submission.
void RenderGraph::releaseEarly(Pass const &pass, VkCommandBuffer cmd)
{
    std::vector<VkImageMemoryBarrier2> images;
    std::vector<VkBufferMemoryBarrier2> buffers;
    for (Resource const &resource : pass.resources)
    {
        if (resource.nextPass == ~0u)
            continue;
        Pass const &next = d_passes[resource.nextPass];
        Resource const &nextUse = next.resources[resource.nextResource];
        if (next.queue == pass.queue or family(next.queue) == family(pass.queue) or
            not nextUse.reads)
            continue;
        State &state = d_states[resource.handle];
        state.released = true;
        state.releasedFrom = state.layout;
        state.releasedLayout = nextUse.layout;
        if (resource.image)
        {
            VkImageMemoryBarrier2 release = imageBarrier(resource);
            release.srcStageMask = resource.stages;
            release.srcAccessMask = resource.access & kWriteAccess;
            release.oldLayout = state.releasedFrom;
            release.newLayout = state.releasedLayout;
            release.srcQueueFamilyIndex = family(pass.queue);
            release.dstQueueFamilyIndex = family(next.queue);
            images.push_back(release);
            continue;
        }
        VkBufferMemoryBarrier2 release = bufferBarrier(resource);
        release.srcStageMask = resource.stages;
        release.srcAccessMask = resource.access & kWriteAccess;
        release.srcQueueFamilyIndex = family(pass.queue);
        release.dstQueueFamilyIndex = family(next.queue);
        buffers.push_back(release);
    }
    if (images.empty() and buffers.empty())
        return;
    VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = static_cast<uint32_t>(images.size());
    dependency.pImageMemoryBarriers = images.data();
    dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(buffers.size());
    dependency.pBufferMemoryBarriers = buffers.data();
    vkCmdPipelineBarrier2(cmd, &dependency);
    ++d_stats.barriers;
    d_stats.imageBarriers += static_cast<uint32_t>(images.size() + buffers.size());
}

// Warns (once per resource) when a pass reads what nothing wrote earlier in the frame: it would
// see stale or undefined contents.
void RenderGraph::validate(Pass const &pass) const
{
    static std::unordered_set<std::string> warned;
    for (Use const &use : pass.uses)
    {
        if (not use.reads or use.access == Access::Present)
            continue;
        bool const persistent = use.image ? d_images[use.resource].desc.persistent
                                          : d_buffers[use.resource].desc.persistent;
        if (persistent)
            continue;
        bool written = false;
        for (Pass const &earlier : d_passes)
        {
            if (&earlier == &pass)
                break;
            if (not earlier.needed)
                continue;
            for (Use const &other : earlier.uses)
                if (other.writes and other.image == use.image and handleOf(other) == handleOf(use))
                    written = true;
        }
        char const *name = use.image ? d_images[use.resource].name : d_buffers[use.resource].name;
        if (not written and warned.insert(std::string(pass.name) + name).second)
            log::warn("Render graph: '{}' reads '{}' before anything wrote it", pass.name, name);
    }
}

void RenderGraph::recordPass(uint32_t passIndex)
{
    Pass &pass = d_passes[passIndex];
    QueueType const queueType = pass.queue;
    QueueContext &queue = d_queues[static_cast<size_t>(queueType)];

    std::vector<VkImageMemoryBarrier2> images;
    std::vector<VkBufferMemoryBarrier2> buffers;
    std::vector<bool> acquired(pass.resources.size(), false);
    waitForOtherQueues(pass, images, buffers, acquired);

    // The swapchain image: its first use waits for the acquisition, in a submission of its own
    // so the work before it doesn't wait.
    bool const swapchain = std::ranges::any_of(
        pass.resources,
        [&](Resource const &resource)
        {
            return resource.image and
                resource.handle ==
                reinterpret_cast<uint64_t>(d_images[d_swapchainImage.index].desc.image);
        });
    if (swapchain and d_acquired and not d_acquireWaited)
    {
        submit(queueType, false);
        commandBuffer(queueType);
        queue.waits.push_back(
            {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
             .semaphore = d_acquired,
             .stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT});
        d_acquireWaited = true;
    }

    // Barriers within this queue: one global memory barrier for every dependency, plus an
    // image barrier for each layout transition.
    VkMemoryBarrier2 global{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    if (d_options.fullBarriers) // debug: wait for everything before, make all writes visible
    {
        global.srcStageMask = kAllStages;
        global.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        global.dstStageMask = kAllStages;
        global.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
    for (size_t idx = 0; idx != pass.resources.size(); ++idx)
    {
        Resource const &resource = pass.resources[idx];
        State &current = d_states[resource.handle];
        // An image whose memory other images used meanwhile starts over from UNDEFINED, even in
        // the same layout: that lets the driver reset what it keeps per image (e.g. compression).
        bool const reinitialise = resource.image and resource.writes and not resource.reads and
            not d_images[resource.index].desc.aliases.empty();
        bool const transition = resource.image and not acquired[idx] and
            (current.layout != resource.layout or reinitialise);
        VkPipelineStageFlags2 srcStages = 0;
        VkAccessFlags2 srcAccess = 0;
        if (resource.writes or transition) // wait for earlier reads too (write after read)
        {
            srcStages = current.writeStages | current.readStages;
            srcAccess = current.writeAccess;
        }
        else if (
            (resource.stages & ~current.visibleStages) != 0 or
            (resource.access & ~current.visibleAccess) != 0)
        {
            srcStages = current.writeStages;
            srcAccess = current.writeAccess;
        }
        if (resource.image and resource.writes and not resource.reads)
        {
            // Its memory was last used by the images it shares it with: wait for those too.
            for (VkImage const alias : d_images[resource.index].desc.aliases)
            {
                auto const other = d_states.find(reinterpret_cast<uint64_t>(alias));
                if (other == d_states.end())
                    continue;
                srcStages |= other->second.writeStages | other->second.readStages;
                srcAccess |= other->second.writeAccess;
            }
        }

        if (transition)
        {
            VkImageMemoryBarrier2 barrier = imageBarrier(resource);
            barrier.srcStageMask = d_options.fullBarriers ? kAllStages : srcStages;
            barrier.srcAccessMask = srcAccess;
            barrier.dstStageMask = resource.stages;
            barrier.dstAccessMask = resource.access;
            barrier.oldLayout = resource.reads ? current.layout : VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = resource.layout;
            images.push_back(barrier);
        }
        else if (srcStages != 0 and not d_options.fullBarriers)
        {
            global.srcStageMask |= srcStages;
            global.srcAccessMask |= srcAccess;
            global.dstStageMask |= resource.stages;
            global.dstAccessMask |= resource.access;
        }

        // What the resource looks like after this pass.
        if (resource.writes)
        {
            current.writeStages = resource.stages;
            current.writeAccess = resource.access & kWriteAccess;
            current.readStages = resource.reads ? resource.stages : 0;
            current.visibleStages = 0;
            current.visibleAccess = 0;
        }
        else
        {
            if (transition or acquired[idx]) // later users wait for the transition
            {
                current.writeStages = resource.stages;
                current.writeAccess = 0;
            }
            current.readStages |= resource.stages;
            current.visibleStages |= resource.stages;
            current.visibleAccess |= resource.access;
        }
        if (resource.image)
            current.layout = resource.layout;
        current.queue = queueType;
        current.owned = true;
        current.released = false;
    }

    VkCommandBuffer const cmd = commandBuffer(queueType);
    for (Resource const &resource : pass.resources)
        d_states[resource.handle].submission = queue.openValue;
    if (global.srcStageMask != 0 or not images.empty() or not buffers.empty())
    {
        VkDependencyInfo dependency{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = global.srcStageMask != 0 ? 1 : 0;
        dependency.pMemoryBarriers = &global;
        dependency.imageMemoryBarrierCount = static_cast<uint32_t>(images.size());
        dependency.pImageMemoryBarriers = images.data();
        dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(buffers.size());
        dependency.pBufferMemoryBarriers = buffers.data();
        vkCmdPipelineBarrier2(cmd, &dependency);
        ++d_stats.barriers;
        d_stats.imageBarriers += static_cast<uint32_t>(images.size() + buffers.size());
    }

    if (pass.external)
    {
        // The work is not Vulkan's: hand everything recorded so far to the GPU, start the other
        // API's work once that is done, and make the queue's next submission wait for it.
        submit(queueType, false, pass.external->ready, pass.external->readyValue);
        d_timing[d_slot].externalMs = pass.external->gpuMs;
        if (not pass.external->encode())
            log::error("External pass '{}' could not start its work", pass.name);
        if (pass.external->done)
            queue.waits.push_back(
                {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                 .semaphore = pass.external->done,
                 .value = pass.external->doneValue,
                 .stageMask = kAllStages});
        else if (pass.external->wait)
            queue.externalWaits.push_back(pass.external->wait);
        return;
    }

    // Timestamps around the pass, if this queue can take them.
    TimingSlot &timing = d_timing[d_slot];
    bool const timed = d_options.timePasses and pass.record and
        queue.queries + 2 <= 2 * kMaxPasses and
        (queueType == QueueType::Graphics or d_context.computeTimestamps());
    uint32_t const firstQuery = d_slot * 2 * kMaxPasses + queue.queries;
    if (timed)
        vkCmdWriteTimestamp2(
            cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, queue.timestamps, firstQuery);
    if (pass.record)
    {
        ZoneScopedN("Record pass");
        ZoneText(pass.name, std::char_traits<char>::length(pass.name));
        pass.record(cmd);
    }
    if (timed)
    {
        vkCmdWriteTimestamp2(cmd, kAllStages, queue.timestamps, firstQuery + 1);
        queue.queries += 2;
    }
    if (d_options.timePasses and pass.record)
    {
        timing.names.push_back(pass.name);
        timing.queues.push_back(queueType);
        timing.firstQuery.push_back(timed ? firstQuery : ~0u);
    }
    releaseEarly(pass, cmd);
}

void RenderGraph::setCommandBufferSetup(std::function<void(VkCommandBuffer, QueueType)> setup)
{
    d_setup = std::move(setup);
}

void RenderGraph::execute()
{
    ZoneScoped;
    d_stats = {};
    compile();
    d_compiled = false;
    for (uint32_t idx = 0; idx != d_passes.size(); ++idx)
    {
        Pass const &pass = d_passes[idx];
        if (not pass.needed)
        {
            ++d_stats.culled;
            continue;
        }
        validate(pass);
        ++d_stats.passes;
        if (pass.queue == QueueType::AsyncCompute)
            ++d_stats.asyncPasses;
        recordPass(idx);
    }

    // The async queue first: the graphics queue's last submission ends the frame.
    submit(QueueType::AsyncCompute, false);
    submit(QueueType::Graphics, true);
    TimingSlot &timing = d_timing[d_slot];
    for (size_t idx = 0; idx != kQueueCount; ++idx)
    {
        timing.lastValue[idx] = d_queues[idx].value;
        timing.queryCounts[idx] = d_queues[idx].queries;
    }
    timing.submitted = true;
}

} // namespace grphx::gfx

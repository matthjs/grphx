#pragma once

#include "gfx/context.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace grphx::gfx
{

// How a pass uses an image or buffer. The render graph derives the pipeline stages, memory
// accesses and image layout from this; passes never place barriers between each other.
enum class Access : uint8_t
{
    Sampled,     // read through a texture, in any shader of the pass
    StorageRead, // storage image or buffer
    StorageWrite,
    StorageReadWrite,
    ColorAttachment, // rendered into
    DepthAttachment, // depth tested and written
    DepthRead,       // depth tested, not written; the pass's shaders may also sample it
    TransferRead,    // copy or blit source
    TransferWrite,   // copy, blit, fill or update destination
    IndirectRead,    // draw arguments
    HostRead,        // read by the CPU once the frame is done
    Present,         // handed to the display
};

// What a pass records; decides its shader stages and which queue may run it.
enum class PassType : uint8_t
{
    Graphics,
    Compute,
    Transfer,
};

enum class QueueType : uint8_t
{
    Graphics,
    AsyncCompute,
};

// Work another API does between two submissions (MetalFX through MoltenVK): the graph submits
// what came before it, which raises `ready`; then `encode` starts that work. The queue's next
// submission waits for it on the GPU through `done` (a timeline semaphore the other API raises to
// `doneValue`) if given, else by calling `wait` on the CPU, which stalls the CPU until the GPU has
// caught up, every frame.
struct ExternalSubmission
{
    VkSemaphore ready = VK_NULL_HANDLE;
    uint64_t    readyValue = 0;
    VkSemaphore done = VK_NULL_HANDLE;
    uint64_t    doneValue = 0;
    std::function<void()> wait;
    std::function<bool()> encode;
    std::shared_ptr<std::atomic<float>> gpuMs; // completion may arrive after slot retirement
};

struct ImageHandle
{
    uint32_t index = ~0u;
};

struct BufferHandle
{
    uint32_t index = ~0u;
};

// An image the graph tracks. The graph keeps its state (layout, last access, owning queue)
// between frames.
struct ImageDesc
{
    VkImage            image = VK_NULL_HANDLE;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool               storage = false;    // has storage usage: shaders sample it in GENERAL
    bool               persistent = false; // its contents are used again in a later frame
    // The layout the image is in the first time the graph sees it (e.g. an uploaded texture).
    VkImageLayout initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // Shares memory with other frame-local images (see TransientMemory): the graph reports
    // when it is alive together with them, and orders it after the images it overlaps.
    bool                     transient = false;
    std::span<VkImage const> aliases;
};

struct BufferDesc
{
    VkBuffer buffer = VK_NULL_HANDLE;
    bool     persistent = false;
};

// GPU time of one pass, measured with timestamp queries.
struct PassTiming
{
    char const *name;
    float       milliseconds;
    bool        async = false; // ran on the async compute queue
};

// Switches for comparing and debugging (dev mode).
struct RenderGraphOptions
{
    bool measureSubmitCpu = false; // per-thread clock only for frame logs
    bool timePasses = false;       // instrument individual passes in the developer panel
    bool asyncCompute = true;      // run passes marked async on the compute queue, if there is one
    bool cullPasses = true;        // skip passes whose results nothing uses
    bool fullBarriers = false;     // debug: a full barrier before every pass
    bool aliasing = true;          // frame-local images that are never alive together share memory
};

// What the last frame's graph did, for the dev panel.
struct RenderGraphStats
{
    uint32_t passes = 0;
    uint32_t culled = 0;
    uint32_t asyncPasses = 0;
    uint32_t barriers = 0;       // barrier commands (one per pass boundary that needs one)
    uint32_t imageBarriers = 0;  // layout transitions and queue ownership transfers in them
    uint32_t queueTransfers = 0;
    uint32_t submits = 0;
    float    submitCpuMs = 0.0f; // active time on the submitting thread, where supported
    float    submitMs = 0.0f;    // wall time inside vkQueueSubmit2, including driver waits
};

// The frame as a list of passes that declare which images and buffers they read and write.
// From those declarations the graph culls unused passes, places every barrier and layout
// transition, runs async compute passes on a second queue (with timeline semaphores and queue
// ownership transfers), and times each pass. Built anew every frame; resource states persist.
class RenderGraph
{
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr uint32_t kMaxPasses = 64;
    static constexpr size_t   kQueueCount = 2;

    struct Use
    {
        uint32_t resource;
        bool     image;
        Access   access;
        bool     reads;
        bool     writes;
    };

    // One resource as a pass uses it: its declared uses combined, and its next user this frame.
    struct Resource
    {
        uint64_t              handle = 0;     // VkImage or VkBuffer
        uint32_t              index = 0;      // into d_images or d_buffers
        bool                  image = false;
        bool                  reads = false;
        bool                  writes = false;
        VkPipelineStageFlags2 stages = 0;
        VkAccessFlags2        access = 0;
        VkImageLayout         layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint32_t              nextPass = ~0u; // to release it early to another queue
        uint32_t              nextResource = ~0u;
    };

    struct Pass
    {
        char const            *name;
        PassType               type;
        bool                   async = false;
        bool                   sideEffects = false;
        bool                   needed = true;
        QueueType              queue = QueueType::Graphics;
        std::vector<Use>       uses;
        std::vector<Resource>  resources; // compiled from the uses
        std::function<void(VkCommandBuffer)> record;
        std::optional<ExternalSubmission>
            external; // instead of `record`, work outside Vulkan
    };

    // Where a resource stands: its layout, the accesses not yet made visible, and who owns it.
    struct State
    {
        VkImageLayout         layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 writeStages = 0; // the last write
        VkAccessFlags2        writeAccess = 0;
        VkPipelineStageFlags2 readStages = 0; // reads since the last write
        VkPipelineStageFlags2 visibleStages = 0; // stages the last write is visible to
        VkAccessFlags2        visibleAccess = 0;
        QueueType             queue = QueueType::Graphics;
        uint64_t              submission = 0; // timeline value of the submission that used it
        bool                  owned = false; // used by a queue since its contents last mattered
        bool                  released = false; // released to another queue family, ...
        VkImageLayout         releasedLayout = VK_IMAGE_LAYOUT_UNDEFINED; // ... into this layout
        VkImageLayout         releasedFrom = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    struct ImageEntry
    {
        ImageDesc   desc;
        char const *name;
    };

    struct BufferEntry
    {
        BufferDesc  desc;
        char const *name;
    };

    // One queue: its timeline semaphore, and per frame slot a command pool and timestamp
    // queries.
    struct QueueContext
    {
        VkQueue                                                   queue = VK_NULL_HANDLE;
        uint32_t                                                  family = 0;
        VkSemaphore                                               timeline = VK_NULL_HANDLE;
        uint64_t                                                  value = 0; // last value submitted
        VkQueryPool                                               timestamps = VK_NULL_HANDLE;
        std::array<VkCommandPool, kFramesInFlight>                pools{};
        std::array<std::vector<VkCommandBuffer>, kFramesInFlight> buffers;
        size_t                                                    nextBuffer = 0;
        // being recorded
        VkCommandBuffer open = VK_NULL_HANDLE;
        // it will signal this
        uint64_t openValue = 0;
        // for the open command buffer
        std::vector<VkSemaphoreSubmitInfo> waits;
        // Work outside Vulkan that must finish before the next submission starts (CPU
        // waits).
        std::vector<std::function<void()>> externalWaits;
        // What this queue already waits for, per other queue: work in order needs no more.
        std::array<uint64_t, kQueueCount> waited{};
        uint32_t                          queries = 0; // used this frame
        bool                              queriesReset = false;
    };

    // What one pass's timestamps were, read back two frames later.
    struct TimingSlot
    {
        std::vector<char const *> names;
        std::vector<QueueType>              queues;
        std::vector<uint32_t>               firstQuery;
        std::array<uint64_t, kQueueCount>   lastValue{}; // the frame is done at these values
        std::array<uint32_t, kQueueCount>   queryCounts{};
        std::shared_ptr<std::atomic<float>> externalMs;
        bool                                submitted = false;
    };

    Context                               &d_context;
    RenderGraphOptions                     d_options;
    std::array<QueueContext, kQueueCount>  d_queues;
    bool                                   d_hasAsyncQueue = false;
    uint32_t                               d_slot = 0;

    std::vector<Pass>                   d_passes;
    std::vector<ImageEntry>             d_images;
    std::vector<BufferEntry>            d_buffers;
    std::unordered_map<uint64_t, State> d_states; // by VkImage / VkBuffer handle, persistent

    // The swapchain image of this frame: waits for acquisition, signals when rendering
    // finished.
    ImageHandle d_swapchainImage;
    VkSemaphore d_acquired = VK_NULL_HANDLE;
    VkSemaphore d_finished = VK_NULL_HANDLE;
    bool        d_acquireWaited = false;

    // Called on every command buffer the graph starts (e.g. to bind the bindless set).
    std::function<void(VkCommandBuffer, QueueType)> d_setup;

    std::array<TimingSlot, kFramesInFlight> d_timing;
    std::vector<PassTiming>                 d_timings;
    float                                   d_gpuFrameMs = 0.0f;
    float                                   d_externalMs = 0.0f;
    RenderGraphStats                        d_stats;
    bool                                    d_compiled = false;

    public:
        // Records the pass declarations; returned by addPass.
        class PassBuilder
        {
            RenderGraph &d_graph;
            uint32_t     d_pass;

            public:
                PassBuilder(RenderGraph &graph, uint32_t pass);

                // Uses whose previous contents matter (read, or read and write).
                PassBuilder &read(ImageHandle image, Access access);
                PassBuilder &read(BufferHandle buffer, Access access);
                PassBuilder &modify(ImageHandle image, Access access);
                PassBuilder &modify(BufferHandle buffer, Access access);
                // Overwrites: the previous contents are not needed.
                PassBuilder &write(ImageHandle image, Access access);
                PassBuilder &write(BufferHandle buffer, Access access);
                // May run on the async compute queue (compute passes only).
                PassBuilder &async();
                // Never culled (e.g. it writes timestamps or data the CPU reads).
                PassBuilder &sideEffects();
                PassBuilder &record(std::function<void(VkCommandBuffer)> record);
                // The pass's work happens outside Vulkan, between two submissions (MetalFX).
                PassBuilder &external(ExternalSubmission submission);

            private:
                PassBuilder &
                use(uint32_t resource, bool image, Access access, bool reads, bool writes);
        };

        explicit RenderGraph(Context &context);
        ~RenderGraph();
        RenderGraph(RenderGraph const &) = delete;
        RenderGraph &operator=(RenderGraph const &) = delete;

        // Waits until the GPU finished the frame that last used this slot, reads its timings,
        // and starts declaring a new frame.
        void beginFrame(uint32_t slot);
        ImageHandle importImage(char const *name, ImageDesc const &desc);
        BufferHandle importBuffer(char const *name, BufferDesc const &desc);
        // The acquired swapchain image: its first use waits for `acquired`, the frame's last
        // graphics submission signals `finished` for presentation.
        ImageHandle importSwapchain(VkImage image, VkSemaphore acquired, VkSemaphore finished);
        PassBuilder addPass(char const *name, PassType type);
        // Culls unused passes and links each resource to its next user (execute() does this if
        // it hasn't happened yet).
        void compile();
        // Which transient images the compiled frame keeps alive at the same time (by name).
        std::vector<std::pair<char const *, char const *>> aliveTogether() const;
        // Drops this frame's declarations to declare it again (e.g. after images were re-placed).
        void restart();
        // Places barriers, records every pass and submits the frame.
        void execute();
        void setCommandBufferSetup(std::function<void(VkCommandBuffer, QueueType)> setup);

        // The layout an image is in during the pass being recorded (for attachments and copies).
        VkImageLayout layout(ImageHandle image) const;
        VkImageLayout layout(VkImage image) const;
        // The layout shaders sample an image in, for its bindless descriptor.
        VkImageLayout sampledLayout(bool storage) const;
        // Forget an image or buffer about to be destroyed (its handle may be reused).
        void forget(VkImage image);
        void forget(VkBuffer buffer);
        // Waits for every submitted frame.
        void waitIdle();

        RenderGraphOptions &options() { return d_options; }
        bool hasAsyncQueue() const { return d_hasAsyncQueue; }
        bool unifiedLayouts() const { return d_context.unifiedImageLayouts(); }
        // The layout of a depth image a pass both tests against and samples (Access::DepthRead).
        VkImageLayout depthReadLayout() const;
        RenderGraphStats const &stats() const { return d_stats; }
        std::span<PassTiming const> timings() const { return d_timings; }
        // Elapsed GPU timeline, including gaps and any external upscale between submissions.
        float externalMs() const { return d_externalMs; }
        float gpuFrameMs() const { return d_gpuFrameMs; }

    private:
        void createQueue(QueueContext &queue, VkQueue handle, uint32_t family);
        void destroyQueue(QueueContext &queue);
        void waitForSlot(uint32_t slot);
        void readTimings(uint32_t slot);
        void cull();
        void combineUses(Pass &pass) const;
        void linkNextUses();
        VkCommandBuffer commandBuffer(QueueType queue);
        void submit(
            QueueType queue,
            bool lastOfFrame,
            VkSemaphore extraSignal = VK_NULL_HANDLE,
            uint64_t extraValue = 0);
        void recordPass(uint32_t passIndex);
        void waitForOtherQueues(
            Pass &pass,
            std::vector<VkImageMemoryBarrier2> &images,
            std::vector<VkBufferMemoryBarrier2> &buffers,
            std::vector<bool> &acquired);
        void resetCrossing(
            Pass const &pass,
            std::vector<size_t> const &crossing,
            std::vector<bool> const &acquired);
        void releaseEarly(Pass const &pass, VkCommandBuffer cmd);
        void validate(Pass const &pass) const;
        VkImageLayout targetLayout(Use const &use) const;
        uint64_t handleOf(Use const &use) const;
        VkImageMemoryBarrier2 imageBarrier(Resource const &resource) const;
        VkBufferMemoryBarrier2 bufferBarrier(Resource const &resource) const;
        uint32_t family(QueueType queue) const;
};

} // namespace grphx::gfx

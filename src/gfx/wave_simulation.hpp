#pragma once

#include "gfx/bindless.hpp"
#include "gfx/context.hpp"
#include "gfx/render_settings.hpp"

#include <glm/glm.hpp>

#include <array>
#include <span>
#include <vector>

namespace grphx::gfx
{

// The compute pipelines of shaders/waves.slang, built with the renderer's other pipelines.
struct WavePipelines
{
    VkPipeline initial = VK_NULL_HANDLE;
    VkPipeline spectrum = VK_NULL_HANDLE;
    VkPipeline fft = VK_NULL_HANDLE;
    VkPipeline assemble = VK_NULL_HANDLE;
    VkPipeline ripples = VK_NULL_HANDLE;
};

// Something that disturbs the water: an upright capsule, or a sphere when height = 2 radius.
struct WaterBody
{
    glm::vec3 base{0.0f}; // lowest point
    float     height = 0.0f;
    float     radius = 0.0f;
};

// What the water shader samples: bindless texture arrays, and where the ripple field lies.
struct WaveTextures
{
    uint32_t  displacement = 0; // one layer per cascade
    uint32_t  derivatives = 0;
    uint32_t  moments = 0;
    uint32_t  ripples = 0;      // three layers: two past states and the newest
    glm::vec4 rippleArea{0.0f}; // xy: corner (x, z), z: size (m), w: layer of the newest state
    glm::vec3 scales{0.0f};     // 1 / tile size of each cascade
};

// Waves on the lake, simulated on the GPU every frame (shaders/waves.slang): wind waves from an
// FFT in three cascades, and a ripple field that follows the player and records the wakes of
// everything moving through the water.
class WaveSimulation
{
    static constexpr uint32_t kSize = 256;         // FFT texels per side (fixed in the shader)
    static constexpr uint32_t kCascades = 3;
    static constexpr uint32_t kMips = 9;           // 256 down to 1
    static constexpr uint32_t kRippleSize = 256;
    static constexpr float    kRippleArea = 32.0f; // metres around the player
    static constexpr size_t   kMaxBodies = 32;
    static constexpr float kRippleStep = 1.0f / 120.0f; // seconds per ripple step
    static constexpr float                        kRippleSpeed = 1.0f; // m/s
    static constexpr std::array<float, kCascades> kTileSizes{57.0f, 16.3f, 4.66f};

    struct Push // must match WavePush in shaders/waves.slang
    {
        uint32_t        source;
        uint32_t        target;
        uint32_t        size;
        uint32_t        aux;
        glm::vec4       wind;
        glm::vec4       tiles;
        glm::vec4       shape;
        glm::vec4       ripples;
        glm::vec4       shift;
        VkDeviceAddress bodies;
        uint32_t        bodyCount;
        float           level;
        glm::vec4       area;
    };

    struct GpuBody // must match Body in shaders/waves.slang
    {
        glm::vec4 base;   // xyz: lowest point, w: radius
        glm::vec4 motion; // xyz: velocity, w: height
    };

    Context                  &d_context;
    Bindless                 &d_bindless;
    std::vector<VkImageView>  d_layerViews; // storage views of single layers

    Image                   d_initial;            // h0(k), one layer per cascade
    std::array<Image, 2>    d_spectrum;           // FFT ping-pong, two layers per cascade
    Image                   d_displacement;       // mipmapped outputs, one layer per cascade
    Image                   d_derivatives;
    Image                   d_moments;
    Image                   d_ripples;            // three states of the ripple field
    uint32_t                d_initialStorage = 0; // first of consecutive storage slots
    uint32_t                d_initialTexture = 0;
    std::array<uint32_t, 2> d_spectrumStorage{};
    std::array<uint32_t, 2> d_spectrumTexture{};
    uint32_t                d_outputStorage = 0;  // displacement, derivatives, moments layers
    uint32_t                d_rippleStorage = 0;
    WaveTextures            d_textures;

    bool d_cleared = false;
    // speed, direction, fetch the spectrum was built for
    glm::vec3              d_spectrumWind{-1.0f};
    bool                   d_rebuildSpectrum = true;
    Push                   d_windPush{};         // this frame's work, planned by update()
    std::vector<Push>      d_rippleSteps;
    float                  d_lastTime = -1.0f;
    float                  d_rippleClock = 0.0f; // simulated ripple time not yet stepped
    uint32_t               d_rippleLayer = 0;    // layer of the newest state
    glm::ivec2             d_rippleCorner{0};    // in texels, now and one step before
    glm::ivec2             d_previousCorner{0};
    std::vector<glm::vec3> d_lastBodies;         // last frame's positions, for velocities
    std::array<Buffer, 2>  d_bodyBuffers;        // one per frame in flight, alternating
    size_t                 d_bodyBuffer = 0;

    public:
        WaveSimulation(Context &context, Bindless &bindless);
        ~WaveSimulation();
        WaveSimulation(WaveSimulation const &) = delete;
        WaveSimulation &operator=(WaveSimulation const &) = delete;

        // Plans the step to `time`: after this, textures() describes the state record() makes.
        // The ripple field follows `center` (the player); `bodies` keep the same order each frame.
        void update(
            RenderSettings const &settings,
            float time,
            glm::vec3 center,
            std::span<WaterBody const> bodies,
            float waterLevel);
        // Records this frame's simulation. Barriers between it and the passes that read the
        // outputs are the render graph's; only those between its own steps are recorded here.
        void record(VkCommandBuffer cmd, WavePipelines const &pipelines);
        // While the water is out of sight nothing is simulated; the next update starts again
        // from that frame, without a long step or a jump in the bodies' speeds.
        void pause() { d_lastTime = -1.0f; }

        WaveTextures const &textures() const { return d_textures; }
        // The images other passes read (for the render graph): displacement, derivatives,
        // moments and the ripple field, whose older states the next frame reads again.
        std::array<VkImage, 4> outputs() const
        {
            return {d_displacement.image, d_derivatives.image, d_moments.image, d_ripples.image};
        }

    private:
        uint32_t addLayerStorage(Image const &image, uint32_t layers);
        void clear(VkCommandBuffer cmd);
        void dispatch(
            VkCommandBuffer cmd, VkPipeline pipeline, Push const &push, glm::uvec3 groups) const;
        void planRipples(
            glm::vec3 center, std::span<WaterBody const> bodies, float waterLevel, float frameTime);
        void recordWindWaves(VkCommandBuffer cmd, WavePipelines const &pipelines);
        void recordMips(VkCommandBuffer cmd);
        void recordRipples(VkCommandBuffer cmd, WavePipelines const &pipelines);
};

} // namespace grphx::gfx

#pragma once

#include "gfx/context.hpp"

#include <chrono>
#include <cstdint>
#include <future>
#include <optional>

struct SDL_SharedObject;

namespace grphx
{

struct ProcessorStats
{
    std::optional<double> load;
    std::optional<double> temperature;
    std::optional<double> watts;
};

struct HardwareSample
{
    ProcessorStats         cpu;
    ProcessorStats         gpu;
    uint64_t               ramUsed = 0;
    uint64_t               ramTotal = 0;
    gfx::DeviceMemoryStats deviceMemory;
};

// Samples system counters off the render thread while a performance panel is open.
class HardwareMonitor
{
    gfx::Context const                    &d_context;
    HardwareSample                         d_sample;
    std::chrono::steady_clock::time_point  d_nextPoll;
    uint64_t                               d_previousBusy = 0;
    uint64_t                               d_previousIdle = 0;
    SDL_SharedObject                      *d_nvml = nullptr;
    bool                                   d_nvmlTried = false;
    bool                                   d_nvmlInitialized = false;
    std::future<HardwareSample>            d_pending;

    public:
        explicit HardwareMonitor(gfx::Context const &context);
        ~HardwareMonitor();
        HardwareMonitor(HardwareMonitor const &) = delete;
        HardwareMonitor &operator=(HardwareMonitor const &) = delete;

        HardwareSample const &poll();

    private:
        HardwareSample sample();
        ProcessorStats sampleGpu();
};

} // namespace grphx

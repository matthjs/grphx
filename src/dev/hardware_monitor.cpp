#include "dev/hardware_monitor.hpp"

#ifndef __APPLE__
#include <SDL3/SDL_loadso.h>
#endif

#ifdef _WIN32
#include <wbemidl.h>
#include <windows.h>
#include <wrl/client.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <filesystem>
#include <fstream>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace grphx
{
namespace
{

struct CpuTicks
{
    uint64_t busy = 0;
    uint64_t idle = 0;
};

#ifdef _WIN32
uint64_t ticks(FILETIME const &time)
{
    return (static_cast<uint64_t>(time.dwHighDateTime) << 32u) | time.dwLowDateTime;
}

CpuTicks cpuTicks()
{
    FILETIME idle{};
    FILETIME kernel{};
    FILETIME user{};
    if (not GetSystemTimes(&idle, &kernel, &user))
        return {};
    return {.busy = ticks(kernel) + ticks(user) - ticks(idle), .idle = ticks(idle)};
}

void sampleRam(HardwareSample &sample)
{
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory))
    {
        sample.ramTotal = memory.ullTotalPhys;
        sample.ramUsed = memory.ullTotalPhys - memory.ullAvailPhys;
    }
}

// LibreHardwareMonitor publishes package readings when it is running and exposes WMI sensors.
void readCpuSensors(ProcessorStats &cpu)
{
    Microsoft::WRL::ComPtr<IWbemLocator> locator;
    if (FAILED(CoCreateInstance(
            CLSID_WbemLocator, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&locator))))
        return;
    using Bstr = std::unique_ptr<wchar_t, decltype(&SysFreeString)>;
    Bstr const nameSpace(SysAllocString(L"ROOT\\LibreHardwareMonitor"), SysFreeString);
    Microsoft::WRL::ComPtr<IWbemServices> services;
    if (FAILED(locator->ConnectServer(
            nameSpace.get(),
            nullptr,
            nullptr,
            nullptr,
            WBEM_FLAG_CONNECT_USE_MAX_WAIT,
            nullptr,
            nullptr,
            &services)))
        return;

    Bstr const language(SysAllocString(L"WQL"), SysFreeString);
    Bstr const query(
        SysAllocString(
            L"SELECT SensorType, Value FROM Sensor WHERE "
            L"(Identifier LIKE '/intelcpu/%' OR Identifier LIKE '/amdcpu/%') AND "
            L"(Name = 'CPU Package' OR Name = 'Package' OR Name = 'Core (Tctl/Tdie)' "
            L"OR Name = 'Core (Tdie)')"),
        SysFreeString);
    Microsoft::WRL::ComPtr<IEnumWbemClassObject> sensors;
    if (FAILED(services->ExecQuery(
            language.get(),
            query.get(),
            WBEM_FLAG_FORWARD_ONLY | WBEM_FLAG_RETURN_IMMEDIATELY,
            nullptr,
            &sensors)))
        return;
    for (;;)
    {
        Microsoft::WRL::ComPtr<IWbemClassObject> sensor;
        ULONG count = 0;
        if (sensors->Next(100, 1, &sensor, &count) != WBEM_S_NO_ERROR or count == 0)
            break;
        VARIANT type{};
        VARIANT value{};
        sensor->Get(L"SensorType", 0, &type, nullptr, nullptr);
        sensor->Get(L"Value", 0, &value, nullptr, nullptr);
        if (type.vt == VT_BSTR and type.bstrVal and value.vt == VT_R4)
        {
            std::wstring_view const kind(type.bstrVal, SysStringLen(type.bstrVal));
            if (kind == L"Temperature")
                cpu.temperature = std::max(
                    cpu.temperature.value_or(value.fltVal), static_cast<double>(value.fltVal));
            else if (kind == L"Power")
                cpu.watts = cpu.watts.value_or(0.0) + value.fltVal;
        }
        VariantClear(&type);
        VariantClear(&value);
    }
}

void sampleCpuSensors(ProcessorStats &cpu)
{
    if (SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED)))
    {
        readCpuSensors(cpu);
        CoUninitialize();
    }
}

SDL_SharedObject *loadNvml()
{
    std::array<char, MAX_PATH> path{};
    UINT const length = GetSystemDirectoryA(path.data(), static_cast<UINT>(path.size()));
    if (length == 0 or length >= path.size())
        return nullptr;
    return SDL_LoadObject((std::string(path.data(), length) + "\\nvml.dll").c_str());
}
#elif defined(__APPLE__)
CpuTicks cpuTicks()
{
    host_cpu_load_info_data_t info{};
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    mach_port_t const host = mach_host_self();
    kern_return_t const result =
        host_statistics(host, HOST_CPU_LOAD_INFO, reinterpret_cast<host_info_t>(&info), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS)
        return {};
    return {
        .busy = static_cast<uint64_t>(info.cpu_ticks[CPU_STATE_USER]) +
            info.cpu_ticks[CPU_STATE_SYSTEM] + info.cpu_ticks[CPU_STATE_NICE],
        .idle = info.cpu_ticks[CPU_STATE_IDLE]};
}

void sampleRam(HardwareSample &sample)
{
    uint64_t total = 0;
    size_t size = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &size, nullptr, 0) != 0)
        return;
    vm_statistics64_data_t info{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t const host = mach_host_self();
    kern_return_t const result =
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&info), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS)
        return;
    // App Memory, Wired Memory and Compressed Memory exclude reclaimable file cache.
    uint64_t const pages = static_cast<uint64_t>(info.internal_page_count) + info.wire_count +
        info.compressor_page_count;
    uint64_t const used = (pages - std::min<uint64_t>(pages, info.purgeable_count)) * vm_page_size;
    sample.ramUsed = std::min(used, total);
    sample.ramTotal = total;
}

void sampleCpuSensors(ProcessorStats &)
{
}

// Metal has no public GPU-load counter. Apple's driver publishes the accelerator's utilization
// in the IORegistry; it is driver-wide, as the panel's readings are on other platforms too.
ProcessorStats appleGpuStats()
{
    ProcessorStats result;
    io_iterator_t services = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(
            kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &services) != KERN_SUCCESS)
        return result;
    for (io_object_t service = IOIteratorNext(services); service != IO_OBJECT_NULL;
         service = IOIteratorNext(services))
    {
        CFTypeRef const property = IORegistryEntryCreateCFProperty(
            service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (property)
        {
            if (CFGetTypeID(property) == CFDictionaryGetTypeID())
            {
                auto const value = static_cast<CFNumberRef>(CFDictionaryGetValue(
                    static_cast<CFDictionaryRef>(property), CFSTR("Device Utilization %")));
                int percent = 0;
                if (value and CFGetTypeID(value) == CFNumberGetTypeID() and
                    CFNumberGetValue(value, kCFNumberIntType, &percent))
                    result.load = std::max(result.load.value_or(0.0), static_cast<double>(percent));
            }
            CFRelease(property);
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(services);
    return result;
}
#elif defined(__linux__)
CpuTicks cpuTicks()
{
    std::ifstream input("/proc/stat");
    std::string label;
    std::array<uint64_t, 8> values{};
    if (not(input >> label) or label != "cpu")
        return {};
    for (uint64_t &value : values)
        if (not(input >> value))
            return {};
    // Guest ticks are included in user/nice, and waiting on I/O counts as idle.
    return {
        .busy = values[0] + values[1] + values[2] + values[5] + values[6] + values[7],
        .idle = values[3] + values[4]};
}

void sampleRam(HardwareSample &sample)
{
    std::ifstream input("/proc/meminfo");
    uint64_t total = 0;
    uint64_t available = 0;
    bool haveAvailable = false;
    std::string key;
    while (input >> key)
    {
        if (key == "MemTotal:")
            input >> total;
        else if (key == "MemAvailable:")
        {
            haveAvailable = static_cast<bool>(input >> available);
            break;
        }
        std::string rest;
        std::getline(input, rest);
    }
    if (haveAvailable and total > 0)
    {
        constexpr uint64_t kBytesPerKib = 1024;
        sample.ramTotal = total * kBytesPerKib;
        sample.ramUsed = (total - std::min(total, available)) * kBytesPerKib;
    }
}

template <typename Value> std::optional<Value> readValue(std::filesystem::path const &path)
{
    std::ifstream input(path);
    Value value{};
    if (input >> value)
        return value;
    return std::nullopt;
}

void sampleCpuSensors(ProcessorStats &cpu)
{
    std::error_code error;
    std::filesystem::directory_iterator entry("/sys/class/hwmon", error);
    std::filesystem::directory_iterator const end;
    for (; not error and entry != end; entry.increment(error))
    {
        std::filesystem::path const &path = entry->path();
        std::optional<std::string> const driver = readValue<std::string>(path / "name");
        if (driver != "coretemp" and driver != "k10temp" and driver != "zenpower")
            continue;
        std::optional<double> const temp = readValue<double>(path / "temp1_input");
        if (temp)
            cpu.temperature = std::max(cpu.temperature.value_or(*temp / 1000.0), *temp / 1000.0);
    }
}

SDL_SharedObject *loadNvml()
{
    return SDL_LoadObject("libnvidia-ml.so.1");
}
#endif

#ifndef __APPLE__
struct NvmlDevice;

struct NvmlUtilization
{
    unsigned int gpu;
    unsigned int memory;
};

template <typename Function> Function nvmlEntry(SDL_SharedObject *library, char const *name)
{
    return reinterpret_cast<Function>(SDL_LoadFunction(library, name));
}

std::string nvmlUuid(VkPhysicalDevice physicalDevice)
{
    VkPhysicalDeviceIDProperties id{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);
    std::string uuid = "GPU-";
    for (size_t idx = 0; idx < VK_UUID_SIZE; ++idx)
    {
        if (idx == 4 or idx == 6 or idx == 8 or idx == 10)
            uuid += '-';
        std::format_to(std::back_inserter(uuid), "{:02x}", id.deviceUUID[idx]);
    }
    return uuid;
}
#endif

} // namespace

HardwareMonitor::HardwareMonitor(gfx::Context const &context) :
    d_context(context)
{
    // A baseline, so the first sample can already report a CPU load instead of n/a.
    CpuTicks const ticks = cpuTicks();
    d_previousBusy = ticks.busy;
    d_previousIdle = ticks.idle;
}

HardwareMonitor::~HardwareMonitor()
{
    d_pending = {}; // Join an outstanding async sample before unloading its driver.
#ifndef __APPLE__
    if (d_nvmlInitialized)
    {
        auto const shutdown = nvmlEntry<int (*)()>(d_nvml, "nvmlShutdown");
        if (shutdown)
            shutdown();
    }
    if (d_nvml)
        SDL_UnloadObject(d_nvml);
#endif
}

HardwareSample const &HardwareMonitor::poll()
{
    using namespace std::chrono_literals;
    if (d_pending.valid() and d_pending.wait_for(0s) == std::future_status::ready)
        d_sample = d_pending.get();
    std::chrono::steady_clock::time_point const now = std::chrono::steady_clock::now();
    if (not d_pending.valid() and now >= d_nextPoll)
    {
        d_nextPoll = now + 1s;
        d_pending = std::async(std::launch::async, [this] { return sample(); });
    }
    return d_sample;
}

HardwareSample HardwareMonitor::sample()
{
    HardwareSample result{};
    CpuTicks const ticks = cpuTicks();
    if ((d_previousBusy != 0 or d_previousIdle != 0) and ticks.busy >= d_previousBusy and
        ticks.idle >= d_previousIdle)
    {
        uint64_t const busy = ticks.busy - d_previousBusy;
        uint64_t const total = busy + ticks.idle - d_previousIdle;
        if (total != 0)
            result.cpu.load = 100.0 * static_cast<double>(busy) / static_cast<double>(total);
    }
    d_previousBusy = ticks.busy;
    d_previousIdle = ticks.idle;
    sampleRam(result);
    result.deviceMemory = d_context.deviceMemoryStats();
    result.gpu = sampleGpu();
    sampleCpuSensors(result.cpu);
    return result;
}

ProcessorStats HardwareMonitor::sampleGpu()
{
#ifdef __APPLE__
    return appleGpuStats();
#else
    if (not d_nvmlTried)
    {
        d_nvmlTried = true;
        if (d_context.properties().vendorID == 0x10de) // NVIDIA
            d_nvml = loadNvml();
        if (d_nvml)
        {
            auto const init = nvmlEntry<int (*)()>(d_nvml, "nvmlInit_v2");
            d_nvmlInitialized = init and init() == 0;
        }
    }
    if (not d_nvmlInitialized)
        return {};

    using FindDevice = int (*)(char const *, NvmlDevice **);
    auto const findDevice = nvmlEntry<FindDevice>(d_nvml, "nvmlDeviceGetHandleByUUID");
    NvmlDevice *device = nullptr;
    std::string const uuid = nvmlUuid(d_context.physicalDevice());
    if (not findDevice or findDevice(uuid.c_str(), &device) != 0)
        return {};

    ProcessorStats result{};
    using GetUtilization = int (*)(NvmlDevice *, NvmlUtilization *);
    auto const utilization = nvmlEntry<GetUtilization>(d_nvml, "nvmlDeviceGetUtilizationRates");
    NvmlUtilization rates{};
    if (utilization and utilization(device, &rates) == 0)
        result.load = rates.gpu;

    using GetTemperature = int (*)(NvmlDevice *, unsigned int, unsigned int *);
    auto const temperature = nvmlEntry<GetTemperature>(d_nvml, "nvmlDeviceGetTemperature");
    unsigned int value = 0;
    if (temperature and temperature(device, 0, &value) == 0) // NVML_TEMPERATURE_GPU
        result.temperature = value;

    using GetPower = int (*)(NvmlDevice *, unsigned int *);
    auto const power = nvmlEntry<GetPower>(d_nvml, "nvmlDeviceGetPowerUsage");
    if (power and power(device, &value) == 0)
        result.watts = value / 1000.0;
    return result;
#endif
}

} // namespace grphx

#include "gfx/dlss.hpp"

#include "core/log.hpp"

// The SDK is there only when CMake downloaded it (cmake/Dlss.cmake): a build switch, so this
// file must check for it. Without it, Dlss only reports that DLSS is unavailable.
#ifdef GRPHX_DLSS
#include <nvsdk_ngx_helpers_vk.h>
#endif

#include <filesystem>
#include <format>
#include <system_error>

namespace grphx::gfx
{

#ifdef GRPHX_DLSS

namespace
{

// NGX identifies a custom engine by a project id that must look like a GUID.
constexpr char const *kProjectId = "b6e3c1d4-27a9-4f5e-8c0d-3a91f5e7b204";
constexpr char const *kEngineVersion = "1.0";

// Where NGX writes its logs.
std::wstring const &dataPath()
{
    static std::wstring const path = []
    {
        std::error_code error;
        std::filesystem::path const directory =
            std::filesystem::temp_directory_path(error) / "grphx-ngx";
        std::filesystem::create_directories(directory, error);
        return directory.wstring();
    }();
    return path;
}

NVSDK_NGX_FeatureDiscoveryInfo discoveryInfo()
{
    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion = NVSDK_NGX_Version_API;
    info.FeatureID = NVSDK_NGX_Feature_SuperSampling;
    info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc = {kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion};
    info.ApplicationDataPath = dataPath().c_str();
    return info;
}

std::vector<std::string> extensionNames(uint32_t count, VkExtensionProperties const *extensions)
{
    std::vector<std::string> names;
    for (uint32_t idx = 0; idx != count; ++idx)
        names.emplace_back(extensions[idx].extensionName);
    return names;
}

NVSDK_NGX_PerfQuality_Value perfQuality(DlssMode mode)
{
    switch (mode)
    {
        case DlssMode::Dlaa:
            return NVSDK_NGX_PerfQuality_Value_DLAA;
        case DlssMode::Quality:
            return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        case DlssMode::Balanced:
            return NVSDK_NGX_PerfQuality_Value_Balanced;
        case DlssMode::Performance:
            return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        case DlssMode::UltraPerformance:
            return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
    }
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
}

unsigned int renderPreset(DlssPreset preset)
{
    switch (preset)
    {
        case DlssPreset::Recommended:
            return NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
        case DlssPreset::J:
            return NVSDK_NGX_DLSS_Hint_Render_Preset_J;
        case DlssPreset::K:
            return NVSDK_NGX_DLSS_Hint_Render_Preset_K;
        case DlssPreset::L:
            return NVSDK_NGX_DLSS_Hint_Render_Preset_L;
        case DlssPreset::M:
            return NVSDK_NGX_DLSS_Hint_Render_Preset_M;
    }
    return NVSDK_NGX_DLSS_Hint_Render_Preset_Default;
}

NVSDK_NGX_Resource_VK resource(Image const &image, bool written)
{
    VkImageAspectFlags const aspect = image.format == VK_FORMAT_D32_SFLOAT
        ? VK_IMAGE_ASPECT_DEPTH_BIT
        : VK_IMAGE_ASPECT_COLOR_BIT;
    return NVSDK_NGX_Create_ImageView_Resource_VK(
        image.view,
        image.image,
        {aspect, 0, 1, 0, 1},
        image.format,
        image.extent.width,
        image.extent.height,
        written);
}

std::string resultText(NVSDK_NGX_Result result)
{
    return std::format("0x{:08x}", static_cast<unsigned int>(result));
}

// NVSDK_NGX_FAILED without its signed/unsigned comparison.
bool failed(NVSDK_NGX_Result result)
{
    return (static_cast<unsigned int>(result) & 0xFFF00000u) ==
        static_cast<unsigned int>(NVSDK_NGX_Result_Fail);
}

} // namespace

// The SDK's objects: its parameter map, the DLSS feature, and what that feature was made for.
struct Dlss::Ngx
{
    Context             &context;
    bool                 initialized = false;
    NVSDK_NGX_Parameter *parameters = nullptr;
    NVSDK_NGX_Handle    *feature = nullptr;
    VkExtent2D           render{};
    VkExtent2D           output{};
    DlssMode             mode = DlssMode::Quality;
    DlssPreset           preset = DlssPreset::Recommended;
};

Dlss::Dlss(Context &context) :
    d_ngx(std::make_unique<Ngx>(Ngx{.context = context}))
{
    NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        kProjectId,
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,
        kEngineVersion,
        dataPath().c_str(),
        context.instance(),
        context.physicalDevice(),
        context.device(),
        vkGetInstanceProcAddr,
        vkGetDeviceProcAddr);
    if (failed(result))
    {
        d_status = "Not available (no NVIDIA driver with NGX: " + resultText(result) + ")";
        log::info("DLSS: {}", d_status);
        return;
    }
    d_ngx->initialized = true;
    result = NVSDK_NGX_VULKAN_GetCapabilityParameters(&d_ngx->parameters);
    if (failed(result))
    {
        d_status = "Not available (" + resultText(result) + ")";
        return;
    }
    int supported = 0;
    NVSDK_NGX_Parameter_GetI(
        d_ngx->parameters, NVSDK_NGX_Parameter_SuperSampling_Available, &supported);
    if (supported == 0)
    {
        int newerDriver = 0;
        NVSDK_NGX_Parameter_GetI(
            d_ngx->parameters, NVSDK_NGX_Parameter_SuperSampling_NeedsUpdatedDriver, &newerDriver);
        d_status = newerDriver != 0 ? "Needs a newer NVIDIA driver" : "Not supported by this GPU";
        log::info("DLSS: {}", d_status);
        return;
    }
    d_available = true;
    d_status = "Available";
    log::info("DLSS: available");
}

Dlss::~Dlss()
{
    if (d_ngx->feature)
        NVSDK_NGX_VULKAN_ReleaseFeature(d_ngx->feature);
    if (d_ngx->parameters)
        NVSDK_NGX_VULKAN_DestroyParameters(d_ngx->parameters);
    if (d_ngx->initialized)
        NVSDK_NGX_VULKAN_Shutdown1(d_ngx->context.device());
}

std::vector<std::string> Dlss::instanceExtensions()
{
    NVSDK_NGX_FeatureDiscoveryInfo const info = discoveryInfo();
    uint32_t count = 0;
    VkExtensionProperties *extensions = nullptr;
    if (failed(
            NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &count, &extensions)))
        return {};
    return extensionNames(count, extensions);
}

std::vector<std::string> Dlss::deviceExtensions(VkInstance instance, VkPhysicalDevice gpu)
{
    NVSDK_NGX_FeatureDiscoveryInfo const info = discoveryInfo();
    uint32_t count = 0;
    VkExtensionProperties *extensions = nullptr;
    if (failed(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
            instance, gpu, &info, &count, &extensions)))
        return {};
    return extensionNames(count, extensions);
}

// What NGX_DLSS_GET_OPTIMAL_SETTINGS in nvsdk_ngx_helpers.h does (that header also pulls in the
// D3D and CUDA helpers).
VkExtent2D Dlss::renderExtent(VkExtent2D output, DlssMode mode) const
{
    if (not d_available)
        return output;
    if (d_ngx->output.width == output.width and d_ngx->output.height == output.height and
        d_ngx->mode == mode)
        return d_ngx->render;
    NVSDK_NGX_Parameter *parameters = d_ngx->parameters;
    void *callback = nullptr;
    NVSDK_NGX_Parameter_GetVoidPointer(
        parameters, NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, &callback);
    if (not callback)
        return output;
    NVSDK_NGX_Parameter_SetUI(parameters, NVSDK_NGX_Parameter_Width, output.width);
    NVSDK_NGX_Parameter_SetUI(parameters, NVSDK_NGX_Parameter_Height, output.height);
    NVSDK_NGX_Parameter_SetI(parameters, NVSDK_NGX_Parameter_PerfQualityValue, perfQuality(mode));
    NVSDK_NGX_Parameter_SetI(parameters, NVSDK_NGX_Parameter_RTXValue, 0);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): NGX hands out a function this
    // way
    auto const optimal = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback);
    if (failed(optimal(parameters)))
        return output;
    VkExtent2D render = output;
    NVSDK_NGX_Parameter_GetUI(parameters, NVSDK_NGX_Parameter_OutWidth, &render.width);
    NVSDK_NGX_Parameter_GetUI(parameters, NVSDK_NGX_Parameter_OutHeight, &render.height);
    if (render.width == 0 or render.height == 0)
        return output;
    return render;
}

bool Dlss::prepare(VkExtent2D output, DlssMode mode, DlssPreset preset)
{
    if (not d_available)
        return false;
    Ngx &ngx = *d_ngx;
    bool const same = ngx.output.width == output.width and ngx.output.height == output.height and
        ngx.mode == mode and ngx.preset == preset;
    if (same)
        return ngx.feature != nullptr;
    VkExtent2D const render = renderExtent(output, mode);
    ngx.render = render;
    ngx.output = output;
    ngx.mode = mode;
    ngx.preset = preset;
    ngx.context.waitIdle();
    if (ngx.feature)
        NVSDK_NGX_VULKAN_ReleaseFeature(ngx.feature);
    ngx.feature = nullptr;

    // The preset is a hint per mode; set it for all of them.
    unsigned int const hint = renderPreset(preset);
    for (char const *name :
         {NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA,
          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality,
          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced,
          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance,
          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance,
          NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraQuality})
        NVSDK_NGX_Parameter_SetUI(ngx.parameters, name, hint);

    NVSDK_NGX_DLSS_Create_Params create{};
    create.Feature = {render.width, render.height, output.width, output.height, perfQuality(mode)};
    // HDR light; motion vectors at the render size without jitter; reverse-Z depth. DLSS meters
    // the exposure itself (presets L and M always do).
    create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
        NVSDK_NGX_DLSS_Feature_Flags_MVLowRes | NVSDK_NGX_DLSS_Feature_Flags_DepthInverted |
        NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    NVSDK_NGX_Result result = NVSDK_NGX_Result_Fail;
    ngx.context.submitNow(
        [&](VkCommandBuffer cmd)
        {
            result = NGX_VULKAN_CREATE_DLSS_EXT1(
                ngx.context.device(), cmd, 1, 1, &ngx.feature, ngx.parameters, &create);
        });
    if (failed(result))
    {
        ngx.feature = nullptr;
        d_status = "Feature creation failed (" + resultText(result) + "), using TAA";
        log::error("DLSS: {}", d_status);
        return false;
    }
    d_status = "Available";
    log::info(
        "DLSS: {} from {}x{} to {}x{}, preset {}",
        kDlssModeNames[static_cast<size_t>(mode)],
        render.width,
        render.height,
        output.width,
        output.height,
        kDlssPresetNames[static_cast<size_t>(preset)]);
    return true;
}

void Dlss::evaluate(VkCommandBuffer cmd, DlssFrame const &frame)
{
    Ngx &ngx = *d_ngx;
    if (not ngx.feature)
        return;
    NVSDK_NGX_Resource_VK color = resource(*frame.color, false);
    NVSDK_NGX_Resource_VK depth = resource(*frame.depth, false);
    NVSDK_NGX_Resource_VK motion = resource(*frame.motion, false);
    NVSDK_NGX_Resource_VK output = resource(*frame.output, true);
    NVSDK_NGX_VK_DLSS_Eval_Params eval{};
    eval.Feature.pInColor = &color;
    eval.Feature.pInOutput = &output;
    eval.pInDepth = &depth;
    eval.pInMotionVectors = &motion;
    // How far the projection moved the image, in render pixels with y down. (Checked by eye: the
    // opposite sign leaves still edges stair-stepped.)
    eval.InJitterOffsetX = frame.jitter.x;
    eval.InJitterOffsetY = frame.jitter.y;
    eval.InRenderSubrectDimensions = {ngx.render.width, ngx.render.height};
    eval.InReset = frame.reset ? 1 : 0;
    // Ours point from last frame to this one in UV units; DLSS wants pixels towards last frame.
    eval.InMVScaleX = -static_cast<float>(ngx.render.width);
    eval.InMVScaleY = -static_cast<float>(ngx.render.height);
    eval.InPreExposure = frame.preExposure;
    NVSDK_NGX_Result const result =
        NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, ngx.feature, ngx.parameters, &eval);
    if (failed(result))
        log::error("DLSS: evaluation failed ({})", resultText(result));
}

#else // built without the SDK

struct Dlss::Ngx
{
};

Dlss::Dlss(Context &) :
    d_status("Not built in (configure with -DGRPHX_DLSS=ON)")
{
}

Dlss::~Dlss() = default;

std::vector<std::string> Dlss::instanceExtensions()
{
    return {};
}

std::vector<std::string> Dlss::deviceExtensions(VkInstance, VkPhysicalDevice)
{
    return {};
}

VkExtent2D Dlss::renderExtent(VkExtent2D output, DlssMode) const
{
    return output;
}

bool Dlss::prepare(VkExtent2D, DlssMode, DlssPreset)
{
    return false;
}

void Dlss::evaluate(VkCommandBuffer, DlssFrame const &)
{
}

#endif

} // namespace grphx::gfx

#pragma once

#include "gfx/shader_compiler.hpp"

#include <vulkan/vulkan.h>

#include <span>

namespace grphx::gfx
{

struct GraphicsPipelineDesc
{
    Spirv const *vertex = nullptr;
    Spirv const *fragment = nullptr; // none: depth-only pipeline
    char const  *vertexEntry = "vertexMain";
    char const  *fragmentEntry = "fragmentMain";

    std::span<VkFormat const> colorFormats; // one per colour attachment (none: depth only)
    // One bit per attachment the fragment shader writes; the others keep their contents.
    uint32_t writtenAttachments = ~0u;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;

    bool        depthTest = false;
    bool        depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_GREATER_OR_EQUAL; // reverse-Z: near = 1, far = 0

    // Slope-scaled depth bias, used by shadow maps to avoid self-shadowing ("shadow acne").
    bool  depthBias = false;
    float depthBiasConstant = 0.0f;
    float depthBiasSlope = 0.0f;

    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkCullModeFlags     cullMode = VK_CULL_MODE_NONE;
    VkPolygonMode       polygonMode = VK_POLYGON_MODE_FILL;
    bool                alphaBlend = false;
};

// Creates a compute pipeline from one SPIR-V entry point.
VkPipeline createComputePipeline(
    VkDevice device,
    VkPipelineCache cache,
    VkPipelineLayout layout,
    Spirv const &spirv,
    char const *entry);

// Creates a pipeline for dynamic rendering; viewport and scissor are set per frame.
VkPipeline createGraphicsPipeline(
    VkDevice device,
    VkPipelineCache cache,
    VkPipelineLayout layout,
    GraphicsPipelineDesc const &desc);

} // namespace grphx::gfx

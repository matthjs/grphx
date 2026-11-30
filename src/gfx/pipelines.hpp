#pragma once

#include "gfx/shader_compiler.hpp"

#include <vulkan/vulkan.h>

namespace grphx::gfx
{

struct GraphicsPipelineDesc
{
    Spirv const *vertex = nullptr;
    Spirv const *fragment = nullptr;
    char const  *vertexEntry = "vertexMain";
    char const  *fragmentEntry = "fragmentMain";

    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;

    bool        depthTest = false;
    bool        depthWrite = false;
    VkCompareOp depthCompare = VK_COMPARE_OP_GREATER_OR_EQUAL; // reverse-Z: near = 1, far = 0

    VkCullModeFlags cullMode = VK_CULL_MODE_NONE;
    VkPolygonMode   polygonMode = VK_POLYGON_MODE_FILL;
    bool            alphaBlend = false;
};

// Creates a pipeline for dynamic rendering; viewport and scissor are set per frame.
VkPipeline
createGraphicsPipeline(VkDevice device, VkPipelineLayout layout, GraphicsPipelineDesc const &desc);

} // namespace grphx::gfx

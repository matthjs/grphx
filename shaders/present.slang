// Final pass: HDR scene -> exposure -> tonemapping -> sRGB, written to the swapchain image.
import common;

struct PresentPush
{
    uint hdrTexture;  // bindless index
    uint sampler;     // bindless index
    float exposure;
    int tonemapper;   // matches Tonemapper in src/gfx/render_settings.hpp
    int encodeSrgb;
};
[[vk::push_constant]] ConstantBuffer<PresentPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    VSOut output;
    output.position = fullscreenTriangle(vertexId, output.uv);
    return output;
}

float3 acesFitted(float3 x)
{
    // Krzysztof Narkowicz's ACES filmic curve approximation.
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

float3 linearToSrgb(float3 c)
{
    float3 low = c * 12.92;
    float3 high = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return select(c <= 0.0031308, low, high);
}

[shader("fragment")]
float4 fragmentMain(VSOut input) : SV_Target
{
    float3 hdr = gTextures[push.hdrTexture].Sample(gSamplers[push.sampler], input.uv).rgb * push.exposure;

    float3 color;
    switch (push.tonemapper)
    {
    case 1: color = acesFitted(hdr); break;
    case 2: color = hdr / (1.0 + hdr); break;
    default: color = saturate(hdr); break;
    }

    if (push.encodeSrgb != 0)
        color = linearToSrgb(saturate(color));
    return float4(color, 1.0);
}

// Final pass: HDR scene -> exposure -> tonemapping -> sRGB, written to the swapchain image.
import common;

struct PresentPush
{
    uint hdrTexture;  // bindless index
    uint sampler;     // bindless index
    float exposure;
    int tonemapper;   // matches Tonemapper in src/gfx/render_settings.hpp
    int encodeSrgb;
    float saturation;
    uint aoTexture;
    int aoMode; // 0: off, 1: applied, 2: show AO only
    uint bloomTexture;
    float bloomStrength; // 0: off
    float warmth;
    float shadowLift;
    float vignette;
};

static const float kBloomMips = 6.0;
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

// AgX (Troy Sobotka), polynomial fit by Benjamin Wrensch: keeps hues and saturation stable in
// bright areas, where ACES skews them towards white and yellow.
float3 agxContrast(float3 x)
{
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
}

float3 agx(float3 color)
{
    // Rows here are the columns of the reference GLSL matrices, hence mul(vector, matrix).
    float3x3 inset = float3x3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    float3x3 outset = float3x3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    float minEv = -12.47393;
    float maxEv = 4.026069;

    color = mul(max(color, 1e-10), inset);
    color = (clamp(log2(color), minEv, maxEv) - minEv) / (maxEv - minEv);
    color = agxContrast(color);

    // "Punchy" look: more contrast and saturation than the neutral base curve.
    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = pow(max(color, 0.0), 1.35);
    color = luma + 1.4 * (color - luma);

    color = mul(color, outset);
    return pow(saturate(color), 2.2); // back to linear; encoded to sRGB below
}

float3 linearToSrgb(float3 c)
{
    float3 low = c * 12.92;
    float3 high = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return select(c <= 0.0031308, low, high);
}

// Ambient occlusion with a small blur: four bilinear taps cover a 4x4 pixel area.
float ambientOcclusion(float2 uv)
{
    Texture2D ao = gTextures[push.aoTexture];
    SamplerState linear = gSamplers[push.sampler];
    float width;
    float height;
    ao.GetDimensions(width, height);
    float2 texel = 1.0 / float2(width, height);
    return 0.25 * (ao.Sample(linear, uv + texel * float2(-1.0, -1.0)).r
                   + ao.Sample(linear, uv + texel * float2(1.0, -1.0)).r
                   + ao.Sample(linear, uv + texel * float2(-1.0, 1.0)).r
                   + ao.Sample(linear, uv + texel * float2(1.0, 1.0)).r);
}

[shader("fragment")]
float4 fragmentMain(VSOut input) : SV_Target
{
    float3 hdr = gTextures[push.hdrTexture].Sample(gSamplers[push.sampler], input.uv).rgb * push.exposure;
    if (push.aoMode == 2)
        return float4(ambientOcclusion(input.uv).xxx, 1.0);
    if (push.aoMode == 1)
        hdr *= ambientOcclusion(input.uv);
    if (push.bloomStrength > 0.0)
    {
        // Mip 0 holds the sum of all bloom mips: average it, then mix it in.
        float3 bloom = gTextures[push.bloomTexture].Sample(gSamplers[push.sampler], input.uv).rgb;
        hdr = lerp(hdr, bloom * push.exposure / kBloomMips, push.bloomStrength);
    }
    // White balance: warmer light, cooler shadows stay neutral.
    hdr *= float3(1.0 + push.warmth * 0.4, 1.0 + push.warmth * 0.1, 1.0 - push.warmth * 0.5);

    float3 color;
    switch (push.tonemapper)
    {
    case 1: color = acesFitted(hdr); break;
    case 2: color = hdr / (1.0 + hdr); break;
    case 3: color = agx(hdr); break;
    default: color = saturate(hdr); break;
    }

    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = max(lerp(luma.xxx, color, push.saturation), 0.0);

    // Painterly finish: lifted shadows and a soft vignette.
    color = color * (1.0 - push.shadowLift) + push.shadowLift;
    float2 centered = input.uv - 0.5;
    color *= 1.0 - push.vignette * smoothstep(0.2, 0.75, dot(centered, centered) * 2.0);

    if (push.encodeSrgb != 0)
        color = linearToSrgb(saturate(color));
    return float4(color, 1.0);
}

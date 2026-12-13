// Sky: a fullscreen triangle that computes the view ray per pixel.
import common;
import atmosphere;
import lighting;
import retro;

struct SkyPush
{
    SceneData* scene;
};
[[vk::push_constant]] ConstantBuffer<SkyPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float2 ndc : TEXCOORD0;
};

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    float2 uv;
    VSOut output;
    output.position = fullscreenTriangle(vertexId, uv);
    output.ndc = output.position.xy;
    return output;
}

[shader("fragment")]
float4 reflectionMain(VSOut input) : SV_Target0
{
    return shade(input).color;
}

SceneOutput shadeScene(VSOut input)
{
    SceneOutput output = shade(input);
    // Infinitely far away, the sky moves only with the camera's rotation. Without jitter this
    // pixel's direction lies at ndc - jitter; last frame's camera saw it at `previous`.
    SceneData scene = push.scene[0];
    float4 world = mul(scene.invViewProj, float4(input.ndc, 0.5, 1.0));
    float3 direction = (world.xyz / world.w - scene.cameraPos.xyz) * sign(world.w);
    float4 previous = mul(scene.previousViewProj, float4(direction, 0.0));
    output.motion.xy = motionVector(scene, input.position.xy, previous.xyw);
    return output;
}

SceneOutput shade(VSOut input)
{
    SceneData scene = push.scene[0];
    if (scene.debugView == 6 && !retroFrame(scene)) // white furnace: a uniform white sky
        return unlitOutput(float3(1.0));
    // Un-project the pixel to a world-space point, then build a ray from the camera.
    float4 world = mul(scene.invViewProj, float4(input.ndc, 0.5, 1.0));
    // A negative w: the point lies behind the camera (the water reflection's tilted near plane
    // puts depth 0.5 there for some rays), so the ray points the other way.
    float3 direction = normalize((world.xyz / world.w - scene.cameraPos.xyz) * sign(world.w));
    if (retroFrame(scene))
        return unlitOutput(retroSky(scene, direction));

    float3 sky = skyLuminance(scene, direction);
    if ((scene.skyLighting & kNoSunDiskBit) == 0)
        sky += sunDisk(scene, direction);
    if (scene.clouds == 0xffffffffu)
        return unlitOutput(sky);
    // Clouds were rendered at half resolution: rgb = their light, a = how much sky shows through.
    float2 uv = input.ndc * 0.5 + 0.5;
    // A small tent filter hides the raymarch dither.
    Texture2D cloudImage = gTextures[scene.clouds];
    SamplerState linear = gSamplers[scene.linearSampler];
    float width;
    float height;
    cloudImage.GetDimensions(width, height);
    float2 texel = 0.75 / float2(width, height);
    float4 clouds = 0.25 * (cloudImage.SampleLevel(linear, uv + float2(-texel.x, -texel.y), 0.0)
                            + cloudImage.SampleLevel(linear, uv + float2(texel.x, -texel.y), 0.0)
                            + cloudImage.SampleLevel(linear, uv + float2(-texel.x, texel.y), 0.0)
                            + cloudImage.SampleLevel(linear, uv + float2(texel.x, texel.y), 0.0));
    return unlitOutput(sky * clouds.a + clouds.rgb);
}


[shader("fragment")]
SceneOutput fragmentMain(VSOut input)
{
    return shadeScene(input);
}

[shader("fragment")]
OccludedOutput occludedMain(VSOut input)
{
    SceneOutput lit = shadeScene(input);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput directMain(VSOut input)
{
    SceneOutput lit = shadeScene(input);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

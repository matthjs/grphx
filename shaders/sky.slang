// Sky: a fullscreen triangle that computes the view ray per pixel.
import common;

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
float4 fragmentMain(VSOut input) : SV_Target
{
    SceneData scene = push.scene[0];
    // Un-project the pixel to a world-space point, then build a ray from the camera.
    float4 world = mul(scene.invViewProj, float4(input.ndc, 0.5, 1.0));
    float3 direction = normalize(world.xyz / world.w - scene.cameraPos.xyz);
    return float4(skyColor(scene, direction), 1.0);
}

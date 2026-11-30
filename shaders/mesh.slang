// Opaque geometry. Vertices are fetched through a GPU pointer ("vertex pulling"), no vertex buffers bound.
import common;
import shading;

struct MeshPush
{
    SceneData* scene;
    Vertex* vertices;
    float4x4 model;
};
[[vk::push_constant]] ConstantBuffer<MeshPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float3 color : COLOR0;
};

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    Vertex v = push.vertices[vertexId];
    SceneData scene = push.scene[0];

    float4 world = mul(push.model, float4(v.position.xyz, 1.0));
    VSOut output;
    output.position = mul(scene.viewProj, world);
    output.worldPos = world.xyz;
    output.normal = mul(push.model, float4(v.normal.xyz, 0.0)).xyz;
    output.color = v.color.rgb;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOut input) : SV_Target
{
    SceneData scene = push.scene[0];
    float3 n = normalize(input.normal);
    float3 toCamera = input.worldPos - scene.cameraPos.xyz;
    float distance = length(toCamera);

    if (scene.debugView == 1) // normals
        return float4(n * 0.5 + 0.5, 1.0);
    if (scene.debugView == 2) // distance from camera
        return float4((1.0 - exp(-distance * 0.02)).xxx, 1.0);

    float3 l = normalize(scene.sunDir.xyz);
    // Ambient: sky light from above, bounced ground light from below.
    float3 ambient = lerp(scene.groundColor.rgb * 0.25, scene.skyZenith.rgb * 0.6, n.y * 0.5 + 0.5);
    float3 color = shadeStyled(scene.shadingStyle, input.color, n, l, scene.sunColor.rgb, ambient);

    // Distance fog blends into the sky color behind the object.
    float fog = 1.0 - exp(-distance * scene.fogDensity);
    color = lerp(color, skyColor(scene, toCamera / distance), fog);
    return float4(color, 1.0);
}

// Static geometry. Vertices are fetched through a GPU pointer ("vertex pulling"), no vertex buffers bound.
import common;
import lighting;

struct MeshPush
{
    SceneData* scene;
    Vertex* vertices;
    float4x4 model;
    uint cascade; // shadow pass only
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
    return float4(shadeSurface(scene, input.color, input.normal, input.worldPos), 1.0);
}

// Shadow map: depth only, from the sun's point of view.
[shader("vertex")]
float4 shadowVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    Vertex v = push.vertices[vertexId];
    float4 world = mul(push.model, float4(v.position.xyz, 1.0));
    return mul(push.scene[0].shadowViewProj[push.cascade], world);
}

// Animated characters: each vertex is moved by up to 4 joint matrices (linear blend skinning).
import common;
import lighting;

struct SkinnedPush
{
    SceneData* scene;
    SkinnedVertex* vertices;
    float4x4* joints; // this draw's skinning matrices
    float4x4 model;
    uint cascade; // shadow pass only
};
[[vk::push_constant]] ConstantBuffer<SkinnedPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float3 color : COLOR0;
};

float4x4 skinMatrix(SkinnedVertex v)
{
    return push.joints[v.joints.x] * v.weights.x + push.joints[v.joints.y] * v.weights.y
        + push.joints[v.joints.z] * v.weights.z + push.joints[v.joints.w] * v.weights.w;
}

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    SkinnedVertex v = push.vertices[vertexId];
    SceneData scene = push.scene[0];

    float4x4 skin = push.joints[v.joints.x] * v.weights.x
                  + push.joints[v.joints.y] * v.weights.y
                  + push.joints[v.joints.z] * v.weights.z
                  + push.joints[v.joints.w] * v.weights.w;
    float4x4 world = mul(push.model, skin);

    float4 worldPos = mul(world, float4(v.position.xyz, 1.0));
    VSOut output;
    output.position = mul(scene.viewProj, worldPos);
    output.worldPos = worldPos.xyz;
    output.normal = mul(world, float4(v.normal.xyz, 0.0)).xyz;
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
    SkinnedVertex v = push.vertices[vertexId];
    float4x4 world = mul(push.model, skinMatrix(v));
    float4 position = mul(world, float4(v.position.xyz, 1.0));
    return mul(push.scene[0].shadowViewProj[push.cascade], position);
}

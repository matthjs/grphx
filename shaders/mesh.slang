// Static geometry. Vertices are fetched through a GPU pointer ("vertex pulling"), no vertex buffers bound.
import common;
import lighting;
import meadow;
import retro;

struct MeshPush
{
    SceneData* scene;
    Vertex* vertices;
    DrawTransforms* transforms; // this draw's
    uint cascade; // shadow pass only
};
[[vk::push_constant]] ConstantBuffer<MeshPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float4 color : COLOR0;
    float2 material : TEXCOORD0; // x: roughness, y: metallic
    float4 layers : TEXCOORD1;   // clearcoat and sheen, see Vertex::surface
    float3 emission : COLOR3;    // cd/m^2, see Vertex::emission
    float3 retroDiffuse : COLOR1;  // Retro shading: Gouraud lighting (retro.slang)
    float4 retroSpecular : COLOR2; // rgb: specular, a: fog
};

// Only the main view needs the previous pose. In reflections the compiler can drop it.
struct MotionVertex
{
    VSOut surface;
    float3 previousClip : POSITION2;
};

[shader("vertex")]
MotionVertex vertexMain(uint vertexId : SV_VertexID)
{
    MotionVertex result;
    result.surface = buildVertex(vertexId, result.previousClip);
    return result;
}

[shader("vertex")]
VSOut reflectionVertex(uint vertexId : SV_VertexID)
{
    float3 unused;
    return buildVertex(vertexId, unused);
}

VSOut buildVertex(uint vertexId, out float3 previousClip)
{
    Vertex v = push.vertices[vertexId];
    SceneData scene = push.scene[0];
    DrawTransforms transforms = push.transforms[0];

    float4 world = mul(transforms.model, float4(v.position.xyz, 1.0));
    float4 previous = mul(transforms.previous, float4(v.position.xyz, 1.0));
    VSOut output;
    output.position = mul(scene.viewProj, world);
    output.worldPos = world.xyz;
    previousClip = mul(scene.previousViewProj, previous).xyw;
    output.normal = mul(transforms.model, float4(v.normal.xyz, 0.0)).xyz;
    output.color = v.color;
    output.material = float2(v.normal.w, v.position.w);
    output.layers = v.surface;
    output.emission = v.emission.rgb;
    output.retroDiffuse = float3(0.0);
    output.retroSpecular = float4(0.0);
    if (retroFrame(scene))
    {
        float roughness = v.normal.w;
        float3 specular = retroSpecularColor(v.color.rgb, roughness, v.position.w);
        RetroLight light = retroLight(
            scene, world.xyz, normalize(output.normal), specular, retroShininess(roughness));
        output.retroDiffuse = light.diffuse;
        output.retroSpecular = float4(light.specular, light.fog);
    }
    return output;
}

// Only part of the mirror texture is rendered (Renderer::mirrorRenderSize); stay half a texel
// inside it so filtering never reaches the unused rest.
float2 mirrorUv(SceneData scene, float2 uv)
{
    return clamp(uv * scene.mirrorUv.xy, scene.mirrorUv.zw, scene.mirrorUv.xy - scene.mirrorUv.zw);
}

[shader("fragment")]
float4 reflectionMain(VSOut input) : SV_Target0
{
    return shade(input).color;
}

[shader("fragment")]
SceneOutput fragmentMain(MotionVertex input)
{
    SceneOutput output = shade(input.surface);
    output.motion.xy = motionVector(push.scene[0], input.surface.position.xy, input.previousClip);
    return output;
}

SceneOutput shade(VSOut input)
{
    SceneData scene = push.scene[0];
    // The glass quad stores its reflection UV in red and green.
    if (input.color.a > 1.5)
    {
        if (scene.mirrorTexture == 0xffffffffu)
            return unlitOutput(float3(0.10, 0.14, 0.16));
        return unlitOutput(
            gTextures[scene.mirrorTexture]
                .Sample(gSamplers[scene.linearSampler], mirrorUv(scene, input.color.rg))
                .rgb);
    }
    float3 albedo = input.color.rgb;
    // Alpha 0 marks meadow ground (the terrain): coloured by the shared meadow field, darker where
    // it shows between the grass roots, and red holds how much bare dirt a steep slope shows.
    if (input.color.a < 0.5)
    {
        float distance = length(input.worldPos - scene.cameraPos.xyz);
        float3 ground = meadowColor(input.worldPos.xz) * lerp(0.62, 0.82, smoothstep(60.0, 170.0, distance));
        albedo = lerp(ground, float3(0.22, 0.20, 0.11), input.color.r);
    }
    float roughness = input.material.x;
    if (input.color.a < 0.5 && inLake(scene, input.worldPos))
    {
        // The lake: sand along the shore and on the bed, darker and glossier where it's wet.
        float above = input.worldPos.y - scene.water.x;
        albedo = lerp(albedo, float3(0.34, 0.30, 0.21), 1.0 - smoothstep(0.1, 0.6, above));
        float wet = 1.0 - smoothstep(-0.05, 0.2, above);
        albedo *= lerp(1.0, 0.6, wet);
        roughness = lerp(roughness, 0.4, wet);
    }
    if (retroFrame(scene))
    {
        // No HDR to glow with: a glowing surface is fully bright in its own colour.
        float3 emission = any(input.emission > 0.0) ? toGamma(albedo) : float3(0.0);
        return unlitOutput(retroShade(
            scene,
            albedo,
            input.retroDiffuse,
            input.retroSpecular.rgb,
            input.retroSpecular.a,
            emission));
    }
    Surface surface = {
        albedo,
        input.normal,
        input.worldPos,
        roughness,
        input.material.y,
        input.layers,
        input.emission};
    return shadeSurface(scene, surface, scene.shadingStyle);
}

// Shadow map: depth only, from the sun's point of view.
[shader("vertex")]
float4 shadowVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    Vertex v = push.vertices[vertexId];
    float4 world = mul(push.transforms[0].model, float4(v.position.xyz, 1.0));
    return mul(push.scene[0].shadowViewProj[push.cascade], world);
}

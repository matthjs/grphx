// Animated characters: each vertex is moved by up to 4 joint matrices (linear blend skinning).
import common;
import lighting;
import retro;

struct SkinnedPush
{
    SceneData* scene;
    SkinnedVertex* vertices;
    float4x4* joints;         // this draw's skinning matrices
    float4x4* previousJoints; // the same, last frame (for motion vectors)
    DrawTransforms* transforms; // this draw's
    uint cascade; // shadow pass only
    uint sampler; // for the model's textures
};
[[vk::push_constant]] ConstantBuffer<SkinnedPush> push;

// Character models don't carry PBR parameters yet: a matte, non-metallic default.
static const float kCharacterRoughness = 0.6;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float4 currentClip : POSITION1;  // without jitter, for the motion vector
    float4 previousClip : POSITION2; // where this point was last frame
    float3 normal : NORMAL0;
    float4 color : COLOR0;
    float2 uv : TEXCOORD0;
    nointerpolation uint texture : TEXCOORD1; // 1 + bindless index, 0 = untextured
    nointerpolation float cutoff : TEXCOORD2; // alpha below this is cut out (hair, lashes)
    float3 retroDiffuse : COLOR1;  // Retro shading: Gouraud lighting (retro.slang)
    float4 retroSpecular : COLOR2; // rgb: specular, a: fog
};

float4x4 skinMatrix(float4x4 *joints, SkinnedVertex v)
{
    return joints[v.joints.x] * v.weights.x + joints[v.joints.y] * v.weights.y
        + joints[v.joints.z] * v.weights.z + joints[v.joints.w] * v.weights.w;
}

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    SkinnedVertex v = push.vertices[vertexId];
    SceneData scene = push.scene[0];
    DrawTransforms transforms = push.transforms[0];

    float4x4 world = mul(transforms.model, skinMatrix(push.joints, v));
    float4x4 previous = mul(transforms.previous, skinMatrix(push.previousJoints, v));

    float3 position = v.position.xyz + v.blinkPosition.xyz * transforms.expression.x +
        v.relaxedPosition.xyz * transforms.expression.z + v.mouthPosition.xyz * transforms.mouth.x;
    float3 previousPosition = v.position.xyz + v.blinkPosition.xyz * transforms.expression.y +
        v.relaxedPosition.xyz * transforms.expression.w + v.mouthPosition.xyz * transforms.mouth.y;
    float4 worldPos = mul(world, float4(position, 1.0));
    float2 tissueWeights = float2(v.blinkPosition.w, v.relaxedPosition.w);
    worldPos.y += dot(tissueWeights, transforms.tissueOffset.xy);
    float4 previousWorld = mul(previous, float4(previousPosition, 1.0));
    previousWorld.y += dot(tissueWeights, transforms.tissueOffset.zw);
    VSOut output;
    output.position = mul(scene.viewProj, worldPos);
    output.worldPos = worldPos.xyz;
    output.currentClip = mul(scene.viewProjNoJitter, worldPos);
    output.previousClip =
        mul(scene.previousViewProj, previousWorld);
    float3 normal = v.normal.xyz + v.blinkNormal.xyz * transforms.expression.x;
    output.normal = mul(world, float4(normal, 0.0)).xyz;
    output.color = v.color;
    output.uv = v.texcoord.xy;
    output.texture = uint(v.texcoord.z);
    output.cutoff = v.texcoord.w;
    output.retroDiffuse = float3(0.0);
    output.retroSpecular = float4(0.0);
    if (scene.characterShadingStyle == kRetroStyle)
    {
        // Two-sided lighting (GL_LIGHT_MODEL_TWO_SIDE): light the side that faces the camera.
        float3 n = normalize(output.normal);
        if (dot(n, scene.cameraPos.xyz - worldPos.xyz) < 0.0)
            n = -n;
        float3 specular = retroSpecularColor(v.color.rgb, kCharacterRoughness, 0.0);
        RetroLight light =
            retroLight(scene, worldPos.xyz, n, specular, retroShininess(kCharacterRoughness));
        output.retroDiffuse = light.diffuse;
        output.retroSpecular = float4(light.specular, light.fog);
    }
    return output;
}

[shader("fragment")]
SceneOutput fragmentMain(VSOut input)
{
    SceneOutput output = shade(input);
    output.motion.xy = motionVector(input.currentClip, input.previousClip);
    return output;
}

SceneOutput shade(VSOut input)
{
    SceneData scene = push.scene[0];
    float4 albedo = input.color;
    if (input.texture > 0)
    {
        // Biased towards finer mips when upscaling, so textures are as sharp as the output.
        albedo *= gTextures[NonUniformResourceIndex(input.texture - 1)].SampleBias(
            gSamplers[push.sampler], input.uv, scene.jitter.z);
        if (albedo.a < input.cutoff)
            discard;
    }
    if (scene.characterShadingStyle == kRetroStyle)
        return unlitOutput(retroShade(
            scene, albedo.rgb, input.retroDiffuse, input.retroSpecular.rgb, input.retroSpecular.a));
    // Thin, two-sided parts (hair, clothing): light the side that faces the camera.
    float3 normal = input.normal;
    if (dot(normal, scene.cameraPos.xyz - input.worldPos) < 0.0)
        normal = -normal;
    Surface surface = {albedo.rgb, normal, input.worldPos, kCharacterRoughness, 0.0, float4(0.0)};
    return shadeSurface(scene, surface, scene.characterShadingStyle);
}

// Shadow map: depth only, from the sun's point of view.
[shader("vertex")]
float4 shadowVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    SkinnedVertex v = push.vertices[vertexId];
    DrawTransforms transforms = push.transforms[0];
    float4x4 world = mul(transforms.model, skinMatrix(push.joints, v));
    float3 local = v.position.xyz + v.blinkPosition.xyz * transforms.expression.x +
        v.relaxedPosition.xyz * transforms.expression.z + v.mouthPosition.xyz * transforms.mouth.x;
    float4 position = mul(world, float4(local, 1.0));
    position.y += dot(float2(v.blinkPosition.w, v.relaxedPosition.w), transforms.tissueOffset.xy);
    return mul(push.scene[0].shadowViewProj[push.cascade], position);
}

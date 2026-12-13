// Animated characters: each vertex is moved by up to 4 joint matrices (linear blend skinning).
import common;
import environment_map;
import lighting;
import retro;

// A vertex as stored, 48 bytes (see gfx/vertex_packing.hpp for the layout).
struct PackedSkinnedVertex
{
    uint4 a;
    uint4 b;
    uint4 c;
};
// Expression and body shape offsets as half floats, only for the vertices that have them.
struct PackedMorph
{
    uint4 a;
    uint4 b;
    uint4 c;
    uint4 d;
};
static const uint kNoMorph = 0xffffffff;

struct SkinnedPush
{
    SceneData* scene;
    PackedSkinnedVertex* vertices;
    PackedMorph* morphs;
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
    float3 normal : NORMAL0;
    float4 color : COLOR0;
    float2 uv : TEXCOORD0;
    nointerpolation uint texture : TEXCOORD1; // 1 + bindless index, 0 = untextured
    nointerpolation float cutoff : TEXCOORD2; // alpha below this is cut out (hair, lashes)
    float3 retroDiffuse : COLOR1;  // Retro shading: Gouraud lighting (retro.slang)
    float4 retroSpecular : COLOR2; // rgb: specular, a: fog
};

struct SkinnedVertex
{
    float3 position;
    float3 normal;
    float4 color;
    uint4 joints;
    float4 weights;
    float2 uv;
    uint texture; // 1 + bindless index, 0 = untextured
    float cutoff;
    float3 blinkPosition;
    float3 blinkNormal;
    float3 relaxedPosition;
    float3 mouthPosition;  // with the mouth open ("aa")
    float2 tissueWeights; // left, right: how much the tissue offset moves this vertex
    // Soft tissue size offsets per unit of growth (upper body, lower body; see TissueShape).
    float3 tissueFuller[2];
    float3 tissueSlimmer[2];
};

float4 unorm8x4(uint packed)
{
    return float4(uint4(packed, packed >> 8, packed >> 16, packed >> 24) & 0xff) / 255.0;
}

float2 halves(uint packed)
{
    return unpackHalf2x16ToFloat(packed); // GLSL.std.450: no 16-bit shader features needed
}

SkinnedVertex loadVertex(uint vertexId)
{
    PackedSkinnedVertex packed = push.vertices[vertexId];
    SkinnedVertex v;
    v.position = asfloat(packed.a.xyz);
    v.normal = octahedralDecode(float2(packed.a.w & 0xffff, packed.a.w >> 16) / 65535.0);
    float4 color = unorm8x4(packed.b.x);
    float3 low = color.rgb / 12.92; // sRGB-encoded, so 8 bits are enough in the darks
    float3 high = pow((color.rgb + 0.055) / 1.055, 2.4);
    v.color = float4(select(color.rgb <= 0.04045, low, high), color.a);
    v.weights = unorm8x4(packed.b.y);
    v.joints = uint4(packed.b.z & 0xffff, packed.b.z >> 16, packed.b.w & 0xffff, packed.b.w >> 16);
    v.uv = asfloat(packed.c.xy);
    v.texture = packed.c.z & 0xffff;
    v.cutoff = float((packed.c.z >> 16) & 0xff) / 255.0;
    v.blinkPosition = float3(0.0);
    v.blinkNormal = float3(0.0);
    v.relaxedPosition = float3(0.0);
    v.mouthPosition = float3(0.0);
    v.tissueWeights = float2(0.0);
    for (uint part = 0; part < 2; ++part)
    {
        v.tissueFuller[part] = float3(0.0);
        v.tissueSlimmer[part] = float3(0.0);
    }
    if (packed.c.w != kNoMorph)
    {
        PackedMorph morph = push.morphs[packed.c.w];
        float2 h0 = halves(morph.a.x);
        float2 h1 = halves(morph.a.y);
        float2 h2 = halves(morph.a.z);
        float2 h3 = halves(morph.a.w);
        float2 h4 = halves(morph.b.x);
        float2 h5 = halves(morph.b.y);
        v.blinkPosition = float3(h0, h1.x);
        v.blinkNormal = float3(h1.y, h2);
        v.relaxedPosition = float3(h3, h4.x);
        v.mouthPosition = float3(h4.y, h5);
        v.tissueWeights = halves(morph.b.z);
        float2 s0 = halves(morph.b.w);
        float2 s1 = halves(morph.c.x);
        float2 s2 = halves(morph.c.y);
        float2 s3 = halves(morph.c.z);
        float2 s4 = halves(morph.c.w);
        float2 s5 = halves(morph.d.x);
        v.tissueFuller[0] = float3(s0, s1.x);
        v.tissueSlimmer[0] = float3(s1.y, s2);
        v.tissueFuller[1] = float3(s3, s4.x);
        v.tissueSlimmer[1] = float3(s4.y, s5);
    }
    return v;
}

// The soft tissue size offsets for `size` (upper, lower: growth, see tissueGrowth).
float3 tissueShape(SkinnedVertex v, float2 size)
{
    float3 offset = float3(0.0);
    for (uint part = 0; part < 2; ++part)
        offset += v.tissueFuller[part] * max(size[part], 0.0) +
            v.tissueSlimmer[part] * max(-size[part], 0.0);
    return offset;
}

float4x4 skinMatrix(float4x4 *joints, SkinnedVertex v)
{
    return joints[v.joints.x] * v.weights.x + joints[v.joints.y] * v.weights.y
        + joints[v.joints.z] * v.weights.z + joints[v.joints.w] * v.weights.w;
}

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
    SkinnedVertex v = loadVertex(vertexId);
    SceneData scene = push.scene[0];
    DrawTransforms transforms = push.transforms[0];

    float4x4 world = mul(transforms.model, skinMatrix(push.joints, v));

    float3 position = v.position + v.blinkPosition * transforms.expression.x +
        v.relaxedPosition * transforms.expression.z + v.mouthPosition * transforms.mouth.x +
        tissueShape(v, transforms.tissueSize.xy);
    float4 worldPos = mul(world, float4(position, 1.0));
    worldPos.y += dot(v.tissueWeights, transforms.tissueOffset.xy);
    VSOut output;
    output.position = mul(scene.viewProj, worldPos);
    output.worldPos = worldPos.xyz;
    previousClip = float3(0.0);
    if (scene.jitter.w != 0.0)
    {
        float4x4 previous = mul(transforms.previous, skinMatrix(push.previousJoints, v));
        float3 previousPosition = v.position + v.blinkPosition * transforms.expression.y +
            v.relaxedPosition * transforms.expression.w + v.mouthPosition * transforms.mouth.y +
            tissueShape(v, transforms.tissueSize.zw);
        float4 previousWorld = mul(previous, float4(previousPosition, 1.0));
        previousWorld.y += dot(v.tissueWeights, transforms.tissueOffset.zw);
        previousClip = mul(scene.previousViewProj, previousWorld).xyw;
    }
    float3 normal = v.normal + v.blinkNormal * transforms.expression.x;
    output.normal = mul(world, float4(normal, 0.0)).xyz;
    output.color = v.color;
    output.uv = v.uv;
    output.texture = v.texture;
    output.cutoff = v.cutoff;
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
float4 reflectionMain(VSOut input) : SV_Target0
{
    return shade(input).color;
}

SceneOutput shadeScene(MotionVertex input)
{
    SceneOutput output = shade(input.surface);
    output.motion.xy = motionVector(push.scene[0], input.surface.position.xy, input.previousClip);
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
    Surface surface = {
        albedo.rgb, normal, input.worldPos, kCharacterRoughness, 0.0, float4(0.0), float3(0.0), 1.0};
    return shadeSurface(scene, surface, scene.characterShadingStyle);
}

// Shadow map: depth only, from the sun's point of view.
[shader("vertex")]
float4 shadowVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    SkinnedVertex v = loadVertex(vertexId);
    DrawTransforms transforms = push.transforms[0];
    float4x4 world = mul(transforms.model, skinMatrix(push.joints, v));
    float3 local = v.position + v.blinkPosition * transforms.expression.x +
        v.relaxedPosition * transforms.expression.z + v.mouthPosition * transforms.mouth.x +
        tissueShape(v, transforms.tissueSize.xy);
    float4 position = mul(world, float4(local, 1.0));
    position.y += dot(v.tissueWeights, transforms.tissueOffset.xy);
    return mul(push.scene[0].shadowViewProj[push.cascade], position);
}


[shader("fragment")]
SceneOutput fragmentMain(MotionVertex input)
{
    return shadeScene(input);
}

[shader("fragment")]
OccludedOutput occludedMain(MotionVertex input)
{
    SceneOutput lit = shadeScene(input);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput directMain(MotionVertex input)
{
    SceneOutput lit = shadeScene(input);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

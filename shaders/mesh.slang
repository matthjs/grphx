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
    TexturedVertex* textured;   // per vertex, or null without materials
    TexturedMaterial* materials;
    uint cascade; // shadow pass only
    uint sampler; // for material textures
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

// A textured mesh's vertex (gfx::TexturedVertex) on top: its own pipelines, so meshes without
// materials pay nothing for them.
struct TexturedVSOut
{
    VSOut surface;
    float2 uv : TEXCOORD2;
    float4 tangent : TANGENT0; // xyz in world space, w: bitangent sign
    nointerpolation uint materialId : TEXCOORD3;
};

// Only the main view needs the previous pose. In reflections the compiler can drop it.
struct MotionVertex
{
    VSOut surface;
    float3 previousClip : POSITION2;
};

struct TexturedMotionVertex
{
    TexturedVSOut textured;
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

[shader("vertex")]
TexturedMotionVertex texturedVertexMain(uint vertexId : SV_VertexID)
{
    TexturedMotionVertex result;
    result.textured = buildTexturedVertex(vertexId, result.previousClip);
    return result;
}

[shader("vertex")]
TexturedVSOut texturedReflectionVertex(uint vertexId : SV_VertexID)
{
    float3 unused;
    return buildTexturedVertex(vertexId, unused);
}

TexturedVSOut buildTexturedVertex(uint vertexId, out float3 previousClip)
{
    TexturedVSOut output;
    output.surface = buildVertex(vertexId, previousClip);
    TexturedVertex t = push.textured[vertexId];
    float4x4 model = push.transforms[0].model;
    output.uv = t.texcoord.xy;
    output.tangent = float4(mul(model, float4(t.tangent.xyz, 0.0)).xyz, t.tangent.w);
    output.materialId = uint(t.texcoord.z);
    return output;
}

VSOut buildVertex(uint vertexId, out float3 previousClip)
{
    Vertex v = push.vertices[vertexId];
    SceneData scene = push.scene[0];
    DrawTransforms transforms = push.transforms[0];

    float4 world = mul(transforms.model, float4(v.position.xyz, 1.0));
    VSOut output;
    output.position = mul(scene.viewProj, world);
    output.worldPos = world.xyz;
    previousClip = float3(0.0);
    if (scene.jitter.w != 0.0)
    {
        float4 previous = mul(transforms.previous, float4(v.position.xyz, 1.0));
        previousClip = mul(scene.previousViewProj, previous).xyw;
    }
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
float4 texturedReflectionMain(TexturedVSOut input) : SV_Target0
{
    return shadeTextured(input).color;
}

[shader("fragment")]
float4 maskedReflectionMain(TexturedVSOut input, bool front : SV_IsFrontFace) : SV_Target0
{
    return shadeTextured(cutOut(input, front)).color;
}

// Cut-out (masked) meshes, foliage: the alpha test, and leaves lit from whichever side faces
// the camera. Only these pipelines discard, so opaque meshes keep the GPU's early depth tests.
TexturedVSOut cutOut(TexturedVSOut input, bool front)
{
    clip(coverage(input.uv, input.materialId));
    if (!front)
        input.surface.normal = -input.surface.normal;
    return input;
}

// The base colour's alpha above the cutoff. Mips average a leaf's edge with the gaps around it,
// so coverage would shrink with distance until trees go bald; scaling alpha up with the mip
// level keeps it (Castaño, "Computing alpha mipmaps").
float coverage(float2 uv, uint materialId)
{
    TexturedMaterial m = push.materials[materialId];
    if (m.textures.x == kNoTexture)
        return 1.0;
    SamplerState sampler = gSamplers[push.sampler];
    Texture2D texture = gTextures[NonUniformResourceIndex(m.textures.x)];
    float alpha = texture.SampleBias(sampler, uv, push.scene[0].jitter.z).a * m.baseColor.a;
    float level = max(texture.CalculateLevelOfDetail(sampler, uv), 0.0);
    return alpha * (1.0 + 0.25 * level) - m.alpha.x;
}

// Shadow maps for masked meshes: the leaves' shapes, not their cards.
struct MaskedShadowVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint materialId : TEXCOORD1;
};

[shader("vertex")]
MaskedShadowVertex maskedShadowVertex(uint vertexId : SV_VertexID)
{
    Vertex v = push.vertices[vertexId];
    TexturedVertex t = push.textured[vertexId];
    float4 world = mul(push.transforms[0].model, float4(v.position.xyz, 1.0));
    MaskedShadowVertex output;
    output.position = mul(push.scene[0].shadowViewProj[push.cascade], world);
    output.uv = t.texcoord.xy;
    output.materialId = uint(t.texcoord.z);
    return output;
}

[shader("fragment")]
void maskedShadowMain(MaskedShadowVertex input)
{
    clip(coverage(input.uv, input.materialId));
}

SceneOutput withMotion(SceneOutput output, float4 position, float3 previousClip)
{
    output.motion.xy = motionVector(push.scene[0], position.xy, previousClip);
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
    if (input.color.a < 0.5)
    {
        float4 wet = wetShore(scene, input.worldPos, albedo, roughness);
        albedo = wet.rgb;
        roughness = wet.a;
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
        input.emission,
        1.0};
    return shadeSurface(scene, surface, scene.shadingStyle);
}

// A mesh with a glTF material (never mirror glass). Retro shading keeps the vertex colours.
SceneOutput shadeTextured(TexturedVSOut textured)
{
    VSOut input = textured.surface;
    SceneData scene = push.scene[0];
    if (retroFrame(scene))
        return shade(input);
    Surface surface = {
        input.color.rgb,
        input.normal,
        input.worldPos,
        input.material.x,
        input.material.y,
        input.layers,
        input.emission,
        1.0};
    surface = applyMaterial(scene, textured, surface);
    if (input.color.a < 0.5) // terrain: the material replaced its colour, so wet its shore again
    {
        float4 wet = wetShore(scene, input.worldPos, surface.albedo, surface.roughness);
        surface.albedo = wet.rgb;
        surface.roughness = wet.a;
    }
    return shadeSurface(scene, surface, scene.shadingStyle);
}

// The terrain by the lake: sand along the shore and on the bed, darker and glossier where wet.
// Returns the albedo (rgb) and roughness (a). By value, not inout: out-parameters can become
// memory the GPU spills to (measured on Apple through MoltenVK).
float4 wetShore(SceneData scene, float3 worldPos, float3 albedo, float roughness)
{
    if (!inLake(scene, worldPos))
        return float4(albedo, roughness);
    float above = worldPos.y - scene.water.x;
    albedo = lerp(albedo, float3(0.34, 0.30, 0.21), 1.0 - smoothstep(0.1, 0.6, above));
    float wet = 1.0 - smoothstep(-0.05, 0.2, above);
    albedo *= lerp(1.0, 0.6, wet);
    return float4(albedo, lerp(roughness, 0.4, wet));
}

// A glTF material's textures and factors in place of the vertex's own values.
Surface applyMaterial(SceneData scene, TexturedVSOut detail, Surface surface)
{
    VSOut input = detail.surface;
    TexturedMaterial m = push.materials[detail.materialId];
    SamplerState sampler = gSamplers[push.sampler];
    // Biased towards finer mips when upscaling, so textures are as sharp as the output.
    float bias = scene.jitter.z;
    float4 base = m.baseColor;
    if (m.textures.x != kNoTexture)
        base *= gTextures[NonUniformResourceIndex(m.textures.x)].SampleBias(sampler, detail.uv, bias);
    // The terrain's vertex colour holds other data (alpha 0, see shade): no tint there.
    float3 tint = input.color.a < 0.5 ? float3(1.0) : input.color.rgb;
    surface.albedo = tint * base.rgb;
    float roughness = m.factors.x;
    float metallic = m.factors.y;
    if (m.textures.z != kNoTexture)
    {
        float4 packed =
            gTextures[NonUniformResourceIndex(m.textures.z)].SampleBias(sampler, detail.uv, bias);
        roughness *= packed.g;
        metallic *= packed.b;
    }
    surface.roughness = roughness;
    surface.metallic = metallic;
    if (m.textures.w != kNoTexture)
    {
        float occlusion =
            gTextures[NonUniformResourceIndex(m.textures.w)].SampleBias(sampler, detail.uv, bias).r;
        surface.occlusion = lerp(1.0, occlusion, m.factors.w);
    }
    if (m.textures.y != kNoTexture && any(detail.tangent.xyz != 0.0))
    {
        float3 local =
            gTextures[NonUniformResourceIndex(m.textures.y)].SampleBias(sampler, detail.uv, bias).xyz
            * 2.0 - 1.0;
        local.xy *= m.factors.z;
        float3 n = normalize(input.normal);
        float3 t = normalize(detail.tangent.xyz - n * dot(n, detail.tangent.xyz));
        float3 b = cross(n, t) * detail.tangent.w;
        surface.normal = normalize(t * local.x + b * local.y + n * local.z);
    }
    float3 emission = m.emission.rgb;
    if (m.emissiveTexture.x != kNoTexture)
        emission *= gTextures[NonUniformResourceIndex(m.emissiveTexture.x)]
                        .SampleBias(sampler, detail.uv, bias)
                        .rgb;
    surface.emission = emission;
    return surface;
}

// Shadow map: depth only, from the sun's point of view.
[shader("vertex")]
float4 shadowVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    Vertex v = push.vertices[vertexId];
    float4 world = mul(push.transforms[0].model, float4(v.position.xyz, 1.0));
    return mul(push.scene[0].shadowViewProj[push.cascade], world);
}


[shader("fragment")]
SceneOutput fragmentMain(MotionVertex input)
{
    return withMotion(shade(input.surface), input.surface.position, input.previousClip);
}

[shader("fragment")]
OccludedOutput occludedMain(MotionVertex input)
{
    SceneOutput lit = withMotion(shade(input.surface), input.surface.position, input.previousClip);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput directMain(MotionVertex input)
{
    SceneOutput lit = withMotion(shade(input.surface), input.surface.position, input.previousClip);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

[shader("fragment")]
SceneOutput texturedFragmentMain(TexturedMotionVertex input)
{
    return withMotion(shadeTextured(input.textured), input.textured.surface.position, input.previousClip);
}

[shader("fragment")]
OccludedOutput texturedOccludedMain(TexturedMotionVertex input)
{
    SceneOutput lit = withMotion(shadeTextured(input.textured), input.textured.surface.position, input.previousClip);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput texturedDirectMain(TexturedMotionVertex input)
{
    SceneOutput lit = withMotion(shadeTextured(input.textured), input.textured.surface.position, input.previousClip);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

[shader("fragment")]
SceneOutput maskedFragmentMain(TexturedMotionVertex input, bool front : SV_IsFrontFace)
{
    TexturedVSOut cut = cutOut(input.textured, front);
    return withMotion(shadeTextured(cut), cut.surface.position, input.previousClip);
}

[shader("fragment")]
OccludedOutput maskedOccludedMain(TexturedMotionVertex input, bool front : SV_IsFrontFace)
{
    TexturedVSOut cut = cutOut(input.textured, front);
    SceneOutput lit = withMotion(shadeTextured(cut), cut.surface.position, input.previousClip);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput maskedDirectMain(TexturedMotionVertex input, bool front : SV_IsFrontFace)
{
    TexturedVSOut cut = cutOut(input.textured, front);
    SceneOutput lit = withMotion(shadeTextured(cut), cut.surface.position, input.previousClip);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

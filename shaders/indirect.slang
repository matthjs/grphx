// Adds the sky light back onto the scene, after ambient occlusion: diffuse sky light times the
// occlusion, sky reflections times the specular occlusion derived from it (Lagarde 2014). The
// scene pass wrote both to their own targets (see SceneOutput in lighting.slang).
import common;

struct IndirectPush
{
    uint target;   // bindless storage image: the HDR scene, read and written
    uint diffuse;  // bindless textures
    uint specular;
    uint ao;
    uint sampler;
    uint width;
    uint height;
    int aoEnabled;
};
[[vk::push_constant]] ConstantBuffer<IndirectPush> push;

// Occlusion of a reflection lobe: smooth surfaces seen head-on are occluded less than their
// ambient occlusion says, rough ones and grazing views about as much.
float specularOcclusion(float nv, float ao, float roughness)
{
    return saturate(pow(nv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    float4 diffuse = gTextures[push.diffuse].Load(int3(id.xy, 0));
    float4 specular = gTextures[push.specular].Load(int3(id.xy, 0));
    float ao = 1.0;
    if (push.aoEnabled != 0)
    {
        float2 uv = (float2(id.xy) + 0.5) / float2(push.width, push.height);
        ao = blurredAo(gTextures[push.ao], gSamplers[push.sampler], uv);
    }
    float3 sky = diffuse.rgb * ao + specular.rgb * specularOcclusion(diffuse.a, ao, specular.a);
    float4 color = gStorageImages[push.target][id.xy];
    gStorageImages[push.target][id.xy] = float4(color.rgb + sky, color.a);
}

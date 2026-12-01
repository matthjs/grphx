// Builds the atmosphere lookup tables (see atmosphere.slang) with compute shaders.
import common;
import atmosphere;

struct LutPush
{
    SceneData *scene;
    uint target; // bindless storage image
    uint width;
    uint height;
};
[[vk::push_constant]] ConstantBuffer<LutPush> push;

// Optical depth from a point to the top of the atmosphere; zero light if the ground is in the way.
[shader("compute")]
[numthreads(8, 8, 1)]
void transmittanceMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    float radius;
    float cosZenith;
    transmittanceParameters((float2(id.xy) + 0.5) / float2(push.width, push.height), radius, cosZenith);

    float3 origin = float3(0.0, radius, 0.0);
    float3 direction = float3(sqrt(saturate(1.0 - cosZenith * cosZenith)), cosZenith, 0.0);
    float3 result = 0.0;
    if (raySphere(origin, direction, kGroundRadius) < 0.0)
    {
        float distance = raySphere(origin, direction, kTopRadius);
        const uint kSteps = 40;
        float step = distance / float(kSteps);
        float3 depth = 0.0;
        for (uint idx = 0; idx < kSteps; ++idx)
        {
            float3 position = origin + direction * (float(idx) + 0.5) * step;
            depth += medium(length(position) - kGroundRadius).extinction * step;
        }
        result = exp(-depth);
    }
    gStorageImages[push.target][id.xy] = float4(result, 1.0);
}

// Single scattering along each view ray, plus a cheap multiple-scattering term.
[shader("compute")]
[numthreads(8, 8, 1)]
void skyViewMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= push.width || id.y >= push.height)
        return;
    SceneData scene = push.scene[0];
    float3 direction = skyViewDirection((float2(id.xy) + 0.5) / float2(push.width, push.height));
    float sunY = clamp(scene.sunDir.y, -1.0, 1.0);
    float3 sun = float3(0.0, sunY, sqrt(1.0 - sunY * sunY)); // sun at azimuth 0 in this frame

    float3 origin = float3(0.0, planetRadius(scene.cameraPos.y), 0.0);
    float ground = raySphere(origin, direction, kGroundRadius);
    float distance = ground > 0.0 ? ground : raySphere(origin, direction, kTopRadius);

    float cosTheta = dot(direction, sun);
    float phaseR = rayleighPhase(cosTheta);
    float phaseM = miePhase(cosTheta);

    const uint kSteps = 32;
    float step = distance / float(kSteps);
    float3 luminance = 0.0;
    float3 throughput = 1.0;
    for (uint idx = 0; idx < kSteps; ++idx)
    {
        float3 position = origin + direction * (float(idx) + 0.5) * step;
        float radius = length(position);
        Medium m = medium(radius - kGroundRadius);
        float3 sunTransmittance = transmittance(scene, radius, dot(position / radius, sun));

        float3 single = (m.rayleigh * phaseR + m.mie * phaseM) * sunTransmittance;
        float3 multiple = (m.rayleigh + m.mie) * sunTransmittance * 0.12; // light bounced around
        float3 scattering = single + multiple;

        // Integrate over the step exactly (energy conserving).
        float3 stepTransmittance = exp(-m.extinction * step);
        luminance += throughput * (scattering - scattering * stepTransmittance) / max(m.extinction, 1e-7);
        throughput *= stepTransmittance;
    }
    gStorageImages[push.target][id.xy] = float4(luminance, 1.0);
}

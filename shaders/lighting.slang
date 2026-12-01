// Surface lighting shared by all geometry.
module lighting;

import common;
import atmosphere;
import shading;
import shadows;

// Light from the sky dome: the sky's own color from above, bounce light from the ground below.
public float3 ambientLight(SceneData scene, float3 n)
{
    float3 sky = skyLuminance(scene, float3(0.0, 1.0, 0.0)) * 0.6
        + skyLuminance(scene, normalize(float3(1.0, 0.2, 0.0))) * 0.4;
    float3 bounce = scene.groundColor.rgb * sunLight(scene) * 0.15;
    return lerp(bounce, sky, n.y * 0.5 + 0.5) * scene.lighting.x;
}

// Exponential height fog: thick in the valleys, thinning with altitude.
public float3 applyFog(SceneData scene, float3 color, float3 worldPos)
{
    float3 toPoint = worldPos - scene.cameraPos.xyz;
    float distance = length(toPoint);
    float3 direction = toPoint / distance;
    float falloff = max(scene.lighting.y, 1e-4);

    // Integral of density * exp(-falloff * height) along the view ray.
    float heightChange = direction.y * distance * falloff;
    float rayFactor = abs(heightChange) > 1e-3 ? (1.0 - exp(-heightChange)) / heightChange : 1.0;
    float depth = scene.fogDensity * exp(-falloff * scene.cameraPos.y) * distance * rayFactor;
    float fog = 1.0 - exp(-depth);
    return lerp(color, skyLuminance(scene, direction), fog);
}

public float3 shadeSurface(SceneData scene, float3 albedo, float3 normal, float3 worldPos)
{
    float3 n = normalize(normal);
    float3 l = normalize(scene.sunDir.xyz);
    float shadow = sunShadow(scene, worldPos, n);

    if (scene.debugView == 1) // normals
        return n * 0.5 + 0.5;
    if (scene.debugView == 2) // distance from camera
        return (1.0 - exp(-length(worldPos - scene.cameraPos.xyz) * 0.02)).xxx;
    if (scene.debugView == 3) // shadows, tinted per cascade
    {
        float3 tints[4] = {float3(1, 0.6, 0.6), float3(0.6, 1, 0.6), float3(0.6, 0.6, 1), float3(1, 1, 0.6)};
        return tints[shadowCascade(scene, viewDepth(scene, worldPos))] * (0.2 + 0.8 * shadow);
    }
    if (scene.debugView == 5) // cloud shadows
        return cloudShadow(scene, worldPos).xxx;

    float3 direct = sunLight(scene) * diffuseStyled(scene.shadingStyle, n, l) * shadow;
    return applyFog(scene, albedo * (direct + ambientLight(scene, n)), worldPos);
}

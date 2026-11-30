// Surface lighting shared by all geometry.
module lighting;

import common;
import shading;
import shadows;

// Light from the sky dome: blue from above, green-brown bounce light from below.
public float3 ambientLight(SceneData scene, float3 n)
{
    float3 sky = lerp(scene.skyHorizon.rgb, scene.skyZenith.rgb, 0.6);
    float3 hemisphere = lerp(scene.groundColor.rgb * 0.35, sky, n.y * 0.5 + 0.5);
    return hemisphere * scene.lighting.x;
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
    return lerp(color, skyColor(scene, direction), fog);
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

    float3 direct = scene.sunColor.rgb * diffuseStyled(scene.shadingStyle, n, l) * shadow;
    return applyFog(scene, albedo * (direct + ambientLight(scene, n)), worldPos);
}

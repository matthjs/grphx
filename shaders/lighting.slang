// Surface lighting shared by static and skinned geometry.
module lighting;

import common;
import shading;

// Soft round shadow under the player, until real shadow maps arrive.
float blobShadow(SceneData scene, float3 worldPos)
{
    float radius = scene.blobShadow.w;
    if (radius <= 0.0)
        return 0.0;
    float3 offset = scene.blobShadow.xyz - worldPos;
    float height = offset.y;
    if (height < -0.2)
        return 0.0; // surface is above the player
    float distance = length(offset.xz);
    float size = radius * (1.0 + height * 0.15); // grows and fades as the player gets higher
    return smoothstep(size, size * 0.35, distance) * saturate(1.0 - height / 6.0) * 0.55;
}

public float3 shadeSurface(SceneData scene, float3 albedo, float3 normal, float3 worldPos, bool receiveBlobShadow)
{
    float3 n = normalize(normal);
    float3 toCamera = worldPos - scene.cameraPos.xyz;
    float distance = length(toCamera);

    if (scene.debugView == 1) // normals
        return n * 0.5 + 0.5;
    if (scene.debugView == 2) // distance from camera
        return (1.0 - exp(-distance * 0.02)).xxx;

    float3 l = normalize(scene.sunDir.xyz);
    // Ambient: sky light from above, bounced ground light from below.
    float3 skyLight = lerp(scene.skyHorizon.rgb, scene.skyZenith.rgb, 0.5);
    float3 ambient = lerp(scene.groundColor.rgb * 0.2, skyLight * 0.42, n.y * 0.5 + 0.5);
    float3 sun = scene.sunColor.rgb;
    if (receiveBlobShadow)
    {
        float shadow = blobShadow(scene, worldPos);
        sun *= 1.0 - shadow;
        ambient *= 1.0 - shadow * 0.6;
    }
    float3 color = shadeStyled(scene.shadingStyle, albedo, n, l, sun, ambient);

    // Distance fog blends into the sky color behind the object.
    float fog = 1.0 - exp(-distance * scene.fogDensity);
    return lerp(color, skyColor(scene, toCamera / distance), fog);
}

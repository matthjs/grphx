// Retro shading: the frame as a late-90s 3D card drew it through the OpenGL 1.2 fixed-function
// pipeline. One directional light plus a global ambient term, evaluated per vertex and
// interpolated across each triangle (Gouraud); the surface colour multiplies that light
// (GL_MODULATE) and Blinn-Phong specular is added after it (GL_SEPARATE_SPECULAR_COLOR); linear
// fog per vertex. Everything happens in gamma space with light clamped to [0, 1], as the
// framebuffers of the time had no HDR and no tonemapping. The present pass then reduces the
// image to 16 bits per pixel with an ordered dither (present.slang).
module retro;

import common;

public static const int kRetroStyle = 4; // ShadingStyle::Retro in src/gfx/render_settings.hpp

// Colours in gamma space, picked as an artist of the time would have picked them.
static const float3 kZenith = float3(0.22, 0.42, 0.85);
static const float3 kHorizon = float3(0.72, 0.82, 0.94);
static const float3 kSunSprite = float3(1.0, 0.96, 0.82);
static const float kSunSpriteSize = 0.9994; // cosine of its angular radius (about 2 degrees)
static const float kMaxShininess = 128.0;   // GL_SHININESS is limited to 0..128

// Is the whole frame drawn the retro way? (Characters follow the world, see renderer.cpp.)
public bool retroFrame(SceneData scene)
{
    return scene.shadingStyle == kRetroStyle;
}

public float3 toGamma(float3 linear)
{
    return pow(max(linear, 0.0), 1.0 / 2.2);
}

// The render targets hold linear light; present encodes it again before quantizing.
public float3 fromGamma(float3 color)
{
    return pow(saturate(color), 2.2);
}

// How much daylight there is: dusk dims the sky, the fog and the ambient light alike.
float daylight(SceneData scene)
{
    return lerp(0.12, 1.0, saturate(scene.sunDir.y * 4.0 + 0.2));
}

// The light's colour: the sun's hue at full strength, fading out as it sets.
float3 sunColor(SceneData scene)
{
    float3 color = scene.sunColor.rgb;
    float brightest = max(color.r, max(color.g, color.b));
    return color / max(brightest, 1e-6) * saturate(scene.sunDir.y * 6.0);
}

public float3 retroFogColor(SceneData scene)
{
    return kHorizon * daylight(scene);
}

// GL_LINEAR fog: 1 = clear, 0 = only fog.
public float retroFog(SceneData scene, float3 worldPos)
{
    float distance = length(worldPos - scene.cameraPos.xyz);
    float range = max(scene.retroFogEnd - scene.retroFogStart, 1e-3);
    return saturate((scene.retroFogEnd - distance) / range);
}

// The Blinn-Phong exponent that roughly matches a GGX roughness.
public float retroShininess(float roughness)
{
    float alpha = max(roughness * roughness, 1e-3);
    return clamp(2.0 / (alpha * alpha) - 2.0, 1.0, kMaxShininess);
}

// Specular colour for a material: white-ish for plastics, tinted by the colour for metals, and
// fading out on rough surfaces (the era had no energy conservation, just a strength slider).
public float3 retroSpecularColor(float3 albedo, float roughness, float metallic)
{
    float smoothness = 1.0 - roughness;
    return lerp(float3(0.5), toGamma(albedo), metallic) * smoothness * smoothness;
}

// What the vertex shader hands down, interpolated across the triangle.
public struct RetroLight
{
    public float3 diffuse;  // ambient plus sunlight, clamped: multiplied by the surface colour
    public float3 specular; // added on top
    public float fog;       // retroFog
};

// Fixed-function lighting of one vertex: global ambient + diffuse + Blinn-Phong specular.
public RetroLight retroLight(
    SceneData scene, float3 worldPos, float3 n, float3 specular, float shininess)
{
    float3 l = normalize(scene.sunDir.xyz);
    float3 v = normalize(scene.cameraPos.xyz - worldPos);
    float3 sun = sunColor(scene);
    float nl = dot(n, l);
    RetroLight light;
    light.diffuse = saturate(scene.retroAmbient * daylight(scene) + sun * max(nl, 0.0));
    light.specular = float3(0.0);
    if (nl > 0.0) // OpenGL lights the specular term on the lit side only
    {
        float nh = max(dot(n, normalize(l + v)), 0.0);
        light.specular = saturate(sun * specular * pow(nh, shininess));
    }
    light.fog = retroFog(scene, worldPos);
    return light;
}

// One pixel: the (texture or vertex) colour modulated by the interpolated light, then fog.
// Takes and returns linear light, like the rest of the renderer.
// `emission`: GL_EMISSION, a colour added before the clamp (gamma space).
public float3 retroShade(
    SceneData scene,
    float3 albedo,
    float3 diffuse,
    float3 specular,
    float fog,
    float3 emission = float3(0.0))
{
    float3 color = saturate(toGamma(albedo) * diffuse + specular + emission);
    return fromGamma(lerp(retroFogColor(scene), color, fog));
}

// The sky: a gradient from the horizon up, and the sun as a hard-edged sprite with a halo.
public float3 retroSky(SceneData scene, float3 direction)
{
    float3 sky = lerp(kHorizon, kZenith, sqrt(saturate(direction.y))) * daylight(scene);
    float3 l = normalize(scene.sunDir.xyz);
    float facing = dot(direction, l);
    sky += sunColor(scene) * pow(saturate(facing), 96.0) * 0.35;
    if (facing > kSunSpriteSize && l.y > -0.02)
        sky = kSunSprite;
    return fromGamma(sky);
}

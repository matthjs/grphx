// Shading models, selectable live in dev mode. Add a new style by implementing IShadingModel.
module shading;

public interface IShadingModel
{
    float3 shade(float3 albedo, float3 normal, float3 lightDir, float3 lightColor, float3 ambient);
}

// Soft, painterly: light wraps around the object, shadows never go fully dark.
public struct SoftShading : IShadingModel
{
    public float3 shade(float3 albedo, float3 n, float3 l, float3 lightColor, float3 ambient)
    {
        float wrap = saturate(dot(n, l) * 0.5 + 0.5);
        return albedo * (lightColor * wrap * wrap * 0.6 + ambient);
    }
}

// Anime-style: hard light bands.
public struct ToonShading : IShadingModel
{
    public float3 shade(float3 albedo, float3 n, float3 l, float3 lightColor, float3 ambient)
    {
        float ndl = dot(n, l);
        float band = ndl > 0.35 ? 1.0 : (ndl > -0.1 ? 0.55 : 0.3);
        return albedo * (lightColor * band * 0.6 + ambient);
    }
}

// Plain physically-motivated diffuse.
public struct LambertShading : IShadingModel
{
    public float3 shade(float3 albedo, float3 n, float3 l, float3 lightColor, float3 ambient)
    {
        return albedo * (lightColor * saturate(dot(n, l)) / 3.14159 * 2.0 + ambient);
    }
}

float3 shadeWith<S : IShadingModel>(S model, float3 albedo, float3 n, float3 l, float3 lightColor, float3 ambient)
{
    return model.shade(albedo, n, l, lightColor, ambient);
}

// Runtime selection (values match ShadingStyle in src/gfx/render_settings.hpp).
public float3 shadeStyled(int style, float3 albedo, float3 n, float3 l, float3 lightColor, float3 ambient)
{
    switch (style)
    {
    case 1: return shadeWith(ToonShading(), albedo, n, l, lightColor, ambient);
    case 2: return shadeWith(LambertShading(), albedo, n, l, lightColor, ambient);
    default: return shadeWith(SoftShading(), albedo, n, l, lightColor, ambient);
    }
}

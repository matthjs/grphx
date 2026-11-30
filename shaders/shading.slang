// Shading models, selectable live in dev mode. Add a new style by implementing IShadingModel.
// Each returns how much of the sun's light reaches the surface (0..1) for normal n and light l.
module shading;

public interface IShadingModel
{
    float diffuse(float3 n, float3 l);
}

// Slightly wrapped Lambert: soft terminator, but the shadow side still goes dark.
public struct SoftShading : IShadingModel
{
    public float diffuse(float3 n, float3 l)
    {
        return saturate((dot(n, l) + 0.2) / 1.2);
    }
}

// Anime-style: hard light bands.
public struct ToonShading : IShadingModel
{
    public float diffuse(float3 n, float3 l)
    {
        float ndl = dot(n, l);
        return ndl > 0.3 ? 1.0 : (ndl > 0.0 ? 0.45 : 0.0);
    }
}

// Physically based diffuse.
public struct LambertShading : IShadingModel
{
    public float diffuse(float3 n, float3 l)
    {
        return saturate(dot(n, l));
    }
}

float diffuseWith<S : IShadingModel>(S model, float3 n, float3 l)
{
    return model.diffuse(n, l);
}

// Runtime selection (values match ShadingStyle in src/gfx/render_settings.hpp).
public float diffuseStyled(int style, float3 n, float3 l)
{
    switch (style)
    {
    case 1:
        return diffuseWith(ToonShading(), n, l);
    case 2:
        return diffuseWith(LambertShading(), n, l);
    default:
        return diffuseWith(SoftShading(), n, l);
    }
}

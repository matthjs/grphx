// Shading models, selectable live in dev mode. Add a new style by implementing IShadingModel.
// Each returns the light reflected towards the camera, including the albedo, per unit of incoming
// light. Lambert's 1/pi is folded into the sun's irradiance, so a white Lambert surface lit head-on
// returns 1.
module shading;

static const float kPi = 3.14159265;

// Everything a shading model may use about one surface point.
public struct ShadingInput
{
    public float3 albedo;
    public float3 n;        // unit surface normal
    public float3 l;        // unit vector towards the sun
    public float3 v;        // unit vector towards the camera
    public float roughness; // PBR only: 0 = mirror-smooth, 1 = fully rough
    public float metallic;  // PBR only: 0 = dielectric, 1 = metal
    public float3 energyCompensation; // PBR only: see multipleScattering
};

public interface IShadingModel
{
    float3 direct(ShadingInput s);  // sunlight
    float3 ambient(ShadingInput s); // diffuse light from the sky dome
}

// Slightly wrapped Lambert: soft terminator, but the shadow side still goes dark.
public struct SoftShading : IShadingModel
{
    public float3 direct(ShadingInput s)
    {
        return s.albedo * saturate((dot(s.n, s.l) + 0.2) / 1.2);
    }

    public float3 ambient(ShadingInput s)
    {
        return s.albedo;
    }
}

// Anime-style: hard light bands.
public struct ToonShading : IShadingModel
{
    public float3 direct(ShadingInput s)
    {
        float ndl = dot(s.n, s.l);
        return s.albedo * (ndl > 0.3 ? 1.0 : (ndl > 0.0 ? 0.45 : 0.0));
    }

    public float3 ambient(ShadingInput s)
    {
        return s.albedo;
    }
}

// Physically based diffuse.
public struct LambertShading : IShadingModel
{
    public float3 direct(ShadingInput s)
    {
        return s.albedo * saturate(dot(s.n, s.l));
    }

    public float3 ambient(ShadingInput s)
    {
        return s.albedo;
    }
}

// Reflectance looking straight at the surface: 4% for dielectrics, the albedo's colour for metals.
public float3 baseReflectance(ShadingInput s)
{
    return lerp(float3(0.04), s.albedo, s.metallic);
}

// A single-scattering GGX lobe loses the light that bounces between microfacets more than once,
// up to half on rough metals. Scale it back up (Fdez-Aguera 2019, as in Filament): with
// E = A + B the lobe's total reflectance for F0 = 1, the factor is 1 + F0 (1 / E - 1).
public float3 multipleScattering(ShadingInput s, float2 scaleBias)
{
    return 1.0 + baseReflectance(s) * (1.0 / max(scaleBias.x + scaleBias.y, 1e-3) - 1.0);
}

// Physically based: Lambert diffuse plus a Cook-Torrance specular lobe
//   f = (1 - F)(1 - metallic) albedo / pi + D F V
// with GGX distribution D, Schlick Fresnel F and the height-correlated Smith visibility
// V = G / (4 (n.l)(n.v)) (Heitz 2014), scaled up for multiple scattering.
public struct PbrShading : IShadingModel
{
    public float3 direct(ShadingInput s)
    {
        float nl = saturate(dot(s.n, s.l));
        if (nl <= 0.0)
            return float3(0.0);
        float nv = max(dot(s.n, s.v), 1e-4);
        float3 h = normalize(s.l + s.v);
        float nh = saturate(dot(s.n, h));
        float vh = saturate(dot(s.v, h));

        float alpha = max(s.roughness * s.roughness, 2e-3); // perceptual roughness squared
        float alpha2 = alpha * alpha;
        float lobe = nh * nh * (alpha2 - 1.0) + 1.0;
        float d = alpha2 / (kPi * lobe * lobe);
        float visibility = 0.5
            / (nl * sqrt(nv * nv * (1.0 - alpha2) + alpha2) + nv * sqrt(nl * nl * (1.0 - alpha2) + alpha2));
        float3 f0 = baseReflectance(s);
        float3 f = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);

        // Times pi: the diffuse term's 1/pi lives in the sun's irradiance, so the specular term
        // must be scaled by the same factor to keep the two in proportion.
        float3 specular = kPi * d * visibility * f * s.energyCompensation;
        float3 diffuse = (1.0 - f) * (1.0 - s.metallic) * s.albedo;
        return (diffuse + specular) * nl;
    }

    // Sky light reflected by the surface layer can't also scatter diffusely below it. Fresnel at
    // the view angle, damped on rough surfaces (Lagarde), estimates that share.
    public float3 ambient(ShadingInput s)
    {
        float3 f0 = baseReflectance(s);
        float nv = saturate(dot(s.n, s.v));
        float3 f = f0 + (max(float3(1.0 - s.roughness), f0) - f0) * pow(1.0 - nv, 5.0);
        return (1.0 - f) * (1.0 - s.metallic) * s.albedo;
    }
}

// Runtime selection (values match ShadingStyle in src/gfx/render_settings.hpp).
public float3 reflectedSun(int style, ShadingInput s)
{
    switch (style)
    {
    case 1:
        return ToonShading().direct(s);
    case 2:
        return LambertShading().direct(s);
    case 3:
        return PbrShading().direct(s);
    default:
        return SoftShading().direct(s);
    }
}

public float3 reflectedSky(int style, ShadingInput s)
{
    switch (style)
    {
    case 1:
        return ToonShading().ambient(s);
    case 2:
        return LambertShading().ambient(s);
    case 3:
        return PbrShading().ambient(s);
    default:
        return SoftShading().ambient(s);
    }
}

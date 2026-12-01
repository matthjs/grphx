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
    public bool eonDiffuse;           // PBR only: EON instead of Lambert diffuse
    // PBR only, filled in by lighting.slang from the BRDF table (all for the view direction):
    public float3 specularAlbedo;     // share of sky light the specular lobe reflects
    public float clearcoat;           // varnish layer strength (0 = none)
    public float clearcoatRoughness;
    public float clearcoatAlbedo;     // share of sky light the varnish reflects
    public float3 sheenColor;         // fibre sheen (0 = none)
    public float sheenRoughness;
    public float sheenAlbedo;         // share of sky light the sheen reflects, per unit colour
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

// --- EON: energy-preserving Oren-Nayar diffuse (Portsmouth, Kutz and Hill 2024; OpenPBR) ---
// Rough matte surfaces aren't Lambertian: their microfacets face the light more when lit and seen
// from the same side, so they brighten towards backscatter and look flatter. EON is Fujii's
// Oren-Nayar (FON) for single scattering, plus a lobe for the light that scatters between facets
// more than once, so it neither loses nor creates energy. Roughness r is in [0, 1].

static const float kFonConstant1 = 0.5 - 2.0 / (3.0 * kPi);
static const float kFonConstant2 = 2.0 / 3.0 - 28.0 / (15.0 * kPi);

// FON's directional albedo for cosine mu: a polynomial fit of the exact expression.
float fonAlbedo(float mu, float r)
{
    float m = 1.0 - mu;
    float gOverPi = m * (0.0571085289 + m * (0.491881867 + m * (-0.332181442 + m * 0.0714429953)));
    return (1.0 + r * gOverPi) / (1.0 + kFonConstant1 * r);
}

// The albedo of the multiple-scattering lobe.
float3 eonMultipleAlbedo(float3 rho, float averageFon)
{
    return rho * rho * averageFon / (1.0 - rho * (1.0 - averageFon));
}

// The EON BRDF times pi (our light carries Lambert's 1/pi). n.l and n.v must be positive.
float3 eonBrdf(float3 rho, float r, float3 n, float3 l, float3 v)
{
    float muI = dot(n, l);
    float muO = max(dot(n, v), 1e-4);
    float s = dot(l, v) - muI * muO;
    float sOverT = s > 0.0 ? s / max(muI, muO) : s;
    float a = 1.0 / (1.0 + kFonConstant1 * r);
    float3 single = rho * a * (1.0 + r * sOverT);
    float averageFon = a * (1.0 + kFonConstant2 * r);
    float lostO = max(1e-7, 1.0 - fonAlbedo(muO, r));
    float lostI = max(1e-7, 1.0 - fonAlbedo(muI, r));
    float3 multiple = eonMultipleAlbedo(rho, averageFon) * lostO * lostI / max(1e-7, 1.0 - averageFon);
    return single + multiple;
}

// EON's directional albedo: the share of uniform light it reflects towards v (for sky light).
float3 eonAlbedo(float3 rho, float r, float nv)
{
    float a = 1.0 / (1.0 + kFonConstant1 * r);
    float fon = fonAlbedo(nv, r);
    return rho * fon + eonMultipleAlbedo(rho, a * (1.0 + kFonConstant2 * r)) * (1.0 - fon);
}

// GGX normal distribution (Trowbridge-Reitz); alpha = perceptual roughness squared.
public float ggxDistribution(float alpha, float nh)
{
    float alpha2 = alpha * alpha;
    float lobe = nh * nh * (alpha2 - 1.0) + 1.0;
    return alpha2 / (kPi * lobe * lobe);
}

// Height-correlated Smith visibility V = G / (4 n.l n.v) for GGX (Heitz 2014).
public float smithVisibility(float alpha, float nv, float nl)
{
    float alpha2 = alpha * alpha;
    return 0.5 / (nl * sqrt(nv * nv * (1.0 - alpha2) + alpha2) + nv * sqrt(nl * nl * (1.0 - alpha2) + alpha2));
}

// --- Layers on top of the base: sheen (fibres, velvet) and clearcoat (varnish, glaze) ---

float maxComponent(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

// "Charlie" sheen distribution (Estevez and Kulla 2017): fibres standing up from the surface
// reflect most at grazing angles. alpha = sheen roughness squared.
public float sheenDistribution(float alpha, float nh)
{
    float inverse = 1.0 / max(alpha, 1e-3);
    float sin2 = max(1.0 - nh * nh, 0.0078125);
    return (2.0 + inverse) * pow(sin2, inverse * 0.5) / (2.0 * kPi);
}

// Neubelt and Pettineo's visibility term for sheen: cheap and smooth.
public float sheenVisibility(float nv, float nl)
{
    return saturate(1.0 / (4.0 * (nl + nv - nl * nv)));
}

// Light the top layers take, which the base layer below never receives: the clearcoat reflects
// part of it, and the sheen scatters part (energy conservation between layers, as in Filament).
float3 baseLayerShare(ShadingInput s)
{
    return (1.0 - s.clearcoatAlbedo) * (1.0 - maxComponent(s.sheenColor) * s.sheenAlbedo);
}

// Physically based: a base of EON (or Lambert) diffuse plus a Cook-Torrance specular lobe
//   f = (1 - F)(1 - metallic) f_diffuse + D F V
// with GGX distribution D, Schlick Fresnel F and the height-correlated Smith visibility
// V = G / (4 (n.l)(n.v)) (Heitz 2014), scaled up for multiple scattering; then optional sheen and
// clearcoat layers on top. Every specular term is times pi: the diffuse term's 1/pi lives in the
// light's irradiance, so the others must be scaled by the same factor to stay in proportion.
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
        float fresnelWeight = pow(1.0 - vh, 5.0);

        float alpha = max(s.roughness * s.roughness, 2e-3); // perceptual roughness squared
        float3 f0 = baseReflectance(s);
        float3 f = f0 + (1.0 - f0) * fresnelWeight;
        float3 specular = kPi * ggxDistribution(alpha, nh) * smithVisibility(alpha, nv, nl) * f
            * s.energyCompensation;
        float3 diffuseBrdf = s.eonDiffuse ? eonBrdf(s.albedo, s.roughness, s.n, s.l, s.v) : s.albedo;
        float3 color = (1.0 - f) * (1.0 - s.metallic) * diffuseBrdf + specular;

        float sheenAlpha = s.sheenRoughness * s.sheenRoughness;
        color = color * (1.0 - maxComponent(s.sheenColor) * s.sheenAlbedo)
            + kPi * s.sheenColor * sheenDistribution(sheenAlpha, nh) * sheenVisibility(nv, nl);

        // Clearcoat: a smooth dielectric film (F0 = 0.04) over everything; Kelemen's visibility.
        float coatFresnel = (0.04 + 0.96 * fresnelWeight) * s.clearcoat;
        float coatAlpha = max(s.clearcoatRoughness * s.clearcoatRoughness, 2e-3);
        float coat = kPi * ggxDistribution(coatAlpha, nh) * 0.25 / max(vh * vh, 1e-4) * coatFresnel;
        color = color * (1.0 - coatFresnel) + coat;
        return color * nl;
    }

    // Diffuse sky light: what the specular lobe doesn't reflect enters the surface, so the two add
    // up to exactly 1 for a white surface (Fdez-Aguera), under whatever the top layers let through.
    public float3 ambient(ShadingInput s)
    {
        float nv = saturate(dot(s.n, s.v));
        float3 albedo = s.eonDiffuse ? eonAlbedo(s.albedo, s.roughness, max(nv, 1e-4)) : s.albedo;
        return (1.0 - s.specularAlbedo) * (1.0 - s.metallic) * albedo * baseLayerShare(s);
    }
}

// The sky light reflected specularly, given the prefiltered sky in the reflection direction at
// each layer's roughness: base lobe, sheen and clearcoat (split-sum approximation).
public float3 skySpecular(ShadingInput s, float3 base, float3 sheen, float3 coat)
{
    float3 color = base * s.specularAlbedo * baseLayerShare(s)
        + sheen * s.sheenColor * s.sheenAlbedo * (1.0 - s.clearcoatAlbedo);
    return color + coat * s.clearcoatAlbedo;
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

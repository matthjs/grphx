// Monte Carlo sampling helpers: low-discrepancy points and GGX importance sampling.
module sampling;

static const float kPi = 3.14159265;

// Low-discrepancy point set (Hammersley).
public float2 hammersley(uint index, uint count)
{
    return float2((float(index) + 0.5) / float(count), float(reversebits(index)) * 2.3283064e-10);
}

// A tangent frame around unit vector n: (tangent, bitangent, n).
public float3x3 tangentFrame(float3 n)
{
    float3 up = abs(n.y) < 0.999 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, n));
    return float3x3(tangent, cross(n, tangent), n);
}

// Local direction (z along n) to world space.
public float3 toWorld(float3x3 frame, float3 local)
{
    return frame[0] * local.x + frame[1] * local.y + frame[2] * local.z;
}

// A GGX half vector drawn from the distribution of normals visible from v (Heitz 2018), in a
// frame where the normal is +z; isotropic roughness alpha.
public float3 sampleGgxVndf(float2 u, float3 v, float alpha)
{
    float3 vh = normalize(float3(alpha * v.xy, v.z));
    float lengthSquared = dot(vh.xy, vh.xy);
    float3 t1 = lengthSquared > 0.0 ? float3(-vh.y, vh.x, 0.0) / sqrt(lengthSquared) : float3(1.0, 0.0, 0.0);
    float3 t2 = cross(vh, t1);
    float r = sqrt(u.x);
    float phi = 2.0 * kPi * u.y;
    float p1 = r * cos(phi);
    float p2 = r * sin(phi);
    float s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(1.0 - p1 * p1) + s * p2;
    float3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(float3(alpha * nh.xy, max(0.0, nh.z)));
}

// Density of the reflected direction l when h comes from sampleGgxVndf: G1(v) D(h) / (4 n.v).
public float ggxVndfPdf(float alpha, float nh, float nv)
{
    float alpha2 = alpha * alpha;
    float lobe = nh * nh * (alpha2 - 1.0) + 1.0;
    float d = alpha2 / (kPi * lobe * lobe);
    float g1 = 2.0 * nv / (nv + sqrt(alpha2 + (1.0 - alpha2) * nv * nv));
    return g1 * d / (4.0 * max(nv, 1e-4));
}

// Bounded VNDF sampling (Eto and Tokuyoshi 2023) for isotropic GGX, normal +z: like
// sampleGgxVndf, but only from the spherical cap whose reflections of v stay above the surface,
// so no sample is wasted below the horizon.
public float3 sampleBoundedVndf(float2 u, float3 v, float alpha)
{
    float3 vStd = normalize(float3(v.xy * alpha, v.z));
    float phi = 2.0 * kPi * u.x;
    float s = 1.0 + length(v.xy);
    float alpha2 = alpha * alpha;
    float s2 = s * s;
    float k = (1.0 - alpha2) * s2 / (s2 + alpha2 * v.z * v.z);
    float b = v.z > 0.0 ? k * vStd.z : vStd.z;
    float z = (1.0 - u.y) * (1.0 + b) - b;
    float sinTheta = sqrt(saturate(1.0 - z * z));
    float3 mStd = vStd + float3(sinTheta * cos(phi), sinTheta * sin(phi), z);
    return normalize(float3(mStd.xy * alpha, mStd.z));
}

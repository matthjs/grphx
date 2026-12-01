// Mappings for the sky's environment lighting (see environment.slang).
// Octahedral mapping: every direction on the sphere to a point in one square texture. The upper
// hemisphere fills the inner diamond, the lower one the four corners.
module environment_map;

float2 signNotZero(float2 v)
{
    return float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

public float2 octahedralEncode(float3 direction)
{
    float3 d = direction / (abs(direction.x) + abs(direction.y) + abs(direction.z));
    float2 p = d.xz;
    if (d.y < 0.0)
        p = (1.0 - abs(p.yx)) * signNotZero(p);
    return p * 0.5 + 0.5;
}

public float3 octahedralDecode(float2 uv)
{
    float2 p = uv * 2.0 - 1.0;
    float3 d = float3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y);
    if (d.y < 0.0)
        d.xz = (1.0 - abs(d.zx)) * signNotZero(d.xz);
    return normalize(d);
}

// Real spherical harmonics up to band 2 (y is up, but any axis convention works as long as
// projection and evaluation agree).
public void shBasis(float3 d, out float basis[9])
{
    basis[0] = 0.282095;
    basis[1] = 0.488603 * d.y;
    basis[2] = 0.488603 * d.z;
    basis[3] = 0.488603 * d.x;
    basis[4] = 1.092548 * d.x * d.y;
    basis[5] = 1.092548 * d.y * d.z;
    basis[6] = 0.315392 * (3.0 * d.z * d.z - 1.0);
    basis[7] = 1.092548 * d.x * d.z;
    basis[8] = 0.546274 * (d.x * d.x - d.y * d.y);
}

// The lake's surface: a grid displaced by the waves of waves.slang, shaded as water. What reaches
// the camera from it:
//   reflection: the planar reflection of the scene (or the sky's environment map), by Fresnel
//   sunlight:   a GGX highlight, widened by wave slopes too fine to see (LEAN mapping)
//   refraction: the scene below, bent by the waves and dimmed by absorption (Beer-Lambert), plus
//               the light the water itself scatters towards the camera
//   foam:       where crests fold over, and along the shore
// Drawn after the opaque scene, from a copy of its colour and its depth; the depth test happens
// here, against that depth. With the camera under water, underwaterFragment first dims and fogs
// everything by the water in front of it, and the surface seen from below shows Snell's window.
// Retro shading replaces all of this with a flat, alpha-blended sheet (see retroWater).
import common;
import atmosphere;
import lighting;
import shading;
import shadows;
import meadow;
import retro;

struct WaterPush
{
    SceneData *scene;
    float *heights;   // terrain heightmap, samples x samples
    float4 terrain;   // origin x, origin z, sample spacing, samples per side
    float4 grid;      // origin x, origin z, cell size, cells per side
    float4 screen;    // xy: size in pixels, zw: 1 / size
    uint sceneColor;  // bindless textures: the lit scene without the water, and its depth
    uint sceneDepth;
};
[[vk::push_constant]] ConstantBuffer<WaterPush> push;

static const float kPi = 3.14159265;
static const float kWaterReflectance = 0.02; // F0 of water (index of refraction 1.33)
// Perceptual roughness of the capillary ripples, millimetres to centimetres long, that the FFT
// doesn't resolve: without it the sun's glints are thin rings around each wave.
static const float kSmoothRoughness = 0.2;
static const float kSunRadius = 0.012;       // radians, as drawn by sunDisk (atmosphere.slang)
static const float kGlintAlpha = 0.06;       // GGX alpha of the sun's glints (see below)
static const float kSkyDistance = 1000.0; // what the reflection shows where it has no depth
static const float kWaterIndex = 1.33;      // index of refraction
static const uint kNoReflection = 0xffffffffu;
// Retro shading (gamma space): the water's colour, its opacity, and how far one sees under water.
static const float3 kRetroWater = float3(0.12, 0.32, 0.45);
static const float3 kRetroUnderwaterTint = float3(0.45, 0.75, 0.9);
static const float kRetroWaterAlpha = 0.65;
static const float kRetroUnderwaterView = 24.0; // metres
static const float kRetroWaterShininess = 64.0;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0; // displaced
    float4 currentClip : POSITION1;  // without jitter, for the motion vector
    float4 previousClip : POSITION2; // the same point through last frame's camera
    float2 gridPos : TEXCOORD0;  // still-water position (x, z): where the waves are looked up
    float depth : TEXCOORD1;     // still-water depth above the lake bed (m)
    float3 retroDiffuse : COLOR0;  // Retro shading: Gouraud lighting (retro.slang)
    float4 retroSpecular : COLOR1; // rgb: specular, a: fog
};

float terrainHeight(float2 xz)
{
    int samples = int(push.terrain.w);
    float2 grid = (xz - push.terrain.xy) / push.terrain.z;
    int2 cell = clamp(int2(floor(grid)), 0, samples - 2);
    float2 f = saturate(grid - float2(cell));
    int row = cell.y * samples + cell.x;
    float h00 = push.heights[row];
    float h10 = push.heights[row + 1];
    float h01 = push.heights[row + samples];
    float h11 = push.heights[row + samples + 1];
    return lerp(lerp(h00, h10, f.x), lerp(h01, h11, f.x), f.y);
}

// Waves need water under them: they calm down in the shallows.
float waveAmount(float depth)
{
    return lerp(0.2, 1.0, smoothstep(0.0, 1.5, depth));
}

// The ripple field's height (m) at a still-water position; 0 outside its area.
float rippleHeight(SceneData scene, float2 xz)
{
    float2 uv = (xz - scene.ripples.xy) / scene.ripples.z;
    if (any(uv < 0.0) || any(uv > 1.0))
        return 0.0;
    return gTextureArrays[scene.rippleTexture]
        .SampleLevel(gSamplers[scene.linearSampler], float3(uv, scene.ripples.w), 0.0)
        .r;
}

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID)
{
    SceneData scene = push.scene[0];
    uint cells = uint(push.grid.w);
    float2 xz = push.grid.xy + float2(vertexId % (cells + 1), vertexId / (cells + 1)) * push.grid.z;
    float level = scene.water.x;
    float depth = level - terrainHeight(xz);

    // Mip level per cascade from how much water one pixel covers, so far waves don't alias.
    float distance = length(float3(xz.x, level, xz.y) - scene.cameraPos.xyz);
    float pixel = distance * 1.5e-3;
    float3 displacement = float3(0.0);
    Texture2DArray waves = gTextureArrays[scene.waveDisplacement];
    SamplerState sampler = gSamplers[scene.waveSampler];
    bool retro = retroFrame(scene); // flat water
    for (uint cascade = 0; cascade < 3 && !retro; ++cascade)
    {
        float scale = scene.waveScales[cascade];
        float lod = max(log2(pixel * 256.0 * scale), 0.0);
        displacement += waves.SampleLevel(sampler, float3(xz * scale, cascade), lod).xyz;
    }
    displacement *= waveAmount(depth);
    if (!retro)
        displacement.y += rippleHeight(scene, xz);

    VSOut output;
    output.worldPos = float3(xz.x, level, xz.y) + displacement;
    output.position = mul(scene.viewProj, float4(output.worldPos, 1.0));
    // Only the camera's motion: last frame's waves are gone (the wave textures hold this
    // frame's). TAA's neighbourhood clipping takes care of the waves' own movement.
    output.currentClip = mul(scene.viewProjNoJitter, float4(output.worldPos, 1.0));
    output.previousClip = mul(scene.previousViewProj, float4(output.worldPos, 1.0));
    output.gridPos = xz;
    output.depth = depth;
    output.retroDiffuse = float3(0.0);
    output.retroSpecular = float4(0.0);
    if (retro)
    {
        RetroLight light = retroLight(
            scene, output.worldPos, float3(0.0, 1.0, 0.0), float3(0.8), kRetroWaterShininess);
        output.retroDiffuse = light.diffuse;
        output.retroSpecular = float4(light.specular, light.fog);
    }
    return output;
}

// The surface's shape at one point, from all cascades and the ripples.
struct WaveSurface
{
    float3 normal;
    float slopeVariance; // of the slopes finer than this pixel, per axis (LEAN mapping)
    float foam;
};

WaveSurface waveSurface(SceneData scene, float2 xz, float depth)
{
    float2 slope = float2(0.0);
    float2 variance = float2(0.0);
    float foam = 0.0;
    Texture2DArray derivatives = gTextureArrays[scene.waveDerivatives];
    Texture2DArray moments = gTextureArrays[scene.waveMoments];
    SamplerState sampler = gSamplers[scene.waveSampler];
    for (uint cascade = 0; cascade < 3; ++cascade)
    {
        float3 uvw = float3(xz * scene.waveScales[cascade], cascade);
        float4 d = derivatives.Sample(sampler, uvw);
        float4 m = moments.Sample(sampler, uvw);
        // The sideways motion stretches the surface: slopes along the stretch get flatter.
        slope += d.xy / max(1.0 + d.zw, 0.25);
        // Mipmaps average both the slopes and their squares: what's left is the variance of the
        // slopes within this pixel, which the highlight must spread over.
        variance += max(m.xy - d.xy * d.xy, 0.0);
        foam += m.w;
    }
    float amount = waveAmount(depth);
    slope *= amount;

    // The ripples' slopes, by central differences.
    float texel = scene.ripples.z / 256.0;
    float2 dx = float2(texel, 0.0);
    float2 dz = float2(0.0, texel);
    float2 ripple = float2(
        rippleHeight(scene, xz + dx) - rippleHeight(scene, xz - dx),
        rippleHeight(scene, xz + dz) - rippleHeight(scene, xz - dz));
    slope += ripple / (2.0 * texel);

    WaveSurface surface;
    surface.normal = normalize(float3(-slope.x, 1.0, -slope.y));
    surface.slopeVariance = 0.5 * (variance.x + variance.y) * amount * amount;
    surface.foam = foam * amount;
    return surface;
}

// The world position of a pixel at a depth-buffer value.
float3 worldPosition(SceneData scene, float2 uv, float depth)
{
    float4 world = mul(scene.invViewProj, float4(uv * 2.0 - 1.0, depth, 1.0));
    return world.xyz / world.w;
}

// What the water mirrors in direction r from point p on the still surface.
float3 reflectedLight(SceneData scene, float3 p, float3 r, float roughness)
{
    r.y = max(r.y, 0.01); // nothing is mirrored from below the surface
    float3 sky = prefilteredSky(scene, r, roughness) * scene.lighting.x;
    if (scene.waterReflection == kNoReflection)
        return sky;
    // The reflection camera sits mirrored below the surface: from there it sees whatever a ray
    // reflected by still water hits, directly through p. Waves tilt the ray; how far that moves
    // the image depends on how far away the reflected surface is, which the reflection's depth
    // tells (approximately: the distance along the untilted ray).
    float4 still = mul(scene.reflectionViewProj, float4(p, 1.0));
    float2 stillUv = still.xy / still.w * 0.5 + 0.5;
    Texture2D depthImage = gTextures[scene.waterReflectionDepth];
    float width;
    float height;
    depthImage.GetDimensions(width, height);
    int2 texel = clamp(int2(stillUv * float2(width, height)), 0, int2(width, height) - 1);
    float depth = depthImage.Load(int3(texel, 0)).r;
    float hit = kSkyDistance;
    if (depth > 0.0)
    {
        float4 world = mul(scene.reflectionInvViewProj, float4(stillUv * 2.0 - 1.0, depth, 1.0));
        hit = min(distance(world.xyz / world.w, p), kSkyDistance);
    }
    float4 clip = mul(scene.reflectionViewProj, float4(p + r * hit, 1.0));
    if (clip.w <= 1e-3)
        return sky;
    float2 uv = clip.xy / clip.w * 0.5 + 0.5;
    // Rough water blurs the reflection: a GGX lobe of width alpha spreads it over roughly
    // alpha x 280 texels of the half-resolution reflection (for objects about as far behind the
    // water as the camera is in front), so read the mip that size.
    float lod = log2(1.0 + roughness * roughness * 280.0);
    return gTextures[scene.waterReflection]
        .SampleLevel(gSamplers[scene.linearSampler], saturate(uv), lod)
        .rgb;
}

// Foam along the shore: a band that ebbs and flows, broken up by drifting noise.
float shoreFoam(SceneData scene, float2 xz, float depth)
{
    float band = 1.0 - smoothstep(0.0, 0.12 + 0.06 * sin(scene.time * 0.9 + xz.x * 0.3), depth);
    float pattern = valueNoise(xz * 2.3 + scene.time * 0.15) * 0.6
        + valueNoise(xz * 6.1 - scene.time * 0.25) * 0.4;
    return band * smoothstep(0.5, 0.8, pattern + band * 0.25) * 0.8;
}

// The water's own glow at a depth below the surface: sunlight and sky light, dimmed on their way
// down, scattered towards the eye (isotropic, so 1/4 of it in our units with Lambert's 1/pi in the
// light). Deep, open water looks exactly this colour.
float3 waterGlow(SceneData scene, float depth)
{
    float3 extinction = scene.waterAbsorption.rgb + scene.waterScattering.rgb;
    float3 albedo = scene.waterScattering.rgb / max(extinction, 1e-4);
    float3 l = normalize(scene.sunDir.xyz);
    float3 incoming = sunLight(scene) * saturate(l.y) + ambientLight(scene, float3(0.0, 1.0, 0.0));
    return albedo * incoming * 0.25 * exp(-extinction * max(depth, 0.0));
}

// Light from something under water reaching the camera, also under water, over `path` metres:
// absorbed along the way, with the water's glow scattered in (Beer-Lambert both ways).
float3 throughWater(SceneData scene, float3 light, float path)
{
    float3 extinction = scene.waterAbsorption.rgb + scene.waterScattering.rgb;
    float3 transmittance = exp(-extinction * path);
    float3 glow = waterGlow(scene, scene.water.x - scene.cameraPos.y);
    return light * transmittance + glow * (1.0 - transmittance);
}

// Retro shading: a flat sheet of water, lit per vertex and fogged, blended over what lies below
// with a fixed opacity (glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA), in gamma space).
float3 retroWater(SceneData scene, VSOut input, int2 pixel)
{
    float3 below = toGamma(gTextures[push.sceneColor].Load(int3(pixel, 0)).rgb);
    float3 water = saturate(kRetroWater * input.retroDiffuse + input.retroSpecular.rgb);
    water = lerp(retroFogColor(scene), water, input.retroSpecular.a);
    return fromGamma(lerp(below, water, kRetroWaterAlpha));
}

[shader("vertex")]
float4 underwaterVertex(uint vertexId : SV_VertexID) : SV_Position
{
    float2 uv;
    return fullscreenTriangle(vertexId, uv);
}

// The camera is under water: everything it sees lies behind water. Points above the surface are
// covered by the surface itself (fragmentMain), so only the part of each view ray below the
// surface counts. What lies under water was lit through the water too: dimmed by its depth.
[shader("fragment")]
float4 underwaterFragment(float4 position : SV_Position) : SV_Target0
{
    SceneData scene = push.scene[0];
    int2 pixel = int2(position.xy);
    float depth = gTextures[push.sceneDepth].Load(int3(pixel, 0)).r;
    float3 light = gTextures[push.sceneColor].Load(int3(pixel, 0)).rgb;
    float2 uv = position.xy * push.screen.zw;
    float3 camera = scene.cameraPos.xyz;
    float3 target = depth > 0.0 ? worldPosition(scene, uv, depth)
                                : camera + normalize(worldPosition(scene, uv, 1e-6) - camera) * 1e3;
    float3 ray = target - camera;
    float path = length(ray);
    float level = scene.water.x;
    if (target.y > level && ray.y > 0.0) // leaves the water on the way
        path *= (level - camera.y) / ray.y;
    if (retroFrame(scene)) // tinted, with a short linear fog: the classic underwater look
    {
        float clear = saturate(1.0 - path / kRetroUnderwaterView);
        float3 tinted = toGamma(light) * kRetroUnderwaterTint;
        return float4(fromGamma(lerp(kRetroWater * 0.7, tinted, clear)), 1.0);
    }
    float3 extinction = scene.waterAbsorption.rgb + scene.waterScattering.rgb;
    light *= exp(-extinction * max(level - target.y, 0.0));
    return float4(throughWater(scene, light, path), 1.0);
}

// The surface seen from below. Light from above bends into a cone of 2 x 48.6 degrees, Snell's
// window: inside it the world above shows, squeezed and fading towards the rim (Fresnel); outside
// it the surface reflects everything (total internal reflection), which here is the water itself.
float3 surfaceFromBelow(SceneData scene, VSOut input, float3 n, float3 v)
{
    // Total internal reflection mirrors the lake bed below: its wet sand (as mesh.slang shades
    // it), lit through the water above it and seen through the water in between.
    float3 mirrored = reflect(-v, n);
    float bedDepth = max(input.depth, 0.1);
    float3 extinction = scene.waterAbsorption.rgb + scene.waterScattering.rgb;
    float3 l = normalize(scene.sunDir.xyz);
    float3 bedLight = float3(0.34, 0.30, 0.21) * 0.6
        * (sunLight(scene) * saturate(l.y) + ambientLight(scene, float3(0.0, 1.0, 0.0)))
        * exp(-extinction * bedDepth);
    float3 transmittance = exp(-extinction * bedDepth / max(-mirrored.y, 0.05));
    float3 glow = waterGlow(scene, 0.5 * bedDepth);
    float3 deep = bedLight * transmittance + glow * (1.0 - transmittance);
    float3 light = deep;
    float3 refracted = refract(-v, n, kWaterIndex);
    if (dot(refracted, refracted) > 0.0)
    {
        float cosine = saturate(dot(refracted, -n)); // on the air side
        float fresnel = kWaterReflectance + (1.0 - kWaterReflectance) * pow(1.0 - cosine, 5.0);
        float2 uv = input.position.xy * push.screen.zw + (refracted.xz - (-v).xz) * 0.1;
        float3 above = gTextures[push.sceneColor]
                           .SampleLevel(gSamplers[scene.linearSampler], saturate(uv), 0.0)
                           .rgb;
        light = above * (1.0 - fresnel) + deep * fresnel;
    }
    return throughWater(scene, light, distance(scene.cameraPos.xyz, input.worldPos));
}

// The surface's light, and its motion for TAA. (Under water, underwaterFragment writes only the
// light: the motion of what lies behind stays.)
struct SurfaceOutput
{
    float4 color : SV_Target0;
    float4 motion : SV_Target1; // as SceneOutput.motion; drawn after ambient occlusion
};

[shader("fragment")]
SurfaceOutput fragmentMain(VSOut input)
{
    SurfaceOutput output;
    output.color = shade(input);
    output.motion = float4(motionVector(input.currentClip, input.previousClip), -1.0, -1.0);
    return output;
}

float4 shade(VSOut input)
{
    SceneData scene = push.scene[0];
    int2 pixel = int2(input.position.xy);
    float sceneDepth = gTextures[push.sceneDepth].Load(int3(pixel, 0)).r;
    if (sceneDepth > input.position.z) // reverse-Z: something stands in front of the water
        discard;
    if (retroFrame(scene))
        return float4(retroWater(scene, input, pixel), 1.0);

    float3 worldPos = input.worldPos;
    float level = scene.water.x;
    WaveSurface surface = waveSurface(scene, input.gridPos, input.depth);
    float3 n = surface.normal;
    if (scene.debugView == 1)
        return float4(n * 0.5 + 0.5, 1.0);

    float3 v = normalize(scene.cameraPos.xyz - worldPos);
    bool below = scene.cameraPos.y < level;
    if (below)
        n = -n;
    // Normals facing away from the camera can't be seen; tilt them back just enough.
    float nv = dot(n, v);
    if (nv < 0.02)
        n = normalize(n + v * (0.02 - nv));
    nv = max(dot(n, v), 1e-4);
    if (below)
        return float4(surfaceFromBelow(scene, input, n, v), 1.0);

    // Roughness: calm water's own, plus the wave slopes too fine for this pixel (GGX alpha^2 =
    // 2 x slope variance). This is the specular anti-aliasing too: the wave textures' mips measure
    // exactly what a pixel averages over, so the screen-space estimate the other surfaces use
    // (antiAliasedRoughness) would count it twice.
    float alpha0 = kSmoothRoughness * kSmoothRoughness;
    float alpha = sqrt(alpha0 * alpha0 + 2.0 * surface.slopeVariance);
    float roughness = sqrt(alpha);

    // --- Light from below: the scene through the water ---
    float2 screenUv = input.position.xy * push.screen.zw;
    float2 refractedUv = screenUv + n.xz * scene.waveScales.w * saturate(input.depth);
    SamplerState linear = gSamplers[scene.linearSampler];
    float refractedDepth = gTextures[push.sceneDepth].SampleLevel(linear, refractedUv, 0.0).r;
    if (refractedDepth > input.position.z) // bent onto something above the water: don't
    {
        refractedUv = screenUv;
        refractedDepth = sceneDepth;
    }
    float3 behind = gTextures[push.sceneColor].SampleLevel(linear, refractedUv, 0.0).rgb;
    float3 floorPos = worldPosition(scene, refractedUv, max(refractedDepth, 1e-7));
    float path = refractedDepth > 0.0 ? distance(floorPos, worldPos) : 1e3; // through the water
    float floorDepth = max(level - floorPos.y, 0.0);
    float3 extinction = scene.waterAbsorption.rgb + scene.waterScattering.rgb;
    float3 viewTransmittance = exp(-extinction * path);
    // The floor's light came down through the water as well.
    float3 transmitted = behind * viewTransmittance * exp(-extinction * floorDepth * 1.5);

    // The water's own glow: sunlight and sky light scattered once towards the camera (isotropic,
    // so 1/4 of it in our units with Lambert's 1/pi folded into the light).
    float3 l = normalize(scene.sunDir.xyz);
    float shadow = sunShadow(scene, worldPos, float3(0.0, 1.0, 0.0));
    float3 sun = sunLight(scene) * shadow;
    float3 albedo = scene.waterScattering.rgb / max(extinction, 1e-4);
    float3 skyLight = ambientLight(scene, float3(0.0, 1.0, 0.0));
    float3 incoming = sun * saturate(l.y) + skyLight;
    float3 glow = albedo * incoming * 0.25 * (1.0 - viewTransmittance);
    // Sun shining through the crests towards the camera (Atlas, GDC 2019): forward scattering.
    float crest = saturate((worldPos.y - level) * 6.0);
    glow += albedo * sun * pow(saturate(dot(v, -l)), 4.0) * crest * 2.0;

    // --- Light from above: reflection and the sun's highlight ---
    float specularAlbedo = 0.0;
    float3 reflected = float3(0.0);
    float3 highlight = float3(0.0);
    if (!below)
    {
        float3 table = brdfTable(scene, nv, roughness);
        specularAlbedo = kWaterReflectance * table.x + table.y;
        float3 still = float3(worldPos.x, level, worldPos.z);
        reflected = reflectedLight(scene, still, reflect(-v, n), roughness);

        // The sun is a disk, not a point: widen the lobe by its radius (Karis 2013). Its glints
        // also scatter over the capillary ripples below the smallest cascade's texels, which only
        // a light this bright reveals.
        float glintAlpha = sqrt(alpha * alpha + kGlintAlpha * kGlintAlpha);
        float sunAlpha = saturate(glintAlpha + 0.5 * kSunRadius);
        float3 h = normalize(l + v);
        float nl = saturate(dot(n, l));
        float fresnel =
            kWaterReflectance + (1.0 - kWaterReflectance) * pow(1.0 - saturate(dot(v, h)), 5.0);
        highlight = sun * kPi * ggxDistribution(sunAlpha, saturate(dot(n, h)))
            * smithVisibility(sunAlpha, nv, nl) * fresnel * nl;
    }

    // --- Foam on top: a rough white layer ---
    float foam =
        saturate((surface.foam + shoreFoam(scene, input.gridPos, input.depth)) * scene.water.z);
    float3 foamLight = 0.85 * (sun * saturate(dot(n, l)) + skyLight);

    float3 surfaceLight = glow * (1.0 - specularAlbedo) + reflected * specularAlbedo + highlight;
    surfaceLight = lerp(surfaceLight, foamLight, foam);
    float fog = fogAmount(scene, worldPos);
    surfaceLight = lerp(surfaceLight, fogColor(scene, worldPos), fog);
    // The scene behind already carries its own fog.
    float3 color = surfaceLight + transmitted * (1.0 - specularAlbedo) * (1.0 - foam);

    // Fade in over the first few centimetres of water, so the shoreline has no hard edge.
    float3 dry = gTextures[push.sceneColor].Load(int3(pixel, 0)).rgb;
    float thickness = sceneDepth > 0.0
        ? distance(worldPosition(scene, screenUv, sceneDepth), worldPos)
        : 1e3;
    return float4(lerp(dry, color, saturate(thickness / 0.06)), 1.0);
}

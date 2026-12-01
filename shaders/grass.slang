// Grass, GPU-driven. Blades live on a grid of cells around the camera, one ring of cells per
// draw. Each frame `cullMain` (compute) tests every cell and appends the visible blades to a list,
// counting them in an indirect draw command; `vertexMain` then builds only those blades. A cell's
// world coordinates seed a hash for position, rotation, height and color, so blades stay put as
// the camera moves.
import common;
import atmosphere;
import lighting;
import shadows;

// One visible blade, written by cullMain.
struct Blade
{
    float3 root;
    uint packed; // bits 0-23: random seed, bits 24-31: ring fade (0..255)
};

struct DrawCommand // VkDrawIndirectCommand
{
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
};

struct GrassPush
{
    SceneData *scene;
    float *heights;        // terrain heightmap, samples x samples
    Blade *blades;         // this ring's visible blades
    DrawCommand *command;  // this ring's draw; instanceCount counts the blades
    float4 terrain;   // origin x, origin z, sample spacing, samples per side
    float4 ring;      // inner radius, outer radius, cell size, cells per side
    float4 blade;     // width, height, segments, wind strength
    float4 bareArea;  // center x, center z, half size x, half size z
    float4 flowers;   // x: share of blades that flower
};
[[vk::push_constant]] ConstantBuffer<GrassPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 normal : NORMAL0;
    float3 color : COLOR0;
    float height : TEXCOORD0; // 0 at the root, 1 at the tip
};

uint hash(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint cellSeed(int2 cell)
{
    return hash(uint(cell.x) * 73856093u ^ uint(cell.y) * 19349663u) & 0xFFFFFFu;
}

float random(uint seed, uint salt)
{
    return float(hash(seed ^ salt * 83492791u)) / 4294967295.0;
}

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

// Large, slow patches: lusher and drier areas across the meadow.
float meadowPatch(float2 xz)
{
    return sin(xz.x * 0.045 + sin(xz.y * 0.06) * 2.0) * sin(xz.y * 0.038 + 1.7) * 0.5 + 0.5;
}

// Which blade corner this vertex is: level 0..segments (segments = tip), side -1 / +1 (0 at tip).
void bladeCorner(uint vertexId, uint segments, out uint level, out float side)
{
    uint triangle = vertexId / 3;
    uint corner = vertexId % 3;
    if (triangle >= 2 * (segments - 1))
    {
        level = corner == 2 ? segments : segments - 1;
        side = corner == 0 ? -1.0 : (corner == 1 ? 1.0 : 0.0);
        return;
    }
    uint segment = triangle / 2;
    bool second = (triangle & 1) != 0;
    // First triangle: (s, L) (s, R) (s+1, L). Second: (s+1, L) (s, R) (s+1, R).
    if (second)
    {
        level = corner == 1 ? segment : segment + 1;
        side = corner == 0 ? -1.0 : 1.0;
        return;
    }
    level = corner == 2 ? segment + 1 : segment;
    side = corner == 1 ? 1.0 : -1.0;
}

// Tests one grid cell: is there a blade, is it inside this ring and inside the camera's view?
[shader("compute")]
[numthreads(64, 1, 1)]
void cullMain(uint3 id : SV_DispatchThreadID)
{
    uint cells = uint(push.ring.w);
    if (id.x >= cells * cells)
        return;
    SceneData scene = push.scene[0];

    float cellSize = push.ring.z;
    int2 cameraCell = int2(floor(scene.cameraPos.xz / cellSize));
    int2 cell = cameraCell + int2(id.x % cells, id.x / cells) - int(cells / 2);
    uint seed = cellSeed(cell);
    float2 rootXZ = (float2(cell) + float2(random(seed, 1), random(seed, 2))) * cellSize;

    float distance = length(rootXZ - scene.cameraPos.xz);
    float inner = push.ring.x;
    float outer = push.ring.y;
    float fade = (outer - inner) * 0.22; // neighbouring rings overlap and cross-fade here
    float ringScale = (inner > 0.0 ? smoothstep(inner, inner + fade, distance) : 1.0)
        * (1.0 - smoothstep(outer - fade, outer, distance));
    if (ringScale < 0.02)
        return;
    if (all(abs(rootXZ - push.bareArea.xy) < push.bareArea.zw))
        return;

    float3 root = float3(rootXZ.x, terrainHeight(rootXZ), rootXZ.y);
    float4 rootClip = mul(scene.viewProj, float4(root + float3(0.0, 0.3, 0.0), 1.0));
    float margin = rootClip.w * 1.1 + 0.8;
    if (rootClip.w < -1.0 || abs(rootClip.x) > margin || abs(rootClip.y) > margin)
        return; // outside the camera's view

    uint slot;
    InterlockedAdd(push.command[0].instanceCount, 1u, slot);
    push.blades[slot] = Blade(root, seed | (uint(saturate(ringScale) * 255.0) << 24));
}

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    SceneData scene = push.scene[0];
    VSOut output;

    Blade blade = push.blades[instanceId];
    float3 root = blade.root;
    float2 rootXZ = root.xz;
    uint seed = blade.packed & 0xFFFFFFu;
    float ringScale = float(blade.packed >> 24) / 255.0;

    // --- Blade shape ---
    float patch = meadowPatch(rootXZ);
    // Little per-blade variation: the field should read as one soft surface, not as noise.
    float height = push.blade.y * lerp(0.8, 1.2, random(seed, 3)) * lerp(0.9, 1.1, patch)
        * ringScale;
    float yaw = random(seed, 4) * 6.2831853;
    float3 across = float3(cos(yaw), 0.0, sin(yaw));
    float2 lean = float2(-across.z, across.x) * lerp(0.05, 0.25, random(seed, 5));

    // Wind: slow travelling gusts plus a little per-blade flutter.
    float2 windDirection = normalize(float2(1.0, 0.35));
    float gust = sin(dot(rootXZ, windDirection) * 0.12 - scene.time * 1.6) * 0.5 + 0.5;
    float flutter = sin(scene.time * 4.0 + random(seed, 6) * 6.2831853) * 0.12;
    float2 wind = windDirection * push.blade.w * (0.1 + gust * 0.55 + flutter);

    // The player pushes blades aside.
    float2 away = rootXZ - scene.player.xz;
    float playerDistance = length(away);
    float pushed = 0.0;
    if (scene.player.w > 0.0 && abs(scene.player.y - root.y) < 1.5)
        pushed = saturate(1.0 - playerDistance / scene.player.w);
    float2 bend = lean + wind
        + (playerDistance > 1e-3 ? away / playerDistance : 0.0) * pushed * pushed * 1.8;

    // --- This vertex ---
    uint segments = uint(push.blade.z);
    uint level;
    float side;
    bladeCorner(vertexId, segments, level, side);
    float t = float(level) / float(segments);

    // Some blades flower, mostly in patches: a taller stem with a colored head on top.
    float flowerPatch = saturate(meadowPatch(rootXZ * 1.9 + 40.0) * 2.5 - 1.0);
    bool flower = segments >= 4 && random(seed, 8) < push.flowers.x * flowerPatch * 1.5;
    bool head = flower && level >= segments - 1;
    // Curve: the tip moves along `bend` quadratically; bent blades get shorter.
    float bendLength = saturate(length(bend));
    float3 offset = float3(bend.x, 0.0, bend.y) * height * t * t;
    float3 center = root + float3(0.0, height * t * (1.0 - 0.4 * bendLength * t), 0.0) + offset;
    float halfWidth = push.blade.x * 0.5 * (1.0 - t * 0.9);
    if (flower)
    {
        center.y += height * 0.1 * t; // flowers peek just above the grass
        halfWidth = head ? (level == segments ? 0.0 : 0.018) : push.blade.x * 0.25;
    }
    float3 position = center + across * side * halfWidth;

    // Normal: across x along the blade, facing the camera, tilted up for a soft look.
    float3 along = normalize(float3(bend.x * 2.0 * t, 1.0 - 0.8 * bendLength * t, bend.y * 2.0 * t));
    float3 normal = normalize(cross(across, along));
    if (dot(normal, scene.cameraPos.xyz - root) < 0.0)
        normal = -normal;
    // Mostly pointing up: neighbouring blades shade alike, which keeps the field calm.
    normal = normalize(lerp(normal, float3(0.0, 1.0, 0.0), 0.75));

    // Color: a vivid green with gentle patches. Gusts bend the blades and catch the light,
    // sending bright waves across the meadow.
    float3 lush = float3(0.10, 0.34, 0.04);
    float3 fresh = float3(0.20, 0.42, 0.06);
    float3 tip = lerp(lush, fresh, patch) * lerp(0.94, 1.06, random(seed, 7));
    tip *= 1.0 + 0.35 * gust * push.blade.w * t;
    output.color = lerp(tip * 0.55, tip, t);
    if (head)
    {
        float3 colors[4] = {
            float3(0.95, 0.95, 0.90), // white
            float3(0.95, 0.82, 0.35), // buttercup yellow
            float3(0.95, 0.62, 0.72), // soft pink
            float3(0.72, 0.62, 0.95), // lavender
        };
        uint pick = random(seed, 9) < 0.55 ? 0 : 1 + uint(random(seed, 10) * 2.99);
        output.color = colors[pick] * 0.8;
        normal = float3(0.0, 1.0, 0.0);
    }

    output.position = mul(scene.viewProj, float4(position, 1.0));
    output.worldPos = position;
    output.normal = normal;
    output.height = t;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VSOut input) : SV_Target
{
    SceneData scene = push.scene[0];
    float3 n = normalize(input.normal);
    float3 l = normalize(scene.sunDir.xyz);
    float shadow = sunShadow(scene, input.worldPos, float3(0.0, 1.0, 0.0));
    if (scene.debugView == 3)
        return float4((0.2 + 0.8 * shadow).xxx, 1.0);
    if (scene.debugView == 5)
        return float4(cloudShadow(scene, input.worldPos).xxx, 1.0);

    // Grass is thin: light passes through when looking towards the sun.
    float3 toCamera = normalize(scene.cameraPos.xyz - input.worldPos);
    float diffuse = saturate(dot(n, l)) * 0.7 + 0.3 * saturate(l.y);
    float translucency = pow(saturate(dot(-toCamera, l)), 4.0) * input.height * 0.4;
    float occlusion = lerp(0.55, 1.0, input.height); // a bit darker near the ground

    float3 direct = sunLight(scene) * (diffuse + translucency) * shadow * lerp(0.7, 1.0, input.height);
    float3 color = input.color * (direct + ambientLight(scene, n) * occlusion);
    return float4(applyFog(scene, color, input.worldPos), 1.0);
}

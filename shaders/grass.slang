// Grass, GPU-driven. Blades live on a grid of cells around the camera, one ring of cells per
// draw. Each frame `cullMain` (compute) tests every cell and appends the visible blades to a list,
// counting them in an indirect draw command; `vertexMain` then builds only those blades. A cell's
// world coordinates seed a hash for position, rotation, height and color, so blades stay put as
// the camera moves.
import common;
import atmosphere;
import lighting;
import shadows;
import meadow;
import retro;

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
    float4 currentClip : POSITION1;  // without jitter, for the motion vector
    float4 previousClip : POSITION2; // where this point of the blade was last frame
    float3 normal : NORMAL0;
    float3 color : COLOR0;
    float height : TEXCOORD0; // 0 at the root, 1 at the tip
    float flower : TEXCOORD1; // 1 on flower heads
    float4 retro : COLOR1;    // Retro shading: rgb Gouraud lighting, a fog (retro.slang)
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

// Surface normal of the terrain: blades are lit as part of the hill, so the field reads as one
// soft surface instead of thousands of separately shaded blades.
float3 terrainNormal(float2 xz)
{
    float e = 0.75;
    float dx = terrainHeight(xz + float2(e, 0.0)) - terrainHeight(xz - float2(e, 0.0));
    float dz = terrainHeight(xz + float2(0.0, e)) - terrainHeight(xz - float2(0.0, e));
    return normalize(float3(-dx, 2.0 * e, -dz));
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
    float2 grid = (rootXZ - push.terrain.xy) / push.terrain.z;
    if (any(grid < 0.0) || any(grid > push.terrain.w - 1.0))
        return; // past the edge of the terrain: nothing to grow on

    float3 root = float3(rootXZ.x, terrainHeight(rootXZ), rootXZ.y);
    if (inLake(scene, root) && root.y < scene.water.x + 0.15)
        return; // under water, or on the wet shore
    float4 rootClip = mul(scene.viewProj, float4(root + float3(0.0, 0.3, 0.0), 1.0));
    float margin = rootClip.w * 1.1 + 0.8;
    if (rootClip.w < -1.0 || abs(rootClip.x) > margin || abs(rootClip.y) > margin)
        return; // outside the camera's view

    uint slot;
    InterlockedAdd(push.command[0].instanceCount, 1u, slot);
    push.blades[slot] = Blade(root, seed | (uint(saturate(ringScale) * 255.0) << 24));
}

// One corner of a blade at a moment in time: where it is, and what its colour depends on.
struct BladeVertex
{
    float3 position;
    float gust;   // how strongly a gust bends the blade now
    float t;      // 0 at the root, 1 at the tip
    bool flower;  // on a flower head
};

// Builds a blade's corner as the wind, the player and the camera have it at `time`. Called for
// this frame and for the last one: the difference is the blade's motion vector.
BladeVertex bladeVertex(Blade blade, uint vertexId, float time, float4 player, float3 cameraPos)
{
    float3 root = blade.root;
    float2 rootXZ = root.xz;
    uint seed = blade.packed & 0xFFFFFFu;
    float ringScale = float(blade.packed >> 24) / 255.0;

    // --- Blade shape ---
    // Clumps: blades grow in tufts, tallest in the middle and leaning outwards.
    float2 clumpPos = rootXZ / 0.8;
    float clump = valueNoise(clumpPos);
    float2 clumpSlope = float2(valueNoise(clumpPos + float2(0.2, 0.0)), valueNoise(clumpPos + float2(0.0, 0.2))) - clump;
    float height = push.blade.y * lerp(0.55, 1.35, clump) * lerp(0.85, 1.15, random(seed, 3)) * ringScale;
    float yaw = random(seed, 4) * 6.2831853;
    float3 across = float3(cos(yaw), 0.0, sin(yaw));
    float2 lean = float2(-across.z, across.x) * lerp(0.05, 0.2, random(seed, 5)) - clumpSlope * 2.5;

    // Wind: gusts travel across the meadow as waves, plus a little per-blade flutter.
    float gust = windGust(rootXZ, time) * push.blade.w;
    float flutter = sin(time * 4.0 + random(seed, 6) * 6.2831853) * 0.08;
    float2 wind = windDirection() * push.blade.w * (0.12 + flutter) + windDirection() * gust * 0.75;

    // The player pushes blades aside.
    float2 away = rootXZ - player.xz;
    float playerDistance = length(away);
    float pushed = 0.0;
    if (player.w > 0.0 && abs(player.y - root.y) < 1.5)
        pushed = saturate(1.0 - playerDistance / player.w);
    float2 bend = lean + wind
        + (playerDistance > 1e-3 ? away / playerDistance : 0.0) * pushed * pushed * 1.8;

    // --- This vertex ---
    uint segments = uint(push.blade.z);
    uint level;
    float side;
    bladeCorner(vertexId, segments, level, side);
    float t = float(level) / float(segments);

    // Some blades flower, mostly in patches: a stem with a small round head facing the camera.
    float flowerPatch = saturate(valueNoise(rootXZ / 9.0 + 40.0) * 3.0 - 1.6);
    bool flower = segments >= 4 && random(seed, 8) < push.flowers.x * flowerPatch * 4.0;
    // Curve: the tip moves along `bend` quadratically; bent blades get shorter.
    float bendLength = saturate(length(bend));
    float3 offset = float3(bend.x, 0.0, bend.y) * height * t * t;
    float3 center = root + float3(0.0, height * t * (1.0 - 0.4 * bendLength * t), 0.0) + offset;
    // Slightly wider in the middle, then tapering to a sharp tip.
    float halfWidth = push.blade.x * 0.5 * (1.0 - t * t) * lerp(1.0, 1.25, sin(t * 3.14159));
    BladeVertex result;
    result.position = center + across * side * halfWidth;
    result.gust = gust;
    result.t = t;
    result.flower = false;
    if (flower)
    {
        // The stem ends two levels below the tip; the last two levels form the head, a small
        // diamond facing the camera.
        float stemT = float(segments - 2) / float(segments);
        float stemHeight = height * 1.15;
        float3 stemTop = root + float3(0.0, stemHeight * stemT, 0.0) + float3(bend.x, 0.0, bend.y) * stemHeight * stemT * stemT * 0.6;
        float3 toCamera = normalize(cameraPos - stemTop);
        float3 right = normalize(cross(float3(0.0, 1.0, 0.0), toCamera));
        float radius = 0.032 * ringScale;
        if (level + 2 <= segments)
        {
            float stemFraction = t / stemT;
            float3 stem = root + float3(0.0, stemHeight * t, 0.0) + float3(bend.x, 0.0, bend.y) * stemHeight * t * t * 0.6;
            result.position =
                stem + across * side * push.blade.x * 0.12 * (1.0 - stemFraction * 0.5);
            if (level + 2 == segments)
                result.position = stemTop + right * side * 0.004;
        }
        else
        {
            float up = level == segments ? 2.0 : 1.0;
            result.position = stemTop + float3(0.0, radius * up, 0.0) + right * side * (level == segments ? 0.0 : radius);
            result.flower = true;
        }
    }
    return result;
}

[shader("vertex")]
VSOut vertexMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    SceneData scene = push.scene[0];
    Blade blade = push.blades[instanceId];
    float2 rootXZ = blade.root.xz;
    uint seed = blade.packed & 0xFFFFFFu;
    BladeVertex now = bladeVertex(blade, vertexId, scene.time, scene.player, scene.cameraPos.xyz);
    BladeVertex before = bladeVertex(
        blade, vertexId, scene.previousCamera.w, scene.previousPlayer, scene.previousCamera.xyz);
    float3 position = now.position;
    float t = now.t;

    VSOut output;
    output.flower = now.flower ? 1.0 : 0.0;
    // Colour: the meadow's colour field at the tip, darker and bluer towards the dense roots.
    // Gusts flatten the blades and show their lighter side: bright waves across the field.
    float3 tip = meadowColor(rootXZ) * lerp(0.96, 1.04, random(seed, 7));
    tip = lerp(tip, tip * 1.45 + float3(0.04, 0.05, 0.02), saturate(now.gust) * t);
    float3 rootColor = tip * float3(0.42, 0.48, 0.52);
    output.color = lerp(rootColor, tip, pow(t, 0.8));
    float3 normal = terrainNormal(rootXZ);
    if (output.flower > 0.0)
    {
        float3 colors[4] = {
            float3(0.95, 0.93, 0.86), // white
            float3(0.98, 0.80, 0.30), // buttercup yellow
            float3(0.98, 0.60, 0.70), // soft pink
            float3(0.70, 0.62, 0.98), // lavender
        };
        uint pick = random(seed, 9) < 0.4 ? 0 : 1 + uint(random(seed, 10) * 2.99);
        output.color = lerp(colors[pick], meadowColor(rootXZ), 0.2) * 0.8;
        normal = float3(0.0, 1.0, 0.0);
    }

    output.position = mul(scene.viewProj, float4(position, 1.0));
    output.currentClip = mul(scene.viewProjNoJitter, float4(position, 1.0));
    output.previousClip = mul(scene.previousViewProj, float4(before.position, 1.0));
    output.worldPos = position;
    output.normal = normal;
    output.height = t;
    output.retro = float4(0.0);
    if (retroFrame(scene)) // lit like the ground below it, without highlights
    {
        RetroLight light = retroLight(scene, position, normal, float3(0.0), 1.0);
        output.retro = float4(light.diffuse, light.fog);
    }
    return output;
}

[shader("fragment")]
SceneOutput fragmentMain(VSOut input)
{
    SceneOutput output = shade(input);
    // Blades keep the normal AO rebuilds from depth: their shading normals lean towards the sky.
    output.motion = float4(motionVector(input.currentClip, input.previousClip), kNoNormal, kNoNormal);
    return output;
}

SceneOutput shade(VSOut input)
{
    SceneData scene = push.scene[0];
    if (retroFrame(scene))
        return unlitOutput(
            retroShade(scene, input.color, input.retro.rgb, float3(0.0), input.retro.a));
    if (scene.debugView == 6) // white furnace: grass has no BRDF to test; blend into the sky
        return unlitOutput(float3(1.0));
    float3 n = normalize(input.normal);
    float3 l = normalize(scene.sunDir.xyz);
    float shadow = sunShadow(scene, input.worldPos, float3(0.0, 1.0, 0.0));
    if (scene.debugView == 3)
        return unlitOutput((0.2 + 0.8 * shadow).xxx);
    if (scene.debugView == 5)
        return unlitOutput(cloudShadow(scene, input.worldPos).xxx);

    // Lit as part of the hill (soft wrap), plus light shining through the thin tips when looking
    // towards the sun. The root-to-tip gradient is in the colour already.
    float3 toCamera = normalize(scene.cameraPos.xyz - input.worldPos);
    float diffuse = saturate((dot(n, l) + 0.3) / 1.3);
    float translucency = pow(saturate(dot(-toCamera, l)), 4.0) * input.height * 0.35 * (1.0 - input.flower);
    float3 direct = sunLight(scene) * (diffuse + translucency) * shadow;
    float fog = fogAmount(scene, input.worldPos);
    LitSurface lit;
    lit.direct = lerp(input.color * direct, fogColor(scene, input.worldPos), fog);
    lit.reflectance = input.color * (1.0 - fog);
    lit.diffuse = ambientLight(scene, n) * lit.reflectance;
    lit.specular = float3(0.0);
    lit.nv = saturate(dot(n, toCamera));
    lit.roughness = 1.0;
    return sceneOutput(scene, lit, n);
}

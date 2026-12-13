// Grass, GPU-driven. Blades live on a grid of cells around the camera, one ring of cells per
// draw. Each frame `cullMain` (compute) tests every cell and appends the visible blades to a list,
// counting them in an indirect draw command, together with everything about the blade that is the
// same for all its corners (shape, wind, colour); `vertexMain` then only places the corners. A
// cell's world coordinates seed a hash for position, rotation, height and color, so blades stay
// put as the camera moves.
import common;
import atmosphere;
import lighting;
import shadows;
import meadow;
import retro;

// One visible blade, written by cullMain (48 bytes: kBladeSize in renderer.cpp).
struct Blade
{
    float3 root;
    uint packed;       // bits 0-23: random seed, bits 24-31: ring fade (0..255)
    float2 bend;       // where the wind, the player and the blade's lean push its tip, now
    float2 lastBend;   // the same last frame, for the motion vector
    float height;      // metres, ring fade included
    float gust;        // how strongly a gust bends the blade now (it lightens the tips)
    uint color;        // meadow colour, 10 bits per channel; bit 31: the blade flowers
    uint normal;       // the terrain's normal below it: x and z, snorm16 each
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
    uint levels;      // max-height pyramid levels (level 0 is the heightmap)
    uint mainViewOnly; // 0: the water reflection also consumes this ring
};
[[vk::push_constant]] ConstantBuffer<GrassPush> push;

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    nointerpolation uint normal : NORMAL0; // the packed terrain normal is constant per blade
    float3 color : COLOR0;
    float2 shape : TEXCOORD0;        // x: 0 at the root, 1 at the tip; y: 1 on flower heads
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

// --- Terrain horizon culling ---
// The heightmap mip chain stores the maximum height of each cell, so a clear cell can be skipped
// in one lookup. Only a gap where the actual terrain is above the line of sight culls a blade.

uint levelSide(uint base, uint level)
{
    return (base + (1u << level) - 1u) >> level;
}

uint levelOffset(uint base, uint level)
{
    // Power-of-two heightfields lose three quarters of their texels at each level.
    if ((base & (base - 1)) == 0)
    {
        uint side = base >> level;
        return (base * base - side * side) / 3u * 4u;
    }
    uint offset = 0;
    for (uint idx = 0; idx < level; ++idx)
    {
        const uint side = levelSide(base, idx);
        offset += side * side;
    }
    return offset;
}

// True when terrain rises above the line of sight from the camera to the blade's top. The ray
// walks the heightmap pyramid cell by cell: a cell whose maximum height is below the line is
// skipped whole; cells that might block are refined. Only an actual terrain height at level 0
// rejects a blade, so a visible blade is never culled.
bool terrainOccluded(float3 root, SceneData scene)
{
    const uint levels = push.levels;
    if (levels == 0)
        return false;
    float3 eye = scene.cameraPos.xyz;
    float3 target = root + float3(0.0, push.blade.y * 1.9, 0.0); // tall flowers included
    float2 delta = target.xz - eye.xz;
    float distance = length(delta);
    if (distance < 2.0)
        return false;
    float2 direction = delta / distance;
    const float2 origin = push.terrain.xy;
    const float spacing = push.terrain.z;
    const float kBias = 0.05;

    float t = 0.0;
    uint level = levels - 1;
    for (uint iteration = 0; iteration < 96 && t < distance; ++iteration)
    {
        float cellSize = spacing * float(1u << level);
        uint side = levelSide(uint(push.terrain.w), level);
        float2 p = eye.xz + direction * (t + 1e-4);
        int2 cell = int2(floor((p - origin) / cellSize));
        if (cell.x < 0 || cell.y < 0 || cell.x >= int(side) || cell.y >= int(side))
            return false; // beyond the heightmap: draw it

        // Where the ray leaves this cell.
        float tExit = distance;
        float2 cellMin = origin + float2(cell) * cellSize;
        if (abs(direction.x) > 1e-6)
            tExit = min(
                tExit,
                (cellMin.x + (direction.x > 0.0 ? cellSize : 0.0) - eye.x) / direction.x);
        if (abs(direction.y) > 1e-6)
            tExit = min(
                tExit,
                (cellMin.y + (direction.y > 0.0 ? cellSize : 0.0) - eye.z) / direction.y);
        tExit = clamp(tExit, t + 1e-4, distance);

        float lineNow = lerp(eye.y, target.y, saturate(t / distance));
        float lineExit = lerp(eye.y, target.y, saturate(tExit / distance));
        uint index = levelOffset(uint(push.terrain.w), level) + uint(cell.y) * side + uint(cell.x);
        if (push.heights[index] < min(lineNow, lineExit) - kBias)
        {
            t = tExit;
            if (level + 1 < levels)
                ++level;
            continue;
        }
        if (level > 0)
        {
            --level;
            continue;
        }
        if (terrainHeight(p) > lineNow + kBias)
            return true;
        t = tExit;
    }
    return false;
}

// Which blade corner this vertex is: level 0..segments (segments = tip), side -1 / +1 (0 at tip).
// A blade is one triangle strip: left and right corner of each level, then the tip.
void bladeCorner(uint vertexId, uint segments, out uint level, out float side)
{
    level = min(vertexId / 2, segments);
    side = vertexId == 2 * segments ? 0.0 : ((vertexId & 1) != 0 ? 1.0 : -1.0);
}

// A bent blade stays between the root and its horizontal tip displacement. Bound the
// entire quadratic curve, including its width, before submitting any of its vertices.
bool outsideView(Blade blade, float4x4 viewProj)
{
    float3 span = float3(blade.bend.x, 1.0, blade.bend.y) * blade.height;
    float3 extent = abs(span) * 0.5;
    extent.xz += push.blade.x * 0.625 + 0.001;
    float4 center = mul(viewProj, float4(blade.root + span * 0.5, 1.0));
    float maxW = center.w + dot(abs(viewProj[3].xyz), extent);
    float2 reach = float2(dot(abs(viewProj[0].xyz), extent), dot(abs(viewProj[1].xyz), extent));
    return any(abs(center.xy) > maxW + reach);
}

// Tests one grid cell: is there a blade, is it inside this ring and inside the camera's view?
[shader("compute")]
[numthreads(8, 8, 1)]
void cullMain(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID)
{
    uint cells = uint(push.ring.w);
    SceneData scene = push.scene[0];

    float cellSize = push.ring.z;
    int2 cameraCell = int2(floor(scene.cameraPos.xz / cellSize));
    // Reject whole patches before hashing roots. Six cells cover the half-diagonal of
    // an 8x8 patch including jitter. The last patch can extend beyond the grid.
    int2 origin = cameraCell - int(cells / 2);
    float2 center = float2(origin + int2(group.xy * 8) + 4) * cellSize;
    float radius = 6.0 * cellSize;
    float range = length(center - scene.cameraPos.xz);
    if (range > push.ring.y + radius || range + radius < push.ring.x)
        return;
    if (any(id.xy >= cells))
        return;
    int2 cell = origin + int2(id.xy);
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
    if (push.mainViewOnly != 0 && uint(push.blade.z) >= 4 && terrainOccluded(root, scene))
        return; // behind a hill

    Blade blade = makeBlade(root, seed, ringScale, scene);
    // Flowers have a wider head. Shared rings must also cover the reflected camera.
    if (push.mainViewOnly != 0 && (blade.color & 0x80000000u) == 0 &&
        outsideView(blade, scene.viewProj))
        return;

    uint slot;
    InterlockedAdd(push.command[0].instanceCount, 1u, slot);
    push.blades[slot] = blade;
}

// How far the wind and the player bend a blade's tip at `time`, on top of its own lean.
float2 windBend(float2 rootXZ, float rootY, uint seed, float time, float4 player, out float gust)
{
    // Gusts travel across the meadow as waves, plus a little per-blade flutter.
    gust = windGust(rootXZ, time) * push.blade.w;
    float flutter = sin(time * 4.0 + random(seed, 6) * 6.2831853) * 0.08;
    float2 wind = windDirection() * push.blade.w * (0.12 + flutter) + windDirection() * gust * 0.75;

    // The player pushes blades aside.
    float2 away = rootXZ - player.xz;
    float playerDistance = length(away);
    float pushed = 0.0;
    if (player.w > 0.0 && abs(player.y - rootY) < 1.5)
        pushed = saturate(1.0 - playerDistance / player.w);
    return wind + (playerDistance > 1e-3 ? away / playerDistance : 0.0) * pushed * pushed * 1.8;
}

// Direction of a blade's flat side.
float3 bladeAcross(uint seed)
{
    float yaw = random(seed, 4) * 6.2831853;
    return float3(cos(yaw), 0.0, sin(yaw));
}

uint packUnorm10(float3 color)
{
    uint3 bits = uint3(round(saturate(color) * 1023.0));
    return bits.x | (bits.y << 10) | (bits.z << 20);
}

float3 unpackUnorm10(uint bits)
{
    return float3(bits & 1023u, (bits >> 10) & 1023u, (bits >> 20) & 1023u) / 1023.0;
}

// Everything about a blade that is the same for all its corners, worked out once per blade.
Blade makeBlade(float3 root, uint seed, float ringScale, SceneData scene)
{
    float2 rootXZ = root.xz;
    Blade blade;
    blade.root = root;
    blade.packed = seed | (uint(saturate(ringScale) * 255.0) << 24);
    float fade = float(blade.packed >> 24) / 255.0; // as the vertex shader reads it back

    // Clumps: blades grow in tufts, tallest in the middle and leaning outwards.
    float2 clumpPos = rootXZ / 0.8;
    float clump = valueNoise(clumpPos);
    float2 clumpSlope = float2(
        valueNoise(clumpPos + float2(0.2, 0.0)), valueNoise(clumpPos + float2(0.0, 0.2))) - clump;
    blade.height =
        push.blade.y * lerp(0.55, 1.35, clump) * lerp(0.85, 1.15, random(seed, 3)) * fade;
    float3 across = bladeAcross(seed);
    float2 lean = float2(-across.z, across.x) * lerp(0.05, 0.2, random(seed, 5)) - clumpSlope * 2.5;

    blade.bend = lean + windBend(rootXZ, root.y, seed, scene.time, scene.player, blade.gust);
    blade.lastBend = blade.bend;
    if (scene.jitter.w != 0.0)
    {
        float lastGust;
        blade.lastBend = lean + windBend(
            rootXZ, root.y, seed, scene.previousCamera.w, scene.previousPlayer, lastGust);
    }

    // Some blades flower, mostly in patches: a stem with a small round head facing the camera.
    float flowerPatch = saturate(valueNoise(rootXZ / 9.0 + 40.0) * 3.0 - 1.6);
    bool flower = uint(push.blade.z) >= 4 && random(seed, 8) < push.flowers.x * flowerPatch * 4.0;
    blade.color = packUnorm10(meadowColor(rootXZ)) | (flower ? 0x80000000u : 0u);

    float3 normal = terrainNormal(rootXZ);
    int2 snorm = int2(round(clamp(normal.xz, -1.0, 1.0) * 32767.0));
    blade.normal = (uint(snorm.x) & 0xFFFFu) | (uint(snorm.y) << 16);
    return blade;
}

// A normal pointing upwards, from its x and z.
float3 upwardNormal(float2 xz)
{
    return float3(xz.x, sqrt(saturate(1.0 - dot(xz, xz))), xz.y);
}

float2 normalXZ(uint bits)
{
    return float2(int2(int(bits << 16) >> 16, int(bits) >> 16)) / 32767.0;
}

// One corner of a blade, bent by `bend`: where it is, how far up the blade, on a flower head?
struct BladeVertex
{
    float3 position;
    float t;      // 0 at the root, 1 at the tip
    bool flower;  // on a flower head
};

BladeVertex bladeVertex(Blade blade, uint vertexId, float2 bend, float3 cameraPos)
{
    float3 root = blade.root;
    uint seed = blade.packed & 0xFFFFFFu;
    float ringScale = float(blade.packed >> 24) / 255.0;
    float height = blade.height;
    float3 across = bladeAcross(seed);

    uint segments = uint(push.blade.z);
    uint level;
    float side;
    bladeCorner(vertexId, segments, level, side);
    float t = float(level) / float(segments);

    // Curve: the tip moves along `bend` quadratically; bent blades get shorter.
    float bendLength = saturate(length(bend));
    float3 offset = float3(bend.x, 0.0, bend.y) * height * t * t;
    float3 center = root + float3(0.0, height * t * (1.0 - 0.4 * bendLength * t), 0.0) + offset;
    // Slightly wider in the middle, then tapering to a sharp tip.
    float halfWidth = push.blade.x * 0.5 * (1.0 - t * t) * lerp(1.0, 1.25, sin(t * 3.14159));
    BladeVertex result;
    result.position = center + across * side * halfWidth;
    result.t = t;
    result.flower = false;
    if ((blade.color & 0x80000000u) != 0)
    {
        // The stem ends two levels below the tip; the last two levels form the head, a small
        // diamond facing the camera.
        float stemT = float(segments - 2) / float(segments);
        float stemHeight = height * 1.15;
        float3 bend3 = float3(bend.x, 0.0, bend.y);
        float3 stemTop = root + float3(0.0, stemHeight * stemT, 0.0)
            + bend3 * stemHeight * stemT * stemT * 0.6;
        float3 toCamera = normalize(cameraPos - stemTop);
        float3 right = normalize(cross(float3(0.0, 1.0, 0.0), toCamera));
        float radius = 0.032 * ringScale;
        if (level + 2 <= segments)
        {
            float stemFraction = t / stemT;
            float3 stem =
                root + float3(0.0, stemHeight * t, 0.0) + bend3 * stemHeight * t * t * 0.6;
            result.position =
                stem + across * side * push.blade.x * 0.12 * (1.0 - stemFraction * 0.5);
            if (level + 2 == segments)
                result.position = stemTop + right * side * 0.004;
        }
        else
        {
            float up = level == segments ? 2.0 : 1.0;
            result.position = stemTop + float3(0.0, radius * up, 0.0)
                + right * side * (level == segments ? 0.0 : radius);
            result.flower = true;
        }
    }
    return result;
}

// Only the main view needs the previous pose. In reflections the compiler can drop it.
struct MotionVertex
{
    VSOut surface;
    float3 previousClip : POSITION2;
};

[shader("vertex")]
MotionVertex vertexMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    MotionVertex result;
    result.surface = buildVertex(vertexId, instanceId, result.previousClip);
    return result;
}

[shader("vertex")]
VSOut reflectionVertex(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    float3 unused;
    return buildVertex(vertexId, instanceId, unused);
}

VSOut buildVertex(uint vertexId, uint instanceId, out float3 previousClip)
{
    SceneData scene = push.scene[0];
    Blade blade = push.blades[instanceId];
    uint seed = blade.packed & 0xFFFFFFu;
    BladeVertex now = bladeVertex(blade, vertexId, blade.bend, scene.cameraPos.xyz);
    float3 position = now.position;
    float t = now.t;

    VSOut output;
    float flower = now.flower ? 1.0 : 0.0;
    // Colour: the meadow's colour field at the tip, darker and bluer towards the dense roots.
    // Gusts flatten the blades and show their lighter side: bright waves across the field.
    float3 meadow = unpackUnorm10(blade.color);
    float3 tip = meadow * lerp(0.96, 1.04, random(seed, 7));
    tip = lerp(tip, tip * 1.45 + float3(0.04, 0.05, 0.02), saturate(blade.gust) * t);
    float3 rootColor = tip * float3(0.42, 0.48, 0.52);
    output.color = lerp(rootColor, tip, pow(t, 0.8));
    if (now.flower)
    {
        float3 colors[4] = {
            float3(0.95, 0.93, 0.86), // white
            float3(0.98, 0.80, 0.30), // buttercup yellow
            float3(0.98, 0.60, 0.70), // soft pink
            float3(0.70, 0.62, 0.98), // lavender
        };
        uint pick = random(seed, 9) < 0.4 ? 0 : 1 + uint(random(seed, 10) * 2.99);
        output.color = lerp(colors[pick], meadow, 0.2) * 0.8;
    }

    output.position = mul(scene.viewProj, float4(position, 1.0));
    previousClip = float3(0.0);
    if (scene.jitter.w != 0.0)
    {
        BladeVertex before = bladeVertex(blade, vertexId, blade.lastBend, scene.previousCamera.xyz);
        previousClip = mul(scene.previousViewProj, float4(before.position, 1.0)).xyw;
    }
    output.worldPos = position;
    output.normal = blade.normal;
    output.shape = float2(t, flower);
    return output;
}

[shader("fragment")]
float4 reflectionMain(VSOut input) : SV_Target0
{
    return shade(input).color;
}

SceneOutput shadeScene(MotionVertex input)
{
    SceneOutput output = shade(input.surface);
    // Blades keep the normal AO rebuilds from depth: their shading normals lean towards the sky.
    float2 motion = motionVector(push.scene[0], input.surface.position.xy, input.previousClip);
    output.motion = float4(motion, kNoNormal, kNoNormal);
    return output;
}

SceneOutput shade(VSOut input)
{
    SceneData scene = push.scene[0];
    float height = input.shape.x;
    float flower = input.shape.y;
    // Flower heads point up. Their existing blend weight also interpolates the normal.
    float3 n = upwardNormal(normalXZ(input.normal) * (1.0 - flower));
    if (retroFrame(scene)) // lit like the ground below it, without highlights
    {
        RetroLight light = retroLight(scene, input.worldPos, n, float3(0.0), 1.0);
        return unlitOutput(retroShade(scene, input.color, light.diffuse, float3(0.0), light.fog));
    }
    if (scene.debugView == 6) // white furnace: grass has no BRDF to test; blend into the sky
        return unlitOutput(float3(1.0));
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
    float translucency = pow(saturate(dot(-toCamera, l)), 4.0) * height * 0.35 * (1.0 - flower);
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


[shader("fragment")]
SceneOutput fragmentMain(MotionVertex input)
{
    return shadeScene(input);
}

[shader("fragment")]
OccludedOutput occludedMain(MotionVertex input)
{
    SceneOutput lit = shadeScene(input);
    OccludedOutput result = {lit.color, lit.diffuse, lit.specular, lit.motion};
    return result;
}

[shader("fragment")]
DirectOutput directMain(MotionVertex input)
{
    SceneOutput lit = shadeScene(input);
    DirectOutput result = {lit.color, lit.motion};
    return result;
}

#include "world/cloudbreak_course.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

namespace grphx
{

namespace
{

// Surfaces, one look per zone.
constexpr Material kStone{.roughness = 0.8f};
constexpr Material kWood{.roughness = 0.7f};
constexpr Material kMarble{.roughness = 0.3f, .clearcoat = 1.0f, .clearcoatRoughness = 0.03f};
constexpr Material kVelvet{.roughness = 0.9f, .sheen = 1.0f, .sheenRoughness = 0.4f};
constexpr Material kSteel{.roughness = 0.45f, .metallic = 1.0f};
constexpr Material kDeck{.roughness = 0.6f, .metallic = 1.0f};
constexpr Material kChrome{.roughness = 0.08f, .metallic = 1.0f};
constexpr Material kPolishedMetal{.roughness = 0.3f, .metallic = 1.0f};
constexpr Material kNeonBody{.roughness = 0.35f, .clearcoat = 0.6f, .clearcoatRoughness = 0.1f};

glm::vec3 const kStoneColor{0.60f, 0.58f, 0.54f};
glm::vec3 const kMossy{0.42f, 0.48f, 0.38f};
glm::vec3 const kPlanks{0.42f, 0.28f, 0.16f};
glm::vec3 const kMarbleColor{0.86f, 0.85f, 0.82f};
glm::vec3 const kPitColor{0.26f, 0.25f, 0.24f};
glm::vec3 const kIron{0.56f, 0.57f, 0.58f}; // reflectances at normal incidence (metals)
glm::vec3 const kDarkIron{0.30f, 0.31f, 0.33f};
glm::vec3 const kSilver{0.97f, 0.96f, 0.92f};
glm::vec3 const kCopper{0.96f, 0.64f, 0.54f};
glm::vec3 const kBrass{0.91f, 0.78f, 0.42f};
glm::vec3 const kGold{1.00f, 0.77f, 0.34f};
glm::vec3 const kNight{0.06f, 0.07f, 0.10f};

// Glowing guides, the same everywhere: cyan along walls to run on, amber along ledges to catch.
glm::vec3 const kRunColor{0.10f, 0.80f, 1.00f};
glm::vec3 const kLedgeColor{1.00f, 0.55f, 0.08f};
glm::vec3 const kPink{1.00f, 0.10f, 0.50f};
glm::vec3 const kLime{0.40f, 1.00f, 0.10f};
glm::vec3 const kMolten{1.00f, 0.35f, 0.05f};

// Brightness of the glowing parts (cd/m^2): guides show by day, the summit's neon at dusk.
constexpr float kGuideGlow = 12000.0f;
constexpr float kNeonGlow = 180.0f;
constexpr float kPadGlow = 1500.0f;  // by day
constexpr float kDuskPadGlow = 0.6f; // at the summit, where the exposure is far higher
constexpr float kMoltenGlow = 40000.0f;

constexpr Material glow(float luminance)
{
    return {.roughness = 0.5f, .emission = luminance};
}

glm::quat const kUpright{1.0f, 0.0f, 0.0f, 0.0f};
glm::quat const kAlongZ = glm::angleAxis(glm::half_pi<float>(), glm::vec3(1.0f, 0.0f, 0.0f));

// The zones, in course order; each becomes one mesh.
constexpr size_t kLakeshore = 0;
constexpr size_t kHall = 1;
constexpr size_t kFoundry = 2;
constexpr size_t kSkyStairs = 3;
constexpr size_t kSummit = 4;
constexpr size_t kZones = 5;

// Collects the pieces of the course. Works in coordinates around the terrain's middle (x, z);
// heights are world heights.
class Builder
{
    Terrain const &d_terrain;
    glm::vec2      d_center;
    CourseLayout   d_layout;
    size_t         d_zone = kLakeshore;

    public:
        explicit Builder(Terrain const &terrain);

        void setZone(size_t zone) { d_zone = zone; }
        CourseLayout &layout() { return d_layout; }
        glm::vec3 world(glm::vec3 local) const;
        float ground(float x, float z) const;
        // Over a rectangle, sampled every few metres.
        float lowestGround(glm::vec2 x, glm::vec2 z) const;
        float highestGround(glm::vec2 x, glm::vec2 z) const;

        // A box spanning x[0]..x[1], y[0]..y[1] and z[0]..z[1].
        void
        box(glm::vec2 x,
            glm::vec2 y,
            glm::vec2 z,
            glm::vec3 color,
            Material material,
            bool solid = true);
        // A box from below the ground up to `top`.
        void column(glm::vec2 x, glm::vec2 z, float top, glm::vec3 color, Material material);
        void rotatedBox(
            glm::vec3 center,
            glm::vec3 halfSize,
            glm::quat rotation,
            glm::vec3 color,
            Material material,
            bool solid = true);
        void cylinder(
            glm::vec3 center,
            float radius,
            float halfHeight,
            glm::vec3 color,
            Material material,
            bool solid = true,
            glm::quat rotation = kUpright);
        // An upright cylinder from `bottom` up to `top`.
        void post(glm::vec2 xz, float radius, glm::vec2 y, glm::vec3 color, Material material);
        // The same from below the ground.
        void pillar(glm::vec2 xz, float radius, float top, glm::vec3 color, Material material);
        // A glowing pad flush with the floor at `top`; the space above it is a checkpoint.
        void checkpoint(
            glm::vec2 center,
            glm::vec2 halfSize,
            float top,
            char const *name,
            float luminance = kPadGlow,
            float yaw = 180.0f);
        // Glowing strips along a wall's faces that look along x (`faces`: -1, 1 or 0 for both).
        void stripsAlongZ(
            glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance);
        void stripsAlongX(
            glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance);
};

Builder::Builder(Terrain const &terrain) :
    d_terrain(terrain),
    d_center(terrain.origin().x + terrain.halfSize(), terrain.origin().z + terrain.halfSize())
{
}

glm::vec3 Builder::world(glm::vec3 local) const
{
    return {local.x + d_center.x, local.y, local.z + d_center.y};
}

float Builder::ground(float x, float z) const
{
    return d_terrain.heightAt(x + d_center.x, z + d_center.y);
}

float Builder::lowestGround(glm::vec2 x, glm::vec2 z) const
{
    float lowest = std::numeric_limits<float>::max();
    constexpr size_t kSteps = 6;
    for (size_t ix = 0; ix <= kSteps; ++ix)
        for (size_t iz = 0; iz <= kSteps; ++iz)
            lowest = std::min(
                lowest,
                ground(
                    glm::mix(x[0], x[1], static_cast<float>(ix) / kSteps),
                    glm::mix(z[0], z[1], static_cast<float>(iz) / kSteps)));
    return lowest;
}

float Builder::highestGround(glm::vec2 x, glm::vec2 z) const
{
    float highest = std::numeric_limits<float>::lowest();
    constexpr size_t kSteps = 12;
    for (size_t ix = 0; ix <= kSteps; ++ix)
        for (size_t iz = 0; iz <= kSteps; ++iz)
            highest = std::max(
                highest,
                ground(
                    glm::mix(x[0], x[1], static_cast<float>(ix) / kSteps),
                    glm::mix(z[0], z[1], static_cast<float>(iz) / kSteps)));
    return highest;
}

void Builder::box(
    glm::vec2 x, glm::vec2 y, glm::vec2 z, glm::vec3 color, Material material, bool solid)
{
    glm::vec3 const low{x[0], y[0], z[0]};
    glm::vec3 const high{x[1], y[1], z[1]};
    rotatedBox(0.5f * (low + high), 0.5f * (high - low), kUpright, color, material, solid);
}

void Builder::column(glm::vec2 x, glm::vec2 z, float top, glm::vec3 color, Material material)
{
    box(x, {lowestGround(x, z) - 1.0f, top}, z, color, material);
}

void Builder::rotatedBox(
    glm::vec3 center,
    glm::vec3 halfSize,
    glm::quat rotation,
    glm::vec3 color,
    Material material,
    bool solid)
{
    d_layout.pieces.push_back(
        {PieceShape::Box, world(center), halfSize, rotation, color, material, d_zone, solid});
}

void Builder::cylinder(
    glm::vec3 center,
    float radius,
    float halfHeight,
    glm::vec3 color,
    Material material,
    bool solid,
    glm::quat rotation)
{
    d_layout.pieces.push_back(
        {PieceShape::Cylinder,
         world(center),
         {radius, halfHeight, radius},
         rotation,
         color,
         material,
         d_zone,
         solid});
}

void Builder::post(glm::vec2 xz, float radius, glm::vec2 y, glm::vec3 color, Material material)
{
    cylinder({xz.x, 0.5f * (y[0] + y[1]), xz.y}, radius, 0.5f * (y[1] - y[0]), color, material);
}

void Builder::pillar(glm::vec2 xz, float radius, float top, glm::vec3 color, Material material)
{
    float const bottom =
        lowestGround({xz.x - radius, xz.x + radius}, {xz.y - radius, xz.y + radius}) - 1.0f;
    post(xz, radius, {bottom, top}, color, material);
}

void Builder::checkpoint(
    glm::vec2 center, glm::vec2 halfSize, float top, char const *name, float luminance, float yaw)
{
    glm::vec2 const low = center - halfSize;
    glm::vec2 const high = center + halfSize;
    box({low.x, high.x},
        {top - 0.03f, top + 0.02f},
        {low.y, high.y},
        kGold,
        glow(luminance),
        false);
    d_layout.checkpoints.push_back(
        {world({low.x, top - 0.5f, low.y}), world({high.x, top + 3.0f, high.y}), name, yaw});
}

void Builder::stripsAlongZ(
    glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance)
{
    for (int const side : {-1, 1})
    {
        if (faces != 0 and faces != side)
            continue;
        float const face = side < 0 ? x[0] : x[1];
        float const out = static_cast<float>(side) * 0.04f;
        box({face + std::min(0.0f, out), face + std::max(0.0f, out)},
            {y - 0.07f, y + 0.07f},
            {z[0] + 0.3f, z[1] - 0.3f},
            color,
            glow(luminance),
            false);
    }
}

void Builder::stripsAlongX(
    glm::vec2 x, glm::vec2 z, float y, int faces, glm::vec3 color, float luminance)
{
    for (int const side : {-1, 1})
    {
        if (faces != 0 and faces != side)
            continue;
        float const face = side < 0 ? z[0] : z[1];
        float const out = static_cast<float>(side) * 0.04f;
        box({x[0] + 0.3f, x[1] - 0.3f},
            {y - 0.07f, y + 0.07f},
            {face + std::min(0.0f, out), face + std::max(0.0f, out)},
            color,
            glow(luminance),
            false);
    }
}

// From the lake's middle along z (`direction` -1 or 1) to the first dry ground.
float shoreZ(Builder const &b, glm::vec2 lake, float water, float direction)
{
    for (size_t step = 0; step != 400; ++step)
    {
        float const z = lake.y + direction * 0.25f * static_cast<float>(step);
        if (b.ground(lake.x, z) > water + 0.02f)
            return z;
    }
    return lake.y + direction * 100.0f;
}

// From `z` inland (`direction`) to where the ground reaches `height`.
float inlandZ(Builder const &b, float x, float z, float direction, float height)
{
    for (size_t step = 0; step != 200; ++step)
    {
        float const at = z + direction * 0.25f * static_cast<float>(step);
        if (b.ground(x, at) >= height)
            return at;
    }
    return z + direction * 50.0f;
}

// A dock on posts from the shore out over the water, its top at `top`.
void dock(Builder &b, glm::vec2 z, float top, float bed)
{
    b.box({-1.5f, 1.5f}, {top - 0.3f, top}, z, kPlanks, kWood);
    auto const posts = static_cast<size_t>((z[1] - z[0] - 1.0f) / 3.0f) + 1;
    for (size_t idx = 0; idx != posts; ++idx)
        for (float const x : {-1.3f, 1.3f})
            b.post(
                {x, z[0] + 1.0f + 3.0f * static_cast<float>(idx)},
                0.15f,
                {bed, top - 0.3f},
                kPlanks * 0.7f,
                kWood);
}

// Zone 1: the start on the south bank, a dock, stepping stones and a ruined wall to run along
// across the lake, a fallen log to balance on and a dock on the far side.
void buildLakeshore(Builder &b, Terrain const &terrain)
{
    b.setZone(kLakeshore);
    float const water = terrain.waterLevel();
    glm::vec3 const middle = b.world({});
    glm::vec2 const lake = terrain.lakeCenter() - glm::vec2(middle.x, middle.z);
    float const bed = water - 4.0f; // below the deepest point
    float const deck = water + 0.7f;
    float const south = shoreZ(b, lake, water, -1.0f);
    float const north = shoreZ(b, lake, water, 1.0f);
    float const southLand = inlandZ(b, 0.0f, south, -1.0f, deck);
    float const northLand = inlandZ(b, 0.0f, north, 1.0f, deck);
    dock(b, {southLand, south + 6.0f}, deck, bed);
    dock(b, {north - 6.0f, northLand}, deck, bed);

    // The start: a stone platform under an arch, looking north over the lake.
    float const start = southLand - 18.0f;
    float const floor = b.highestGround({-3.0f, 3.0f}, {start - 3.0f, start + 3.0f}) + 0.3f;
    b.column({-3.0f, 3.0f}, {start - 3.0f, start + 3.0f}, floor, kStoneColor, kStone);
    for (float const x : {-3.2f, 3.2f})
        b.box(
            {x - 0.35f, x + 0.35f},
            {floor, floor + 4.0f},
            {start + 2.2f, start + 2.9f},
            kStoneColor,
            kStone);
    b.box(
        {-3.55f, 3.55f},
        {floor + 4.0f, floor + 4.6f},
        {start + 2.2f, start + 2.9f},
        kStoneColor,
        kStone);
    b.box(
        {-2.8f, 2.8f},
        {floor + 3.9f, floor + 4.0f},
        {start + 2.45f, start + 2.65f},
        kLedgeColor,
        glow(kGuideGlow),
        false);
    b.layout().spawn = b.world({0.0f, floor + 0.2f, start});

    // Stepping stones up to a stretch with a ruined wall beside it and nothing to step on.
    float const first = south + 6.0f;
    float const last = north - 6.0f;
    float const crossing = 0.5f * (first + last); // halfway over the water
    auto const stone = [&](float x, float z, float radius)
    { b.post({x, z}, radius, {bed, water + 0.5f}, kStoneColor, kStone); };
    float const runStart = crossing - 8.0f;
    auto const steps =
        static_cast<size_t>(std::max(1.0f, std::round((runStart - first - 3.0f) / 4.0f)));
    for (size_t idx = 0; idx != steps; ++idx)
    {
        float const z =
            glm::mix(first + 3.0f, runStart, static_cast<float>(idx) / static_cast<float>(steps));
        stone(idx % 2 == 0 ? 1.0f : -1.0f, z, 0.9f);
    }
    stone(-0.8f, runStart, 1.2f);
    b.box({-2.9f, -2.3f}, {bed, water + 4.5f}, {crossing - 9.0f, crossing + 9.0f}, kMossy, kStone);
    b.stripsAlongZ(
        {-2.9f, -2.3f}, {crossing - 9.0f, crossing + 9.0f}, water + 2.2f, 1, kRunColor, kGuideGlow);
    stone(-0.8f, crossing + 8.0f, 1.2f);

    // A fallen log from the last stone to the far dock.
    float const logStart = crossing + 9.0f;
    if (last - logStart > 3.0f)
        b.cylinder(
            {-0.8f, water + 0.2f, 0.5f * (logStart + last)},
            0.35f,
            0.5f * (last - logStart) + 0.3f,
            kPlanks,
            kWood,
            true,
            kAlongZ);

    // Broken columns standing in the water, off the path.
    constexpr std::array<glm::vec3, 5> kRuins{{
        {-7.0f, -6.0f, 2.5f},
        {-9.5f, 4.0f, 1.2f},
        {6.5f, -2.0f, 3.4f},
        {8.0f, 7.0f, 1.8f},
        {7.5f, -10.0f, 0.8f},
    }};
    for (glm::vec3 const ruin : kRuins)
        b.post({ruin.x, crossing + ruin.y}, 0.6f, {bed, water + ruin.z}, kMossy, kStone);
}

// Zone 2: a marble colonnade under a slatted roof. Two pits cross it: one to wall run over, one
// for a wall-run chain; a bench between them to vault. At the end a tall mirror, and the way on
// leaves through the east side. Returns the floor's height.
float buildHall(Builder &b)
{
    b.setZone(kHall);
    constexpr glm::vec2 kWidth{-7.5f, 7.5f};
    constexpr float kStart = -48.0f;
    constexpr float kEnd = 31.0f;
    // Raised so its pits keep their depth wherever the ground lies: climbable, with a jump and a
    // ledge catch.
    float const floor = b.highestGround(kWidth, {kStart, kEnd}) + 3.6f;
    float const base = b.lowestGround(kWidth, {kStart, kEnd}) - 1.0f;
    float const pit = floor - 3.5f;

    for (glm::vec2 const z :
         {glm::vec2{kStart, -30.0f}, glm::vec2{-18.0f, -8.0f}, glm::vec2{12.0f, kEnd}})
        b.box(kWidth, {base, floor}, z, kMarbleColor, kMarble);
    for (glm::vec2 const z : {glm::vec2{-30.0f, -18.0f}, glm::vec2{-8.0f, 12.0f}})
    {
        b.box(kWidth, {base, pit}, z, kPitColor, kStone);
        b.stripsAlongX(kWidth, z, floor - 0.1f, 0, kLedgeColor, kGuideGlow); // the pit's edges
    }

    // Steps up from the lakeshore, each a hop high.
    for (size_t idx = 0; idx != 12; ++idx)
    {
        float const top = floor - 0.8f * static_cast<float>(idx + 1);
        float const z0 = kStart - 1.6f * static_cast<float>(idx + 1);
        if (top < b.highestGround({-3.0f, 3.0f}, {z0, z0 + 1.6f}) + 0.1f)
            break;
        b.column({-3.0f, 3.0f}, {z0, z0 + 1.6f}, top, kMarbleColor, kMarble);
    }
    b.checkpoint({0.0f, -45.0f}, {3.0f, 2.0f}, floor, "Lakeshore");

    // The first pit: a wall to run along.
    b.box({-4.8f, -4.2f}, {pit, floor + 5.0f}, {-32.0f, -16.0f}, kMarbleColor, kMarble);
    b.stripsAlongZ({-4.8f, -4.2f}, {-32.0f, -16.0f}, floor + 2.0f, 1, kRunColor, kGuideGlow);
    b.box(kWidth, {floor, floor + 1.0f}, {-13.75f, -12.75f}, kMarbleColor, kMarble); // bench

    // The second pit: along the left wall, across to the right one, onto the floor beyond.
    b.box({-3.1f, -2.5f}, {pit, floor + 4.6f}, {-12.0f, 4.0f}, kMarbleColor, kMarble);
    b.stripsAlongZ({-3.1f, -2.5f}, {-12.0f, 4.0f}, floor + 1.8f, 1, kRunColor, kGuideGlow);
    b.box({2.5f, 3.1f}, {pit, floor + 7.1f}, {2.0f, 18.0f}, kMarbleColor, kMarble);
    b.stripsAlongZ({2.5f, 3.1f}, {2.0f, 18.0f}, floor + 3.0f, -1, kRunColor, kGuideGlow);

    // Columns and a slatted roof: shadow stripes on the floor, occlusion where they meet.
    glm::vec3 const columnColor{0.80f, 0.78f, 0.74f};
    glm::vec3 const red{0.35f, 0.03f, 0.06f};
    glm::vec3 const blue{0.04f, 0.06f, 0.30f};
    for (size_t idx = 0; idx != 17; ++idx)
    {
        float const z = -46.0f + 4.5f * static_cast<float>(idx);
        for (float const x : {-6.9f, 6.9f})
        {
            b.post({x, z}, 0.4f, {pit, floor + 7.7f}, columnColor, kMarble);
            b.box(
                {x - 0.5f, x + 0.5f},
                {floor + 7.7f, floor + 8.0f},
                {z - 0.5f, z + 0.5f},
                columnColor,
                kMarble);
        }
        // Velvet banners in every other bay (not over the way out, east at the end).
        bool const exit = z > 15.0f;
        if (idx % 2 == 1 and idx != 16)
            for (float const x : {-6.9f, 6.9f})
                if (x < 0.0f or not exit)
                    b.box(
                        {x - 0.04f, x + 0.04f},
                        {floor + 3.5f, floor + 7.6f},
                        {z + 0.8f, z + 3.7f},
                        idx % 4 == 1 ? red : blue,
                        kVelvet,
                        false);
    }
    for (float const x : {-6.9f, 6.9f})
        b.box(
            {x - 0.5f, x + 0.5f},
            {floor + 8.0f, floor + 8.8f},
            {-47.0f, 27.0f},
            columnColor,
            kMarble);
    for (size_t idx = 0; idx != 37; ++idx)
    {
        float const z = -46.0f + 2.0f * static_cast<float>(idx);
        b.box(
            {-7.4f, 7.4f},
            {floor + 8.8f, floor + 9.2f},
            {z - 0.2f, z + 0.2f},
            columnColor,
            kMarble);
    }

    // The mirror on the end wall, in a brass frame, facing back down the hall.
    CourseMirror &mirror = b.layout().mirror;
    mirror.halfSize = {2.0f, 3.0f};
    glm::vec3 const glass{0.0f, floor + 3.3f, 30.0f};
    mirror.center = b.world(glass);
    b.box(kWidth, {floor, floor + 8.8f}, {30.1f, 31.0f}, kMarbleColor, kMarble);
    for (float const side : {-1.0f, 1.0f})
    {
        float const x = side * (mirror.halfSize.x + 0.06f);
        b.box(
            {x - 0.06f, x + 0.06f},
            {glass.y - 3.12f, glass.y + 3.12f},
            {29.92f, 30.1f},
            kBrass,
            kPolishedMetal);
        float const y = glass.y + side * (mirror.halfSize.y + 0.06f);
        b.box({-2.12f, 2.12f}, {y - 0.06f, y + 0.06f}, {29.92f, 30.1f}, kBrass, kPolishedMetal);
    }
    return floor;
}

// Zone 3: steel steps up from the hall to a deck, beams to balance along over glowing molten
// metal, two copper and brass tiers to climb by their ledges, and a chrome shaft to wall jump up.
// Returns the height of the shaft's top.
float buildFoundry(Builder &b, float hall)
{
    b.setZone(kFoundry);
    float const deck = hall + 7.2f;
    for (size_t idx = 0; idx != 6; ++idx)
    {
        float const x = 9.5f + 3.5f * static_cast<float>(idx);
        b.column(
            {x, x + 2.5f},
            {21.75f, 25.75f},
            hall + 1.2f * static_cast<float>(idx + 1),
            kIron,
            kSteel);
    }
    b.column({30.0f, 40.0f}, {17.0f, 29.0f}, deck, kDarkIron, kDeck);
    b.checkpoint({35.0f, 23.0f}, {3.0f, 3.0f}, deck, "Reflecting hall");

    // Beams half a metre wide, each a sidestep across and a little higher, on thin supports.
    struct Beam
    {
        float x;
        float z;
        float top;
    };
    std::array<Beam, 3> const beams{
        {{35.0f, 29.0f, deck}, {36.2f, 42.0f, deck + 0.6f}, {35.0f, 55.0f, deck + 1.2f}}};
    for (Beam const &beam : beams)
    {
        b.box(
            {beam.x - 0.25f, beam.x + 0.25f},
            {beam.top - 0.6f, beam.top},
            {beam.z, beam.z + 10.0f},
            kIron,
            kSteel);
        b.pillar({beam.x, beam.z + 5.0f}, 0.2f, beam.top - 0.6f, kDarkIron, kSteel);
    }
    float const upper = deck + 1.2f;
    b.column({30.0f, 40.0f}, {68.0f, 76.0f}, upper, kDarkIron, kDeck);

    // Molten metal in channels on the ground far below the beams.
    for (size_t idx = 0; idx != 6; ++idx)
    {
        float const z = 30.0f + 6.0f * static_cast<float>(idx);
        float const g = b.ground(35.0f, z + 3.0f);
        b.box(
            {34.0f, 36.0f},
            {g - 0.4f, g + 0.15f},
            {z, z + 6.0f},
            kMolten,
            glow(kMoltenGlow),
            false);
        for (float const x : {33.4f, 36.0f})
            b.box({x, x + 0.6f}, {g - 0.4f, g + 0.35f}, {z, z + 6.0f}, kNight, kStone, false);
    }

    // Two tiers 4 m high each, clad in copper and brass, their ledges lit.
    b.column({30.0f, 40.0f}, {76.0f, 80.0f}, upper + 4.0f, kCopper, kPolishedMetal);
    b.stripsAlongX({30.0f, 40.0f}, {76.0f, 80.0f}, upper + 3.9f, -1, kLedgeColor, kGuideGlow);
    float const shaftFloor = upper + 8.0f;
    b.column({30.0f, 40.0f}, {80.0f, 84.0f}, shaftFloor, kBrass, kPolishedMetal);
    b.stripsAlongX({30.0f, 40.0f}, {80.0f, 84.0f}, shaftFloor - 0.1f, -1, kLedgeColor, kGuideGlow);

    // The shaft: wall jumps back and forth up to its end block.
    float const top = shaftFloor + 8.5f;
    b.column({32.15f, 37.85f}, {84.0f, 94.0f}, shaftFloor, kIron, kSteel);
    for (glm::vec2 const x : {glm::vec2{32.15f, 32.75f}, glm::vec2{37.25f, 37.85f}})
    {
        b.box(x, {shaftFloor, shaftFloor + 11.0f}, {84.0f, 94.0f}, kSilver, kChrome);
        for (float const y : {2.0f, 5.0f, 8.0f})
            b.stripsAlongZ(
                x, {84.0f, 94.0f}, shaftFloor + y, x[0] < 35.0f ? 1 : -1, kRunColor, kGuideGlow);
    }
    b.column({32.15f, 37.85f}, {94.0f, 100.0f}, top, kIron, kSteel);
    b.checkpoint({35.0f, 97.0f}, {2.5f, 2.5f}, top, "Foundry");

    // A lattice of girders over the deck and the beams: sharp shadows.
    float const lattice = deck + 8.0f;
    for (float const x : {30.5f, 35.0f, 39.5f})
        b.box({x - 0.2f, x + 0.2f}, {lattice, lattice + 0.4f}, {17.0f, 66.0f}, kDarkIron, kSteel);
    for (size_t idx = 0; idx != 17; ++idx)
    {
        float const z = 17.5f + 3.0f * static_cast<float>(idx);
        b.box(
            {30.0f, 40.0f},
            {lattice + 0.4f, lattice + 0.7f},
            {z - 0.15f, z + 0.15f},
            kDarkIron,
            kSteel);
    }
    for (glm::vec2 const corner :
         {glm::vec2{30.0f, 17.0f},
          glm::vec2{40.0f, 17.0f},
          glm::vec2{30.0f, 66.0f},
          glm::vec2{40.0f, 66.0f}})
        b.pillar(corner, 0.3f, lattice + 0.7f, kDarkIron, kSteel);

    // Copper tanks beside it, joined by a brass pipe.
    for (float const z : {25.0f, 60.0f})
        b.pillar({46.0f, z}, 2.5f, deck + 6.0f, kCopper, kPolishedMetal);
    b.cylinder({46.0f, deck + 4.5f, 42.5f}, 0.3f, 17.5f, kBrass, kPolishedMetal, false, kAlongZ);
    return top;
}

// A floating island: a slab of stone with a smaller, darker root under it.
void island(Builder &b, glm::vec2 center, float radius, float top)
{
    b.cylinder({center.x, top - 0.75f, center.y}, radius, 0.75f, kStoneColor, kStone);
    b.cylinder(
        {center.x, top - 2.5f, center.y}, radius * 0.6f, 1.0f, kStoneColor * 0.7f, kStone, false);
}

// Zone 4: islands rising towards the sunset, a double-jump gap and a wall-run chain between two
// standing slabs over the drop, to a landing under the clouds. Returns the landing's height.
float buildSkyStairs(Builder &b, float base)
{
    b.setZone(kSkyStairs);
    island(b, {35.0f, 107.0f}, 2.5f, base + 1.0f);
    island(b, {31.0f, 115.0f}, 2.5f, base + 2.0f);
    island(b, {24.0f, 121.0f}, 2.2f, base + 3.2f);
    island(b, {14.0f, 125.0f}, 2.5f, base + 6.0f); // too high for one jump
    float const start = base + 6.5f;
    island(b, {5.0f, 121.0f}, 2.5f, start);

    // Heading west from the last island's edge (x = 2.5): the arena's wall-run chain.
    constexpr float kEdge = 2.5f;
    glm::vec3 const slab{0.30f, 0.30f, 0.33f};
    b.box(
        {kEdge - 12.0f, kEdge + 4.0f},
        {start - 3.4f, start + 4.6f},
        {117.9f, 118.5f},
        slab,
        kStone);
    b.stripsAlongX(
        {kEdge - 12.0f, kEdge + 4.0f}, {117.9f, 118.5f}, start + 1.0f, 1, kRunColor, kGuideGlow);
    b.box(
        {kEdge - 26.0f, kEdge - 10.0f},
        {start - 1.9f, start + 7.1f},
        {123.5f, 124.1f},
        slab,
        kStone);
    b.stripsAlongX(
        {kEdge - 26.0f, kEdge - 10.0f}, {123.5f, 124.1f}, start + 3.0f, -1, kRunColor, kGuideGlow);
    float const landing = start - 1.4f;
    b.box(
        {kEdge - 36.0f, kEdge - 28.0f},
        {landing - 1.5f, landing},
        {118.5f, 123.5f},
        kStoneColor,
        kStone);
    b.cylinder(
        {kEdge - 32.0f, landing - 3.0f, 121.0f}, 2.0f, 1.5f, kStoneColor * 0.7f, kStone, false);
    b.checkpoint({kEdge - 32.0f, 121.0f}, {2.5f, 2.0f}, landing, "Sky stairs", 50.0f, 0.0f);

    return landing;
}

// One stage of the cloud tower: a shaft 4.5 m wide (the arena's) to wall jump up, heading along z
// in `direction`, with a block 8.5 m above its floor at the far end. The floor and block
// are slabs: the stages stack, each above the last but one.
void towerStage(Builder &b, float lane, float floor, float direction)
{
    glm::vec2 const shaft{108.5f, 118.5f}; // every stage's; they alternate lanes
    glm::vec2 const end = direction < 0.0f ? glm::vec2{102.5f, 108.5f} : glm::vec2{118.5f, 124.5f};
    glm::vec2 const x{lane - 2.85f, lane + 2.85f};
    b.box(x, {floor - 1.5f, floor}, shaft, kStoneColor, kStone);
    for (glm::vec2 const wall : {glm::vec2{x[0], x[0] + 0.6f}, glm::vec2{x[1] - 0.6f, x[1]}})
    {
        b.box(wall, {floor, floor + 11.0f}, shaft, kStoneColor, kStone);
        for (float const y : {2.0f, 5.0f, 8.0f})
            b.stripsAlongZ(wall, shaft, floor + y, wall[0] < lane ? 1 : -1, kRunColor, kGuideGlow);
    }
    // The block spans both lanes, so the next stage starts from it.
    b.box({-38.35f, -26.65f}, {floor + 7.0f, floor + 8.5f}, end, kStoneColor, kStone);
}

// Zone 4, continued: a tower of four stacked shafts from the sky stairs' landing up through the
// cloud layer, a bridge across its top and an island to the summit, above the clouds. Returns
// the summit's height.
float buildCloudTower(Builder &b, float landing)
{
    constexpr float kLaneA = -29.5f; // over the landing, heading north to south
    constexpr float kLaneB = -35.5f; // beside it, heading back
    constexpr float kStage = 8.5f;
    towerStage(b, kLaneA, landing, -1.0f);
    towerStage(b, kLaneB, landing + kStage, 1.0f);
    towerStage(b, kLaneA, landing + 2.0f * kStage, -1.0f);
    towerStage(b, kLaneB, landing + 3.0f * kStage, 1.0f);
    float const top = landing + 4.0f * kStage;
    b.checkpoint({-32.5f, 121.5f}, {2.5f, 2.0f}, top, "Cloud tower", kDuskPadGlow, 0.0f);
    // A bridge over the third stage's shaft, south to the island.
    b.box(
        {kLaneA - 2.85f, kLaneA + 2.85f}, {top - 1.5f, top}, {102.5f, 118.5f}, kStoneColor, kStone);
    island(b, {kLaneA, 96.5f}, 2.0f, top + 0.5f);
    return top + 1.0f;
}

// Zone 5: a dark platform at dusk above the clouds, edged in neon. A wall-run chain between glowing
// walls, a landing, and a long neon-lit slide down to the finish arch, looking out over the lake.
void buildSummit(Builder &b, float top)
{
    b.setZone(kSummit);
    constexpr glm::vec2 kX{-50.0f, -28.0f};
    constexpr glm::vec2 kZ{70.0f, 90.0f};
    b.box(kX, {top - 2.0f, top}, kZ, kNight, kNeonBody);
    b.stripsAlongX(kX, kZ, top - 0.2f, 0, kRunColor, kNeonGlow);
    b.stripsAlongZ(kX, kZ, top - 0.2f, 0, kPink, kNeonGlow);
    b.checkpoint({-39.0f, 86.0f}, {3.0f, 2.5f}, top, "Neon summit", kDuskPadGlow, 0.0f);

    // A sign on the west edge: two glowing frames, one inside the other.
    for (size_t frame = 0; frame != 2; ++frame)
    {
        float const inset = 0.6f * static_cast<float>(frame);
        glm::vec3 const color = frame == 0 ? kPink : kRunColor;
        glm::vec2 const y{top + 2.0f + inset, top + 6.0f - inset};
        glm::vec2 const z{74.0f + inset, 86.0f - inset};
        glm::vec2 const x{-49.9f, -49.8f};
        b.box(x, {y[0], y[0] + 0.1f}, z, color, glow(kNeonGlow), false);
        b.box(x, {y[1] - 0.1f, y[1]}, z, color, glow(kNeonGlow), false);
        b.box(x, y, {z[0], z[0] + 0.1f}, color, glow(kNeonGlow), false);
        b.box(x, y, {z[1] - 0.1f, z[1]}, color, glow(kNeonGlow), false);
    }
    b.box({-50.0f, -49.9f}, {top, top + 6.5f}, {73.5f, 86.5f}, kNight, kNeonBody, false);

    // Pylons on the corners, banded in light.
    for (glm::vec2 const corner :
         {glm::vec2{-49.5f, 70.5f}, glm::vec2{-28.5f, 70.5f}, glm::vec2{-28.5f, 89.5f}})
    {
        b.box(
            {corner.x - 0.15f, corner.x + 0.15f},
            {top, top + 6.0f},
            {corner.y - 0.15f, corner.y + 0.15f},
            kNight,
            kNeonBody);
        for (size_t band = 0; band != 5; ++band)
        {
            float const y = top + 1.0f + static_cast<float>(band);
            b.box(
                {corner.x - 0.17f, corner.x + 0.17f},
                {y, y + 0.15f},
                {corner.y - 0.17f, corner.y + 0.17f},
                band % 2 == 0 ? kPink : kRunColor,
                glow(kNeonGlow),
                false);
        }
    }

    // Heading south from the platform's edge (z = 70): the arena's wall-run chain again.
    constexpr float kEdge = 70.0f;
    b.box(
        {-42.1f, -41.5f},
        {top - 3.4f, top + 4.6f},
        {kEdge - 12.0f, kEdge + 4.0f},
        kNight,
        kNeonBody);
    for (float const y : {1.4f, 2.8f})
        b.stripsAlongZ(
            {-42.1f, -41.5f}, {kEdge - 12.0f, kEdge + 4.0f}, top + y, 1, kPink, kNeonGlow);
    b.box(
        {-36.5f, -35.9f},
        {top - 1.9f, top + 7.1f},
        {kEdge - 26.0f, kEdge - 10.0f},
        kNight,
        kNeonBody);
    for (float const y : {3.0f, 4.4f})
        b.stripsAlongZ(
            {-36.5f, -35.9f}, {kEdge - 26.0f, kEdge - 10.0f}, top + y, -1, kRunColor, kNeonGlow);
    float const landing = top - 1.4f;
    glm::vec2 const landingZ{kEdge - 36.0f, kEdge - 28.0f};
    b.box({-41.5f, -36.5f}, {landing - 2.0f, landing}, landingZ, kNight, kNeonBody);
    b.stripsAlongZ({-41.5f, -36.5f}, landingZ, landing - 0.2f, 0, kLime, kNeonGlow);

    // The slide: 5 m down at 15 degrees, lit along both edges, ending just above the clouds.
    constexpr float kDrop = 5.0f;
    constexpr float kThickness = 0.5f;
    float const pitch = glm::radians(15.0f);
    float const run = kDrop / std::tan(pitch);
    glm::vec3 const high{-39.0f, landing, landingZ[0]};
    glm::vec3 const low{-39.0f, landing - kDrop, landingZ[0] - run};
    glm::vec3 const normal{0.0f, std::cos(pitch), -std::sin(pitch)};
    glm::quat const tilt = glm::angleAxis(-pitch, glm::vec3(1.0f, 0.0f, 0.0f));
    float const length = glm::length(high - low) + 1.0f;
    glm::vec3 const middle = 0.5f * (high + low);
    b.rotatedBox(
        middle - normal * kThickness, {2.5f, kThickness, 0.5f * length}, tilt, kNight, kNeonBody);
    for (float const x : {-2.35f, 2.35f})
        b.rotatedBox(
            middle + normal * 0.02f + glm::vec3(x, 0.0f, 0.0f),
            {0.06f, 0.03f, 0.5f * length},
            tilt,
            kLime,
            glow(kNeonGlow),
            false);

    // The finish: a run-out under a golden arch.
    float const finish = low.y;
    glm::vec2 const finishZ{low.z - 24.0f, low.z + 0.5f};
    b.box({-42.0f, -36.0f}, {finish - 2.0f, finish}, finishZ, kNight, kNeonBody);
    float const arch = finishZ[0] + 6.0f;
    for (float const side : {-1.0f, 1.0f})
    {
        float const x = -39.0f + 3.0f * side;
        glm::vec2 const post{x - 0.3f, x + 0.3f};
        b.box(post, {finish, finish + 4.5f}, {arch - 0.3f, arch + 0.3f}, kGold, kPolishedMetal);
        float const inner = x - 0.3f * side; // the face towards the middle
        glm::vec2 const strip =
            side < 0.0f ? glm::vec2{inner, inner + 0.04f} : glm::vec2{inner - 0.04f, inner};
        b.box(
            strip,
            {finish + 0.3f, finish + 4.2f},
            {arch - 0.1f, arch + 0.1f},
            kLedgeColor,
            glow(kNeonGlow),
            false);
    }
    b.box(
        {-42.3f, -35.7f},
        {finish + 4.5f, finish + 5.1f},
        {arch - 0.3f, arch + 0.3f},
        kGold,
        kPolishedMetal);
    b.box(
        {-41.7f, -36.3f},
        {finish + 4.46f, finish + 4.5f},
        {arch - 0.1f, arch + 0.1f},
        kLedgeColor,
        glow(kNeonGlow),
        false);
    b.checkpoint({-39.0f, arch}, {3.0f, 3.0f}, finish, "Finish", kDuskPadGlow);
}

} // namespace

CourseLayout cloudbreakCourse(Terrain const &terrain)
{
    Builder b(terrain);
    buildLakeshore(b, terrain);
    float const hall = buildHall(b);
    float const foundry = buildFoundry(b, hall);
    float const landing = buildSkyStairs(b, foundry);
    float const summit = buildCloudTower(b, landing);
    buildSummit(b, summit);

    CourseLayout &layout = b.layout();
    layout.zones = kZones;
    // Afternoon at the lake, then lower at every checkpoint, to a sunset just above the horizon at
    // the summit (below it, the clouds would go dark), ahead and to the left.
    layout.sunAzimuth = 210.0f;
    layout.sunElevations = {38.0f, 32.0f, 24.0f, 15.0f, 8.0f, 4.0f, 1.5f, 0.5f};
    // A sea of clouds from just above the sky stairs' landing to below the tower's top: a
    // miniature of the full-size sky (1800 m thick), climbed through and then seen from above.
    constexpr float kCloudThickness = 24.0f;
    layout.clouds = {
        .altitude = landing + 3.0f,
        .thickness = kCloudThickness,
        .scale = kCloudThickness / 1800.0f,
        .coverage = 0.8f,
        .density = 0.25f};
    layout.groundIsOutFrom = 2; // past the hall, the course is high above the ground
    return std::move(layout);
}

} // namespace grphx

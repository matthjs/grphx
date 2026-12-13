#include "world/golden_hour_course.hpp"

#include "world/course_builder.hpp"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

namespace grphx
{

namespace
{

// The sanctuary's stones: photoscanned texture sets (tools/fetch_assets.py), each tinted towards
// one warm limestone so the ruin reads as one building.
constexpr PieceTexture kColumnStone{"sandstone_cracks", 1.6f};
constexpr PieceTexture kBlockStone{"large_sandstone_blocks", 3.0f};
constexpr PieceTexture kWeathered{"mossy_sandstone", 2.0f};
constexpr PieceTexture kPaving{"monastery_stone_floor", 2.5f};
constexpr PieceTexture kFloorSlabs{"marble_01", 3.0f};
constexpr PieceTexture kMosaic{"old_mosaic_floor", 3.0f};
constexpr PieceTexture kRubble{"rabdentse_ruins_wall", 2.5f};

glm::vec3 const kLimestone{0.72f, 0.78f, 0.88f};
glm::vec3 const kWarmGrey{1.00f, 0.95f, 0.88f};
glm::vec3 const kWhite{1.0f};
Material const kStone{.roughness = 0.8f};

constexpr float kColumnRadius = 0.55f;
constexpr float kColumnHeight = 6.4f;
constexpr float kQuarter = glm::half_pi<float>();

// A repeatable pseudo-random number in [0, 1) for `seed` (ruin heights, tilts, scatter).
float random(float seed)
{
    float const value = std::sin(seed * 12.9898f + 4.1414f) * 43758.5453f;
    return value - std::floor(value);
}

glm::quat tilt(float yaw, float pitch, float roll)
{
    return {glm::vec3(pitch, yaw, roll)};
}

// From the lake's middle along z (`direction` -1 or 1) to the first ground above the water.
float shoreZ(CourseBuilder const &b, glm::vec2 lake, float water, float direction)
{
    for (size_t step = 0; step != 200; ++step)
    {
        float const z = lake.y + direction * static_cast<float>(step);
        if (b.ground(lake.x, z) > water + 0.3f)
            return z;
    }
    return lake.y + direction * 200.0f;
}

// A column on its plinth, standing on `floor`, broken off at `height` (a full column keeps its
// capital). Returns the top it leaves to stand on.
float column(CourseBuilder &b, glm::vec2 xz, float floor, float height)
{
    b.setChamfer(0.04f);
    b.setTexture(kWeathered);
    b.box(
        {xz.x - 0.75f, xz.x + 0.75f},
        {floor - 0.2f, floor + 0.3f},
        {xz.y - 0.75f, xz.y + 0.75f},
        kWarmGrey,
        kStone);
    b.setTexture(kColumnStone);
    bool const whole = height >= kColumnHeight;
    float const shaft = std::min(height, kColumnHeight);
    float const top = kColumnRadius - 0.1f * shaft / kColumnHeight;
    b.flutedColumn({xz.x, floor + 0.3f, xz.y}, kColumnRadius, top, shaft, kLimestone, kStone);
    if (not whole)
        return floor + 0.3f + shaft;
    // The capital: a flared echinus under a square abacus.
    float const neck = floor + 0.3f + shaft;
    b.cylinder({xz.x, neck + 0.12f, xz.y}, 0.62f, 0.12f, kLimestone, kStone);
    b.setTexture(kWeathered);
    b.box(
        {xz.x - 0.8f, xz.x + 0.8f},
        {neck + 0.24f, neck + 0.5f},
        {xz.y - 0.8f, xz.y + 0.8f},
        kWarmGrey,
        kStone);
    return neck + 0.5f;
}

// A column drum lying on its side, its axis turned `yaw` from x, resting on `floor`.
void fallenDrum(CourseBuilder &b, glm::vec3 center, float length, float yaw, float floor)
{
    b.setTexture(kColumnStone);
    glm::quat const lying = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f)) *
        glm::angleAxis(-kQuarter, glm::vec3(0.0f, 0.0f, 1.0f));
    glm::vec3 const axis = lying * glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 const base =
        glm::vec3(center.x, floor + kColumnRadius * 0.92f, center.z) - axis * (0.5f * length);
    b.flutedColumn(base, kColumnRadius, kColumnRadius * 0.95f, length, kLimestone, kStone, lying);
}

// The processional way from the spawn to the lake: worn paving between rows of broken columns.
void buildProcessional(CourseBuilder &b, float x, glm::vec2 z)
{
    b.setTexture(kPaving);
    b.setChamfer(0.05f);
    auto const slabs = static_cast<size_t>((z[1] - z[0]) / 2.0f);
    for (size_t slab = 0; slab != slabs; ++slab)
        for (float const side : {-1.0f, 1.0f})
        {
            float const at = z[0] + 2.0f * static_cast<float>(slab);
            float const seed = at * 3.1f + side;
            if (random(seed) < 0.12f) // a missing slab, ground in its place
                continue;
            float const cx = x + side * 1.0f;
            float const ground = b.ground(cx, at + 1.0f);
            glm::quat const settled =
                tilt(0.0f, (random(seed + 1) - 0.5f) * 0.06f, (random(seed + 2) - 0.5f) * 0.06f);
            b.rotatedBox(
                {cx, ground + 0.02f, at + 1.0f}, {0.97f, 0.18f, 0.97f}, settled, kWhite, kStone);
        }
    auto const pairs = static_cast<size_t>((z[1] - z[0] - 2.0f) / 4.5f) + 1;
    for (size_t pair = 0; pair != pairs; ++pair)
        for (float const side : {-1.0f, 1.0f})
        {
            float const at = z[0] + 1.0f + 4.5f * static_cast<float>(pair);
            float const seed = at * 1.7f + side * 5.0f;
            glm::vec2 const xz{x + side * 3.6f, at};
            float const height =
                random(seed) < 0.3f ? kColumnHeight : 0.6f + 2.6f * random(seed + 3);
            column(b, xz, b.ground(xz.x, xz.y), height);
        }
}

// The ruined bridge over the lake from the south shore at z[0] to the north one at z[1]: its
// piers stand out of the water a jump apart, with a fallen column to run along in the middle.
void buildBridge(CourseBuilder &b, float water, float x, glm::vec2 z)
{
    // The jetty: a platform of big blocks from the south shore.
    b.setTexture(kBlockStone);
    b.setChamfer(0.08f);
    float const deck = water + 0.8f;
    b.box(
        {x - 1.6f, x + 1.6f},
        {b.ground(x, z[0]) - 1.5f, deck},
        {z[0] - 4.0f, z[0] + 3.0f},
        kWarmGrey,
        kStone);
    float const span = z[1] - z[0] - 3.0f;
    constexpr size_t kPiers = 7;
    float const gap = span / static_cast<float>(kPiers + 1);
    for (size_t idx = 1; idx <= kPiers; ++idx)
    {
        float const at = z[0] + 3.0f + gap * static_cast<float>(idx);
        float const seed = static_cast<float>(idx) * 7.3f;
        float const weave = (random(seed) - 0.5f) * 2.4f;
        float const top = deck + 0.2f * static_cast<float>(idx % 3) + 0.4f * random(seed + 1);
        float const bed = b.ground(x + weave, at) - 1.0f;
        float const half = idx == 4 ? 1.0f : 1.15f;
        b.setTexture(idx % 2 == 0 ? kWeathered : kBlockStone);
        glm::quat const settled = tilt(
            random(seed + 2) * 0.5f,
            (random(seed + 3) - 0.5f) * 0.07f,
            (random(seed + 4) - 0.5f) * 0.07f);
        b.rotatedBox(
            {x + weave, 0.5f * (bed + top), at},
            {half, 0.5f * (top - bed), half},
            settled,
            kWarmGrey,
            kStone);
        if (idx == 3) // a column fallen from pier 3 towards pier 5, half in the water
            fallenDrum(
                b,
                {x + 0.2f, 0.0f, at + gap},
                2.0f * gap - 0.6f,
                kQuarter,
                top - 0.3f - kColumnRadius * 0.92f);
    }
    // Drums the bridge shed, scattered in the shallows.
    for (size_t idx = 0; idx != 6; ++idx)
    {
        float const seed = 31.0f + static_cast<float>(idx);
        float const side = idx % 2 == 0 ? -1.0f : 1.0f;
        glm::vec2 const xz{
            x + side * (4.0f + 5.0f * random(seed)),
            z[0] + span * (0.1f + 0.8f * random(seed + 1))};
        fallenDrum(
            b,
            {xz.x, 0.0f, xz.y},
            1.2f + random(seed + 2),
            random(seed + 3) * 3.0f,
            b.ground(xz.x, xz.y) - 0.3f);
    }
}

// The monumental stair from the north shore up to the temple, collapsed in two places: there the
// route jumps over column stumps beside it.
void buildStair(CourseBuilder &b, glm::vec2 z)
{
    constexpr float kRun = 0.9f;
    auto const steps = static_cast<size_t>(std::ceil((z[1] - z[0]) / kRun));
    for (size_t step = 0; step != steps; ++step)
    {
        float const at = z[0] + kRun * static_cast<float>(step);
        float const ground = b.ground(0.0f, at + kRun);
        bool const collapsed = (step >= 8 and step < 11) or (step >= 20 and step < 22);
        b.setChamfer(0.04f);
        if (collapsed) // rubble where the steps were; the stumps stand either side
        {
            b.setTexture(kRubble);
            b.rotatedBox(
                {random(at) * 2.0f - 1.0f, ground - 0.5f, at + 0.5f * kRun},
                {1.2f, 0.5f, 0.6f},
                tilt(random(at + 1), 0.1f, 0.15f),
                kWarmGrey,
                kStone);
            continue;
        }
        b.setTexture(kPaving);
        b.box(
            {-3.0f, 3.0f},
            {b.ground(0.0f, at) - 1.0f, ground + 0.15f},
            {at, at + kRun},
            kWhite,
            kStone);
    }
    // Retaining walls either side, in rough rubble, stepping up with the slope.
    b.setTexture(kRubble);
    b.setChamfer(0.1f);
    auto const sections = static_cast<size_t>(std::ceil((z[1] - z[0]) / 3.0f));
    for (size_t section = 0; section != sections; ++section)
        for (float const side : {-1.0f, 1.0f})
        {
            float const at = z[0] + 3.0f * static_cast<float>(section);
            float const ground = b.highestGround({side * 3.0f, side * 4.4f}, {at, at + 3.0f});
            float const top = ground + 0.9f + 0.6f * random(at + side);
            float const x = side * 3.7f;
            b.box({x - 0.7f, x + 0.7f}, {ground - 2.0f, top}, {at, at + 3.0f}, kWarmGrey, kStone);
        }
    // Column stumps to cross the collapsed flights on.
    for (float const at : {z[0] + 8.0f * kRun, z[0] + 9.5f * kRun, z[0] + 20.5f * kRun})
        for (float const side : {-1.0f, 1.0f})
        {
            glm::vec2 const xz{side * 1.6f, at + (side > 0.0f ? 0.6f : 0.0f)};
            float const ground = b.ground(xz.x, xz.y);
            float const stair = b.ground(0.0f, at - kRun) + 0.15f;
            column(b, xz, ground, std::max(stair - ground + 0.1f, 0.5f));
        }
}

// The inner hall's walls, laid in courses of 0.6 m from `floor`, each shorter than the one below
// where the wall fell.
void ruinedWall(CourseBuilder &b, glm::vec2 x, glm::vec2 z, float floor, float seed)
{
    float const height = 1.2f + 3.6f * random(seed);
    bool const alongX = x[1] - x[0] > z[1] - z[0];
    auto const courses = static_cast<size_t>(std::ceil(height / 0.6f));
    for (size_t idx = 0; idx != courses; ++idx)
    {
        float const course = 0.6f * static_cast<float>(idx);
        float const shrink = 0.6f * course * random(seed + course);
        glm::vec2 const cx = alongX ? glm::vec2(x[0] + shrink, x[1] - 0.3f * shrink) : x;
        glm::vec2 const cz = alongX ? z : glm::vec2(z[0] + shrink, z[1] - 0.3f * shrink);
        b.box(cx, {floor + course, floor + course + 0.6f}, cz, kWarmGrey, kStone);
    }
}

constexpr float kTempleWidth = 15.0f; // along x
constexpr float kTempleDepth = 27.0f; // along z

// The temple's ring of columns on `floor` around (0, `center`): 6 across, 11 along. The front
// row stands whole, and so do the east side's first bays; the rest is broken. Returns the
// capitals' top.
float buildColonnade(CourseBuilder &b, float center, float floor)
{
    constexpr size_t kAcross = 6;
    constexpr size_t kAlong = 11;
    float const dx = (kTempleWidth - 1.6f) / static_cast<float>(kAcross - 1);
    float const dz = (kTempleDepth - 1.6f) / static_cast<float>(kAlong - 1);
    float capitals = floor;
    for (size_t across = 0; across != kAcross; ++across)
        for (size_t along = 0; along != kAlong; ++along)
        {
            if (across != 0 and across != kAcross - 1 and along != 0 and along != kAlong - 1)
                continue;
            glm::vec2 const xz{
                -0.5f * (kTempleWidth - 1.6f) + dx * static_cast<float>(across),
                center - 0.5f * (kTempleDepth - 1.6f) + dz * static_cast<float>(along)};
            auto const seed = static_cast<float>(across * 17 + along * 5);
            bool const front = along == 0;
            bool const standing =
                front or (across == kAcross - 1 and along < 4) or random(seed) < 0.25f;
            if (not standing and random(seed + 2) < 0.15f) // gone: its drums lie beside
            {
                float const x = xz.x + (xz.x < 0.0f ? -3.5f : 3.5f);
                fallenDrum(b, {x, 0.0f, xz.y}, 1.6f, random(seed + 3) * 3.0f, b.ground(x, xz.y));
                continue;
            }
            float const height = standing ? kColumnHeight : 0.8f + 4.0f * random(seed + 1);
            capitals = std::max(capitals, column(b, xz, floor, height));
        }
    return capitals;
}

// The temple on the hilltop around (0, `center`): a stepped platform, the ring of columns (the
// front still carries its beams), and the ruined walls of the inner hall with its mosaic floor.
// Returns the top of the beams.
float buildTemple(CourseBuilder &b, float center, float hilltop)
{
    constexpr float kStep = 0.42f;
    b.setChamfer(0.05f);
    b.setTexture(kBlockStone);
    for (size_t idx = 0; idx != 3; ++idx)
    {
        float const out = 1.6f - 0.8f * static_cast<float>(idx);
        b.box(
            {-0.5f * kTempleWidth - out, 0.5f * kTempleWidth + out},
            {hilltop - 2.0f, hilltop + kStep * static_cast<float>(idx + 1)},
            {center - 0.5f * kTempleDepth - out, center + 0.5f * kTempleDepth + out},
            kWarmGrey,
            kStone);
    }
    float const floor = hilltop + 3.0f * kStep;
    b.setTexture(kFloorSlabs);
    b.box(
        {-0.5f * kTempleWidth, 0.5f * kTempleWidth},
        {floor - 0.1f, floor + 0.02f},
        {center - 0.5f * kTempleDepth, center + 0.5f * kTempleDepth},
        kWhite,
        kStone);
    float const beam = buildColonnade(b, center, floor);

    // The beams (architrave and frieze) on the front row and along the east side's first bays.
    b.setTexture(kWeathered);
    b.setChamfer(0.06f);
    float const front = center - 0.5f * (kTempleDepth - 1.6f);
    float const east = 0.5f * (kTempleWidth - 1.6f);
    float const bay = (kTempleDepth - 1.6f) / 10.0f;
    b.box(
        {-0.5f * kTempleWidth + 0.1f, 0.5f * kTempleWidth - 0.1f},
        {beam, beam + 0.9f},
        {front - 0.8f, front + 0.8f},
        kWarmGrey,
        kStone);
    b.box(
        {east - 0.8f, east + 0.8f},
        {beam, beam + 0.9f},
        {front + 0.8f, front + 3.0f * bay},
        kWarmGrey,
        kStone);
    b.setTexture(kBlockStone);
    b.box(
        {-0.5f * kTempleWidth - 0.2f, 0.5f * kTempleWidth + 0.2f},
        {beam + 0.9f, beam + 1.25f},
        {front - 1.0f, front + 1.0f},
        kWarmGrey,
        kStone);
    // A broken beam fallen across the floor.
    b.setTexture(kWeathered);
    b.rotatedBox(
        {-3.2f, floor + 0.9f, center + 4.0f},
        {0.8f, 0.45f, 2.6f},
        tilt(0.35f, 0.32f, 0.05f),
        kWarmGrey,
        kStone);

    // The inner hall: walls of big blocks, ruined to different heights, a door to the south.
    b.setTexture(kBlockStone);
    b.setChamfer(0.03f);
    constexpr float kHallX = 4.0f;
    float const hallSouth = center - 7.0f;
    float const hallNorth = center + 9.5f;
    ruinedWall(b, {-kHallX, -kHallX + 0.7f}, {hallSouth, hallNorth}, floor, 1.0f);
    ruinedWall(b, {kHallX - 0.7f, kHallX}, {hallSouth, center + 1.0f}, floor, 2.0f);
    ruinedWall(b, {kHallX - 0.7f, kHallX}, {center + 3.5f, hallNorth}, floor, 3.0f);
    ruinedWall(b, {-kHallX, kHallX}, {hallNorth - 0.7f, hallNorth}, floor, 4.0f);
    ruinedWall(b, {-kHallX, -1.3f}, {hallSouth, hallSouth + 0.7f}, floor, 5.0f);
    ruinedWall(b, {1.3f, kHallX}, {hallSouth, hallSouth + 0.7f}, floor, 6.0f);
    b.setTexture(kMosaic);
    b.setChamfer(0.0f);
    b.box(
        {-kHallX + 0.7f, kHallX - 0.7f},
        {floor, floor + 0.04f},
        {hallSouth + 0.7f, hallNorth - 0.7f},
        kWhite,
        kStone);

    // The altar and the statues' plinths.
    b.setTexture(kFloorSlabs);
    b.setChamfer(0.04f);
    b.box(
        {-1.2f, 1.2f}, {floor, floor + 1.0f}, {hallNorth - 3.2f, hallNorth - 1.8f}, kWhite, kStone);
    for (float const side : {-1.0f, 1.0f})
        b.box(
            {side * 5.8f - 0.5f, side * 5.8f + 0.5f},
            {floor, floor + 1.1f},
            {front + 2.5f, front + 3.5f},
            kWhite,
            kStone);
    b.model("marble_bust_01", {0.0f, floor + 1.0f, hallNorth - 2.5f}, glm::pi<float>(), 2.6f);
    b.model("horse_statue_01", {-5.8f, floor + 1.1f, front + 3.0f}, 0.6f, 6.0f);
    b.model("lion_head", {5.8f, floor + 1.1f, front + 3.0f}, -0.5f, 2.4f);
    b.model("antique_ceramic_vase_01", {-1.0f, floor + 1.0f, hallNorth - 2.4f}, 0.0f, 1.4f, false);
    b.model("antique_ceramic_vase_01", {2.6f, floor + 0.02f, hallSouth + 1.6f}, 1.0f, 2.2f, false);
    return beam + 1.25f;
}

// Trees framing the views: jacarandas in flower over the temple and the start, smaller trees
// around the hill and the lake.
void buildTrees(CourseBuilder &b, glm::vec2 lake, float south)
{
    auto const plant = [&](char const *name, glm::vec2 xz, float yaw, float scale)
    { b.model(name, {xz.x, b.ground(xz.x, xz.y) - 0.05f, xz.y}, yaw, scale, false); };
    plant("jacaranda_tree", {13.0f, 12.0f}, 0.6f, 0.72f);
    plant("jacaranda_tree", {lake.x - 14.0f, south - 10.0f}, 2.2f, 0.55f);
    struct Tree
    {
        glm::vec2 xz;
        float     scale;
    };
    constexpr std::array<Tree, 9> kTrees{{
        {{-15.0f, 6.0f}, 2.8f},
        {{-12.0f, -16.0f}, 2.4f},
        {{14.0f, -18.0f}, 2.6f},
        {{18.0f, -2.0f}, 3.0f},
        {{-18.0f, 20.0f}, 2.7f},
        {{9.0f, 26.0f}, 2.5f},
        {{24.0f, -40.0f}, 2.9f},
        {{-22.0f, -44.0f}, 2.6f},
        {{10.0f, -128.0f}, 2.7f},
    }};
    for (size_t idx = 0; idx != kTrees.size(); ++idx)
        plant("island_tree_02", kTrees[idx].xz, static_cast<float>(idx) * 1.9f, kTrees[idx].scale);
}

// One plant of a set: the asset file holds several variants side by side, one node each.
struct PlantVariant
{
    char const *file;
    char const *node; // "": the file holds just this one
    float       scale;
};

constexpr std::array<PlantVariant, 13> kShrubs{{
    {"shrub_02", "shrub_02_a", 1.0f},
    {"shrub_02", "shrub_02_b", 1.0f},
    {"shrub_02", "shrub_02_c", 1.0f},
    {"shrub_02", "shrub_02_d", 1.0f},
    {"shrub_04", "", 1.3f},
    {"fern_02", "fern_02_a", 1.8f},
    {"fern_02", "fern_02_b", 1.8f},
    {"fern_02", "fern_02_c", 1.8f},
    {"fern_02", "fern_02_d", 1.8f},
    {"shrub_03", "shrub_03_a", 4.0f},
    {"shrub_03", "shrub_03_b", 4.0f},
    {"shrub_03", "shrub_03_c", 4.0f},
    {"shrub_03", "shrub_03_d", 4.0f},
}};

constexpr std::array<PlantVariant, 12> kWeeds{{
    {"weed_plant_02", "weed_plant_02_a_LOD0", 4.0f},
    {"weed_plant_02", "weed_plant_02_b_LOD0", 4.0f},
    {"weed_plant_02", "weed_plant_02_c_LOD0", 4.0f},
    {"dandelion_01", "dandelion_01_a_LOD0", 3.0f},
    {"dandelion_01", "dandelion_01_b_LOD0", 3.0f},
    {"dandelion_01", "dandelion_01_c_LOD0", 3.0f},
    {"nettle_plant", "nettle_plant_tall_a_LOD0", 4.0f},
    {"nettle_plant", "nettle_plant_tall_b_LOD0", 4.0f},
    {"nettle_plant", "nettle_plant_medium_a_LOD0", 4.0f},
    {"periwinkle_plant", "periwinkle_plant_01_LOD0", 3.0f},
    {"periwinkle_plant", "periwinkle_plant_02_LOD0", 3.0f},
    {"periwinkle_plant", "periwinkle_plant_03_LOD0", 3.0f},
}};

void plantVariant(CourseBuilder &b, PlantVariant const &plant, glm::vec2 xz, float yaw, float size)
{
    glm::vec3 const position{xz.x, b.ground(xz.x, xz.y) - 0.05f, xz.y};
    b.modelPart(plant.file, plant.node, position, yaw, plant.scale * size, false);
}

// Shrubs and ferns at the ruins' feet and along the shores, weeds in the cracks of the paving.
void buildUndergrowth(CourseBuilder &b, glm::vec2 lake, float south, float north)
{
    for (size_t idx = 0; idx != 70; ++idx)
    {
        float const seed = 100.0f + static_cast<float>(idx);
        float const pick = random(seed);
        glm::vec2 xz;
        if (pick < 0.35f) // beside the stair walls
            xz = {
                (random(seed + 1) < 0.5f ? -1.0f : 1.0f) * (4.8f + 2.0f * random(seed + 2)),
                north + 2.0f + (-10.0f - north) * random(seed + 3)};
        else if (pick < 0.65f) // around the temple platform
        {
            float const angle = glm::two_pi<float>() * random(seed + 1);
            float const out = 2.0f * random(seed + 2);
            xz = {std::cos(angle) * (10.5f + out), 4.0f + std::sin(angle) * (16.5f + out)};
        }
        else // the shores and the processional way
            xz = {
                lake.x + (random(seed + 1) - 0.5f) * 30.0f,
                random(seed + 2) < 0.5f ? south - 2.0f - 22.0f * random(seed + 3)
                                        : north + 1.0f + 4.0f * random(seed + 3)};
        if (std::abs(xz.x - lake.x) < 2.5f and xz.y < south) // keep the paving clear
            xz.x += 5.0f;
        PlantVariant const &shrub = kShrubs[static_cast<size_t>(random(seed + 6) * kShrubs.size())];
        plantVariant(b, shrub, xz, random(seed + 4) * 6.0f, 0.7f + 0.6f * random(seed + 5));
    }
    for (size_t idx = 0; idx != 60; ++idx)
    {
        float const seed = 300.0f + static_cast<float>(idx);
        glm::vec2 const xz = idx % 2 == 0
            ? glm::vec2(lake.x + (random(seed) - 0.5f) * 5.0f, south - 22.0f * random(seed + 1))
            : glm::vec2((random(seed) - 0.5f) * 7.0f, north + (-12.0f - north) * random(seed + 1));
        PlantVariant const &weed = kWeeds[static_cast<size_t>(random(seed + 4) * kWeeds.size())];
        plantVariant(b, weed, xz, random(seed + 2) * 6.0f, 0.8f + 0.6f * random(seed + 3));
    }
}

// Cliffs and big rocks around the lake.
void buildScenery(CourseBuilder &b, glm::vec2 lake)
{
    struct Rock
    {
        char const *name;
        glm::vec2   xz; // from the lake's middle
        float       yaw;
        float       scale;
    };
    constexpr std::array<Rock, 10> kRocks{{
        {"mountainside", {-48.0f, -6.0f}, 1.5f, 2.4f},
        {"rock_moss_set_01", {50.0f, 4.0f}, -1.7f, 2.2f},
        {"rock_face_01", {-38.0f, 24.0f}, 0.9f, 2.4f},
        {"rock_face_01", {40.0f, -26.0f}, -2.2f, 2.2f},
        {"rock_face_01", {-30.0f, -28.0f}, 2.0f, 1.6f},
        {"rock_moss_set_01", {24.0f, 32.0f}, 0.3f, 1.4f},
        {"coast_rocks_05", {16.0f, -36.0f}, 1.0f, 1.3f},
        {"rock_moss_set_02", {-22.0f, 35.0f}, 2.7f, 1.3f},
        {"namaqualand_boulder_02", {9.0f, -26.0f}, 0.4f, 1.6f},
        {"tree_stump_01", {-6.0f, -33.0f}, 0.9f, 1.4f},
    }};
    for (Rock const &rock : kRocks)
    {
        glm::vec2 const xz = lake + rock.xz;
        b.model(rock.name, {xz.x, b.ground(xz.x, xz.y) - 0.3f, xz.y}, rock.yaw, rock.scale);
    }
}

} // namespace

CourseLayout goldenHourCourse(Terrain const &terrain)
{
    CourseBuilder b(terrain);
    float const water = terrain.waterLevel();
    glm::vec3 const middle = b.world(glm::vec3(0.0f));
    glm::vec2 const lake = terrain.lakeCenter() - glm::vec2(middle.x, middle.z);
    float const south = shoreZ(b, lake, water, -1.0f);
    float const north = shoreZ(b, lake, water, 1.0f);
    float const hilltop = b.ground(0.0f, 0.0f);
    constexpr float kTempleCenter = 4.0f;
    float const platformFront = kTempleCenter - 0.5f * kTempleDepth - 1.6f;

    buildProcessional(b, lake.x, {south - 26.0f, south - 4.0f});
    buildBridge(b, water, lake.x, {south, north + 1.0f});
    buildStair(b, {north + 1.0f, platformFront - 0.5f});
    float const beams = buildTemple(b, kTempleCenter, hilltop);
    buildTrees(b, lake, south);
    buildUndergrowth(b, lake, south, north);
    buildScenery(b, lake);

    float const deck = water + 0.8f;
    float const floor = hilltop + 1.26f;
    float const front = kTempleCenter - 0.5f * (kTempleDepth - 1.6f);
    b.checkpointArea({lake.x, south}, {1.6f, 2.5f}, deck, "Jetty");
    b.checkpointArea({0.0f, north + 2.5f}, {3.0f, 1.5f}, b.ground(0.0f, north + 2.5f), "Shore");
    b.checkpointArea({0.0f, platformFront + 2.4f}, {7.0f, 1.0f}, floor, "Temple steps");
    b.checkpointArea({0.0f, kTempleCenter + 2.0f}, {3.0f, 4.0f}, floor, "Inner hall");
    b.checkpointArea({0.0f, front}, {7.0f, 0.9f}, beams, "Temple roof");

    CourseLayout &layout = b.layout();
    layout.zones = 1;
    layout.spawn = b.world({lake.x, b.ground(lake.x, south - 24.0f) + 0.4f, south - 24.0f});
    // Golden hour: the sun low in the west, raking across the columns, setting as the course goes
    // on.
    layout.sunAzimuth = 240.0f;
    layout.sunElevations = {13.0f, 10.0f, 8.0f, 6.0f, 4.0f, 2.5f};
    layout.groundTexture = "forrest_ground_01";
    layout.groundTile = 4.0f;
    layout.grass = false;
    layout.fogDensity = 0.00004f; // clear evening air: the temple shows across the lake
    // The whole route runs over the ground: it is never out of bounds.
    layout.groundIsOutFrom = layout.checkpoints.size() + 1;
    return std::move(layout);
}

} // namespace grphx

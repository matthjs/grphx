#include "level/builtin_props.hpp"

#include "core/log.hpp"
#include "world/mesh_builder.hpp"
#include "world/perlin_noise.hpp"

#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <random>
#include <string_view>

namespace grphx
{

namespace
{

glm::vec3 const kPorcelain(0.93f, 0.93f, 0.91f);
glm::vec3 const kTeaBlue(0.55f, 0.66f, 0.86f);
glm::vec3 const kRock(0.52f, 0.51f, 0.48f);

// Porcelain: a satin body under a smooth, clear glaze.
constexpr Material kGlazed{.roughness = 0.4f, .clearcoat = 1.0f, .clearcoatRoughness = 0.04f};
constexpr Material kStone{.roughness = 0.8f};
constexpr Material kPainted{.roughness = 0.5f};
constexpr Material kBrass{.roughness = 0.35f, .metallic = 1.0f};

constexpr std::string_view kRockPrefix = "meadow_rock_";
constexpr size_t kRockVariants = 6;
constexpr uint32_t kRockSeed = 1337;               // the seed the meadow's rocks were made with
constexpr glm::vec2 kMirrorHalfSize{0.84f, 1.19f}; // the meadow mirror's glass

JPH::ShapeRefC createShape(JPH::ShapeSettings const &settings)
{
    auto result = settings.Create();
    if (result.HasError())
        fatal(std::format("Failed to create physics shape: {}", result.GetError()));
    return result.Get();
}

// `settings` moved up by `offset` in the prop's space.
JPH::ShapeRefC offsetShape(JPH::ShapeSettings const &settings, glm::vec3 offset)
{
    return createShape(
        JPH::RotatedTranslatedShapeSettings(
            toJolt(offset), JPH::Quat::sIdentity(), createShape(settings)));
}

float uniform(std::mt19937 &rng, float lo, float hi)
{
    return std::uniform_real_distribution<float>(lo, hi)(rng);
}

float srgbToLinear(float value)
{
    return value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

// A white tea table: a round top on a single pedestal, with a tea set.
BuiltinProp teaTable()
{
    MeshBuilder b;
    b.setMaterial(kGlazed);
    b.cylinder({0, 0, 0}, 0.28f, 0.03f, 20, kPorcelain);
    b.cylinder({0, 0.03f, 0}, 0.05f, 0.67f, 10, kPorcelain);
    b.cylinder({0, 0.70f, 0}, 0.60f, 0.04f, 28, kPorcelain);
    b.blob({0.08f, 0.82f, -0.05f}, 0.09f, 2, kPorcelain, {}, {1.2f, 0.9f, 1.2f}); // teapot
    b.cylinder({0.08f, 0.89f, -0.05f}, 0.035f, 0.03f, 10, kTeaBlue);              // its lid
    b.cone({0.19f, 0.80f, -0.05f}, 0.025f, 0.08f, 8, kPorcelain);                 // spout
    for (float const side : {-1.0f, 1.0f})
    {
        b.cylinder({side * 0.32f, 0.74f, 0.1f}, 0.07f, 0.01f, 16, kTeaBlue); // saucer
        b.cylinder({side * 0.32f, 0.75f, 0.1f}, 0.035f, 0.05f, 12, kPorcelain, 1.2f);
    }
    return {b.data(), offsetShape(JPH::CylinderShapeSettings(0.37f, 0.6f), {0, 0.37f, 0}), {}};
}

BuiltinProp teaChair()
{
    MeshBuilder b;
    b.setMaterial(kGlazed);
    b.box({0, 0.45f, 0}, {0.22f, 0.025f, 0.22f}, kPorcelain);
    for (float const x : {-0.18f, 0.18f})
    {
        for (float const z : {-0.18f, 0.18f})
            b.cylinder({x, 0, z}, 0.02f, 0.45f, 8, kPorcelain);
        b.cylinder({x, 0.45f, -0.2f}, 0.02f, 0.5f, 8, kPorcelain); // backrest posts
    }
    b.box({0, 0.85f, -0.2f}, {0.2f, 0.06f, 0.015f}, kPorcelain);
    return {b.data(), offsetShape(JPH::BoxShapeSettings({0.24f, 0.47f, 0.24f}), {0, 0.47f, 0}), {}};
}

// The meadow mirror's frame, around its glass (a Mirror object at the same position).
BuiltinProp mirrorFrame()
{
    glm::vec2 const half = kMirrorHalfSize;
    glm::vec3 const brass{0.73f, 0.48f, 0.21f};
    MeshBuilder b;
    b.setMaterial(kPainted);
    b.box({0, 0, 0.05f}, {half.x, half.y, 0.04f}, kTeaBlue);
    for (float const side : {-1.0f, 1.0f})
    {
        float const x = side * (half.x + 0.035f);
        b.setMaterial(kBrass);
        b.box({x, -0.08f, 0}, {0.035f, half.y + 0.13f, 0.06f}, brass);
        b.box({0, side * (half.y + 0.025f), 0}, {half.x, 0.025f, 0.05f}, brass);
        b.setMaterial(kGlazed);
        b.box({x, -1.30f, 0}, {0.095f, 0.06f, 0.21f}, kPorcelain);
    }
    return {
        b.data(), createShape(JPH::BoxShapeSettings({half.x + 0.07f, half.y + 0.05f, 0.055f})), {}};
}

// A smooth sphere in the object's colour and finish on a stone pedestal `height` tall, for
// judging the shading (the meadow's material test bed).
BuiltinProp testSphere(LevelObject const &object)
{
    float const pedestal = object.height;
    constexpr float kRadius = 0.45f;
    MeshBuilder b;
    b.setMaterial(kStone);
    b.cylinder({0, -0.3f, 0}, 0.22f, pedestal + 0.3f, 12, kRock);
    b.setMaterial(object.finish);
    b.smoothSphere({0, pedestal + kRadius, 0}, kRadius, 48, object.color);
    float const halfHeight = 0.5f * (pedestal + 2.0f * kRadius);
    return {
        b.data(),
        offsetShape(JPH::CylinderShapeSettings(halfHeight, kRadius), {0, halfHeight, 0}),
        {}};
}

// The 24 patches of the ColorChecker chart (BabelColor's sRGB values) on a board, for judging
// colour and tonemapping.
BuiltinProp colorChecker()
{
    constexpr std::array<std::array<uint8_t, 3>, 24> kPatches{{
        {115, 82, 68},   {194, 150, 130}, {98, 122, 157}, {87, 108, 67},   {133, 128, 177},
        {103, 189, 170}, {214, 126, 44},  {80, 91, 166},  {193, 90, 99},   {94, 60, 108},
        {157, 188, 64},  {224, 163, 46},  {56, 61, 150},  {70, 148, 73},   {175, 54, 60},
        {231, 199, 31},  {187, 86, 149},  {8, 133, 161},  {243, 243, 242}, {200, 200, 200},
        {160, 160, 160}, {122, 122, 121}, {85, 85, 85},   {52, 52, 52},
    }};
    constexpr float kPatch = 0.2f;
    constexpr float kGap = 0.03f;
    constexpr float kBottom = 0.7f; // board edge above the ground, clear of the grass
    float const width = 6.0f * kPatch + 7.0f * kGap;
    float const height = 4.0f * kPatch + 5.0f * kGap;

    MeshBuilder b;
    b.setMaterial(kStone);
    b.box(
        {0, kBottom + 0.5f * height, 0.03f},
        {0.5f * width, 0.5f * height, 0.02f},
        {0.04f, 0.04f, 0.04f});
    for (float const x : {-0.4f * width, 0.4f * width})
        b.box({x, 0.5f * kBottom - 0.15f, 0.06f}, {0.03f, 0.5f * kBottom + 0.15f, 0.03f}, kRock);
    b.setMaterial({.roughness = 0.9f});
    for (size_t idx = 0; idx != kPatches.size(); ++idx)
    {
        size_t const rowIndex = idx / 6; // 6 patches per row
        auto const column = static_cast<float>(idx % 6);
        auto const row = static_cast<float>(rowIndex);
        glm::vec3 const center{
            -0.5f * width + kGap + (column + 0.5f) * (kPatch + kGap),
            kBottom + height - kGap - (row + 0.5f) * (kPatch + kGap),
            0.0f};
        glm::vec3 color;
        for (glm::length_t channel = 0; channel != 3; ++channel)
            color[channel] = srgbToLinear(static_cast<float>(kPatches[idx][channel]) / 255.0f);
        b.box(center, {0.5f * kPatch, 0.5f * kPatch, 0.012f}, color);
    }
    return {
        b.data(),
        offsetShape(
            JPH::BoxShapeSettings({0.5f * width, 0.5f * (kBottom + height), 0.08f}),
            {0.0f, 0.5f * (kBottom + height), 0.05f}),
        {}};
}

// The meadow's rocks: noisy blobs, each variant its own shade and proportions.
std::array<BuiltinProp, kRockVariants> const &rockVariants()
{
    static std::array<BuiltinProp, kRockVariants> const variants = []
    {
        std::array<BuiltinProp, kRockVariants> made;
        // NOLINTNEXTLINE(bugprone-random-generator-seed): fixed, so the rocks keep their shapes
        std::mt19937 rng(kRockSeed + 21);
        PerlinNoise const noise(kRockSeed + 22);
        for (size_t v = 0; v != kRockVariants; ++v)
        {
            MeshBuilder b;
            b.setMaterial(kStone);
            auto shape = [&](glm::vec3 d)
            {
                return 0.8f +
                    0.35f *
                    noise.noise(d.x * 1.7f + 10.0f * static_cast<float>(v), d.y * 1.7f, d.z * 1.7f);
            };
            glm::vec3 const color = kRock * uniform(rng, 0.85f, 1.1f);
            b.blob(
                {0, 0, 0},
                1.0f,
                1,
                color,
                shape,
                {uniform(rng, 1.0f, 1.5f), uniform(rng, 0.55f, 0.9f), 1.0f});
            made[v] = {b.data(), nullptr, b.positions()};
        }
        return made;
    }();
    return variants;
}

} // namespace

std::optional<BuiltinProp> buildBuiltin(LevelObject const &object)
{
    std::string const &asset = object.asset;
    if (asset == "tea_table")
        return teaTable();
    if (asset == "tea_chair")
        return teaChair();
    if (asset == "mirror_frame")
        return mirrorFrame();
    if (asset == "test_sphere")
        return testSphere(object);
    if (asset == "color_checker")
        return colorChecker();
    if (asset.starts_with(kRockPrefix))
    {
        std::string_view const number = std::string_view(asset).substr(kRockPrefix.size());
        size_t variant = kRockVariants;
        std::from_chars(number.data(), number.data() + number.size(), variant);
        if (variant < kRockVariants)
            return rockVariants()[variant];
    }
    return std::nullopt;
}

bool builtinTakesParameters(std::string const &asset)
{
    return asset == "test_sphere";
}

} // namespace grphx

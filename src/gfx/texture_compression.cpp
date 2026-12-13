#include "gfx/texture_compression.hpp"

#include "core/cache.hpp"
#include "core/hash.hpp"

#include <bc7enc.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>
#include <thread>
#include <vector>

namespace grphx::gfx
{

namespace
{

// Bump when the encoder or its settings change: cached textures were made the old way.
constexpr uint64_t kCacheVersion = 2;
constexpr uint32_t kCacheMagic = 0x37434247; // "GBC7"
constexpr size_t kBlockBytes = 16;

uint32_t blockCount(uint32_t texels)
{
    return (texels + 3) / 4;
}

uint32_t levelSize(uint32_t size, uint32_t level)
{
    return std::max(size >> level, 1u);
}

size_t levelBytes(uint32_t width, uint32_t height)
{
    return size_t{blockCount(width)} * blockCount(height) * kBlockBytes;
}

// The sRGB transfer functions (IEC 61966-2-1).
float toLinear(uint8_t value)
{
    float const c = static_cast<float>(value) / 255.0f;
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

uint8_t toSrgb(float linear)
{
    float const c = std::clamp(linear, 0.0f, 1.0f);
    float const encoded = c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
    return static_cast<uint8_t>(std::lround(encoded * 255.0f));
}

// Every level as RGBA8, each half the size of the one above. Colour texels are averaged in
// linear light, as the GPU filters, so that the smaller levels don't turn darker; data texels
// (normals, roughness) are already linear and are averaged as they are. Alpha is linear.
std::vector<std::vector<uint8_t>> mipChain(ImageData const &image)
{
    std::array<float, 256> table{};
    for (size_t idx = 0; idx != table.size(); ++idx)
        table[idx] =
            image.linear ? static_cast<float>(idx) / 255.0f : toLinear(static_cast<uint8_t>(idx));
    auto const encode = [linear = image.linear](float value) -> uint8_t
    {
        if (linear)
            return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        return toSrgb(value);
    };

    uint32_t width = image.width;
    uint32_t height = image.height;
    std::vector<glm::vec4> linear(size_t{width} * height);
    for (size_t idx = 0; idx != linear.size(); ++idx)
    {
        uint8_t const *texel = &image.rgba[idx * 4];
        linear[idx] = {
            table[texel[0]],
            table[texel[1]],
            table[texel[2]],
            static_cast<float>(texel[3]) / 255.0f};
    }

    std::vector<std::vector<uint8_t>> levels{image.rgba};
    auto const count = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
    for (uint32_t level = 1; level != count; ++level)
    {
        uint32_t const nextWidth = std::max(width / 2, 1u);
        uint32_t const nextHeight = std::max(height / 2, 1u);
        std::vector<glm::vec4> next(size_t{nextWidth} * nextHeight);
        for (uint32_t row = 0; row != nextHeight; ++row)
        {
            size_t const top = size_t{std::min(row * 2, height - 1)} * width;
            size_t const bottom = size_t{std::min(row * 2 + 1, height - 1)} * width;
            for (uint32_t column = 0; column != nextWidth; ++column)
            {
                size_t const left = std::min(column * 2, width - 1);
                size_t const right = std::min(column * 2 + 1, width - 1);
                next[size_t{row} * nextWidth + column] = 0.25f *
                    (linear[top + left] + linear[top + right] + linear[bottom + left] +
                     linear[bottom + right]);
            }
        }
        std::vector<uint8_t> rgba(next.size() * 4);
        for (size_t idx = 0; idx != next.size(); ++idx)
        {
            rgba[idx * 4] = encode(next[idx].r);
            rgba[idx * 4 + 1] = encode(next[idx].g);
            rgba[idx * 4 + 2] = encode(next[idx].b);
            rgba[idx * 4 + 3] = static_cast<uint8_t>(std::lround(next[idx].a * 255.0f));
        }
        levels.push_back(std::move(rgba));
        linear = std::move(next);
        width = nextWidth;
        height = nextHeight;
    }
    return levels;
}

// One level's blocks, rows of blocks shared out over the threads. Blocks past the edge repeat
// the last row and column of texels.
void encodeLevel(
    std::span<uint8_t> out, std::span<uint8_t const> rgba, uint32_t width, uint32_t height)
{
    static std::once_flag initialised;
    std::call_once(initialised, bc7enc_compress_block_init);
    bc7enc_compress_block_params params{};
    bc7enc_compress_block_params_init(&params); // all modes, error weighted perceptually

    uint32_t const blocksWide = blockCount(width);
    uint32_t const blocksHigh = blockCount(height);
    std::atomic<uint32_t> nextRow = 0;
    auto const work = [&]
    {
        std::array<uint8_t, 64> block{};
        for (uint32_t row = nextRow++; row < blocksHigh; row = nextRow++)
            for (uint32_t column = 0; column != blocksWide; ++column)
            {
                for (uint32_t texel = 0; texel != 16; ++texel)
                {
                    uint32_t const x = std::min(column * 4 + texel % 4, width - 1);
                    uint32_t const y = std::min(row * 4 + texel / 4, height - 1);
                    std::memcpy(&block[size_t{texel} * 4], &rgba[(size_t{y} * width + x) * 4], 4);
                }
                bc7enc_compress_block(
                    &out[(size_t{row} * blocksWide + column) * kBlockBytes], block.data(), &params);
            }
    };
    // Leave a core or two for the game, which keeps running while a character loads.
    size_t const threads = std::max(3u, std::thread::hardware_concurrency()) - 2;
    std::vector<std::jthread> workers;
    workers.reserve(threads);
    for (size_t idx = 1; idx < threads; ++idx)
        workers.emplace_back(work);
    work();
}

ImageData compress(ImageData const &image)
{
    std::vector<std::vector<uint8_t>> const levels = mipChain(image);
    ImageData result{.width = image.width, .height = image.height, .linear = image.linear};
    result.mipLevels = static_cast<uint32_t>(levels.size());
    result.bc7.resize(bc7Size(image.width, image.height, result.mipLevels));
    size_t offset = 0;
    for (uint32_t level = 0; level != result.mipLevels; ++level)
    {
        uint32_t const width = levelSize(image.width, level);
        uint32_t const height = levelSize(image.height, level);
        size_t const bytes = levelBytes(width, height);
        encodeLevel(std::span(result.bc7).subspan(offset, bytes), levels[level], width, height);
        offset += bytes;
    }
    return result;
}

std::optional<ImageData> readCache(std::filesystem::path const &name, uint64_t key)
{
    std::optional<std::vector<std::byte>> const data = cache::read(name);
    if (not data)
        return std::nullopt;
    cache::Reader reader(*data);
    uint32_t magic = 0;
    uint64_t storedKey = 0;
    ImageData image;
    if (not reader.read(magic) or not reader.read(storedKey) or not reader.read(image.width) or
        not reader.read(image.height) or not reader.read(image.mipLevels) or magic != kCacheMagic or
        storedKey != key or image.mipLevels == 0 or image.mipLevels > 32)
        return std::nullopt;
    image.bc7.resize(bc7Size(image.width, image.height, image.mipLevels));
    if (not reader.read(std::as_writable_bytes(std::span(image.bc7))) or not reader.atEnd())
        return std::nullopt;
    return image;
}

void writeCache(std::filesystem::path const &name, uint64_t key, ImageData const &image)
{
    std::vector<std::byte> data;
    cache::append(data, kCacheMagic);
    cache::append(data, key);
    cache::append(data, image.width);
    cache::append(data, image.height);
    cache::append(data, image.mipLevels);
    auto const blocks = std::as_bytes(std::span(image.bc7));
    data.insert(data.end(), blocks.begin(), blocks.end());
    cache::write(name, data);
}

} // namespace

size_t bc7Size(uint32_t width, uint32_t height, uint32_t mipLevels)
{
    size_t size = 0;
    for (uint32_t level = 0; level != mipLevels; ++level)
        size += levelBytes(levelSize(width, level), levelSize(height, level));
    return size;
}

std::optional<ImageData> compressedTexture(
    std::span<std::byte const> source,
    bool linear,
    std::function<std::optional<ImageData>()> const &decode)
{
    Hash hash;
    hash.add(kCacheVersion);
    hash.add(source);
    hash.add(linear ? 1 : 0);
    uint64_t const key = hash.value();
    std::filesystem::path const name =
        std::filesystem::path("textures") / std::format("{:016x}.bc7", key);
    if (std::optional<ImageData> cached = readCache(name, key))
    {
        cached->linear = linear;
        return cached;
    }

    std::optional<ImageData> const image = decode();
    if (not image or image->width == 0 or image->height == 0)
        return std::nullopt;
    ImageData result = compress(*image);
    writeCache(name, key, result);
    return result;
}

} // namespace grphx::gfx

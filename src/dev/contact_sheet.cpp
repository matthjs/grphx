#include "dev/contact_sheet.hpp"

#include "gfx/renderer.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace grphx
{

namespace
{

constexpr size_t kSettleFrames = 14;  // frames each shot is held before it is kept
constexpr uint32_t kTileHeight = 320; // pixels
constexpr float kTileAspect = 0.75f;  // tile width / height
constexpr uint32_t kGutter = 4;       // pixels between tiles
constexpr float kFovDegrees = 30.0f;  // narrow, so the body is not distorted
constexpr float kLabelPixels = 15.0f; // label height in the sheet
constexpr size_t kModelColumns = 4;
// The model sheet's views: degrees from the front towards the character's right, and names.
constexpr std::array<float, kModelColumns> kModelYaws{0.0f, 40.0f, 90.0f, 180.0f};
constexpr std::array<std::string_view, kModelColumns> kModelViews{
    "front", "three-quarter", "side", "back"};

uint32_t tileWidth()
{
    return static_cast<uint32_t>(std::lround(static_cast<float>(kTileHeight) * kTileAspect));
}

// The middle of `frame`, kTileAspect wide, scaled down to kTileHeight by averaging pixels.
gfx::ImageData cropTile(gfx::ImageData const &frame)
{
    uint32_t const width = tileWidth();
    auto const cropWidth = std::min(
        frame.width,
        static_cast<uint32_t>(std::lround(static_cast<float>(frame.height) * kTileAspect)));
    uint32_t const left = (frame.width - cropWidth) / 2;
    float const scaleX = static_cast<float>(cropWidth) / static_cast<float>(width);
    float const scaleY = static_cast<float>(frame.height) / static_cast<float>(kTileHeight);
    gfx::ImageData tile{.width = width, .height = kTileHeight};
    tile.rgba.resize(static_cast<size_t>(width) * kTileHeight * 4);
    for (uint32_t y = 0; y < kTileHeight; ++y)
        for (uint32_t x = 0; x < width; ++x)
        {
            auto const x0 = static_cast<uint32_t>(static_cast<float>(x) * scaleX);
            auto const y0 = static_cast<uint32_t>(static_cast<float>(y) * scaleY);
            uint32_t const x1 =
                std::max(x0 + 1, static_cast<uint32_t>(static_cast<float>(x + 1) * scaleX));
            uint32_t const y1 = std::min(
                frame.height,
                std::max(y0 + 1, static_cast<uint32_t>(static_cast<float>(y + 1) * scaleY)));
            std::array<uint32_t, 3> sum{};
            uint32_t count = 0;
            for (uint32_t sy = y0; sy < y1; ++sy)
                for (uint32_t sx = left + x0; sx < std::min(left + x1, frame.width); ++sx)
                {
                    size_t const source = (static_cast<size_t>(sy) * frame.width + sx) * 4;
                    for (size_t channel = 0; channel < 3; ++channel)
                        sum[channel] += frame.rgba[source + channel];
                    ++count;
                }
            size_t const target = (static_cast<size_t>(y) * width + x) * 4;
            for (size_t channel = 0; channel < 3; ++channel)
                tile.rgba[target + channel] =
                    static_cast<uint8_t>(sum[channel] / std::max(count, 1u));
            tile.rgba[target + 3] = 255;
        }
    return tile;
}

// A label for a view `yaw` degrees from the front.
std::string viewName(float yaw)
{
    if (yaw == 90.0f)
        return "side";
    if (yaw == 180.0f)
        return "back";
    return std::format("{:.0f} deg", yaw);
}

} // namespace

ContactSheet::ContactSheet(
    std::filesystem::path path,
    SheetKind kind,
    size_t moments,
    float secondYaw,
    float zoom,
    float elevation) :
    d_path(std::move(path)),
    d_kind(kind),
    d_columns(kind == SheetKind::Model ? kModelColumns : std::max<size_t>(moments, 2)),
    d_secondYaw(secondYaw),
    d_zoom(std::max(zoom, 0.1f)),
    d_elevation(std::clamp(elevation, -89.0f, 89.0f)) // straight down has no 'up' to look along
{
}

ContactShot
ContactSheet::shot(SheetSubject const &subject, glm::vec2 extent, float duration, bool loops) const
{
    size_t const column = d_shot % d_columns;
    bool const second = d_shot >= d_columns; // the second row
    float time = 0.0f;
    float yaw = 0.0f; // degrees from the front, towards the character's right
    std::string label;
    // Frame a bit more than the height: raised arms and jumps stay in view.
    float framed = 1.5f * subject.height;
    glm::vec3 target = subject.feet + glm::vec3(0.0f, 0.55f * subject.height, 0.0f);
    if (d_kind == SheetKind::Emote)
    {
        // A loop's last moment would repeat its first; a one-shot ends on its last pose.
        auto const steps = static_cast<float>(loops ? d_columns : d_columns - 1);
        time = duration * static_cast<float>(column) / steps;
        yaw = second ? d_secondYaw : 0.0f;
        label = std::format("{} {:.2f} s", second ? viewName(yaw) : "front", time);
    }
    else
    {
        yaw = kModelYaws[column];
        label = std::format("{}{}", second ? "face " : "", kModelViews[column]);
        framed = 1.15f * subject.height;
        target = subject.feet + glm::vec3(0.0f, 0.5f * subject.height, 0.0f);
        if (second) // the head, from the head bone to a bit above the crown
        {
            float const head = std::max(subject.feet.y + subject.height - subject.head.y, 0.1f);
            framed = 2.4f * head;
            target = subject.head + glm::vec3(0.0f, 0.45f * head, 0.0f);
        }
    }

    glm::vec3 const front = glm::normalize(glm::vec3(subject.forward.x, 0.0f, subject.forward.z));
    glm::vec3 const right(-front.z, 0.0f, front.x);
    float const angle = glm::radians(yaw);
    glm::vec3 const around = std::cos(angle) * front + std::sin(angle) * right;
    float const pitch = glm::radians(d_elevation);
    glm::vec3 const direction =
        std::cos(pitch) * around + std::sin(pitch) * glm::vec3(0.0f, 1.0f, 0.0f);
    // A floor pose (sitting, lying down) is wider than it is tall: frame the posed skeleton's box
    // around its centre, so the stretched-out parts stay in the tile instead of leaving it.
    if (d_kind == SheetKind::Emote and subject.head.y - subject.feet.y < 0.6f * subject.height and
        subject.boundsMin != subject.boundsMax)
    {
        glm::vec3 const centre = 0.5f * (subject.boundsMin + subject.boundsMax);
        glm::vec3 const margin(0.15f * subject.height);
        glm::vec3 const half = 0.5f * (subject.boundsMax - subject.boundsMin) + margin;
        glm::vec3 const screenRight =
            glm::normalize(glm::cross(glm::vec3(0.0f, 1.0f, 0.0f), around));
        float const horizontal =
            std::abs(half.x * screenRight.x) + std::abs(half.z * screenRight.z);
        framed = 2.0f * std::max(half.y, horizontal / kTileAspect);
        target = centre;
    }
    framed /= d_zoom;
    float const distance = 0.5f * framed / std::tan(glm::radians(0.5f * kFovDegrees));
    glm::vec3 const position = target + direction * distance;

    float const pixels = extent.y / static_cast<float>(kTileHeight); // window pixels per tile pixel
    float const cropLeft = 0.5f * (extent.x - extent.y * kTileAspect);
    return {
        .emoteTime = time,
        .view =
            {.position = position,
             .view = glm::lookAt(position, target, glm::vec3(0.0f, 1.0f, 0.0f)),
             .fovDegrees = kFovDegrees,
             .nearPlane = 0.02f},
        .label = std::move(label),
        .labelPosition = {std::max(cropLeft, 0.0f) + 4.0f * pixels, 3.0f * pixels},
        .labelSize = kLabelPixels * pixels,
        .capture = d_frame + 1 >= kSettleFrames,
    };
}

void ContactSheet::advance(gfx::ImageData const *frame)
{
    if (done())
        return;
    if (frame)
        d_tiles.push_back(cropTile(*frame));
    if (++d_frame < kSettleFrames)
        return;
    d_frame = 0;
    ++d_shot;
}

bool ContactSheet::save() const
{
    uint32_t const width = tileWidth();
    auto const columns = static_cast<uint32_t>(d_columns);
    gfx::ImageData sheet{
        .width = columns * width + (columns + 1) * kGutter,
        .height = 2 * kTileHeight + 3 * kGutter,
    };
    sheet.rgba.assign(static_cast<size_t>(sheet.width) * sheet.height * 4, 255);
    for (size_t idx = 0; idx < sheet.rgba.size(); idx += 4) // dark grey gutters
        std::fill_n(sheet.rgba.begin() + static_cast<std::ptrdiff_t>(idx), 3, uint8_t{30});
    for (size_t idx = 0; idx < d_tiles.size(); ++idx)
    {
        auto const column = static_cast<uint32_t>(idx % d_columns);
        auto const row = static_cast<uint32_t>(idx / d_columns);
        uint32_t const left = kGutter + column * (width + kGutter);
        uint32_t const top = kGutter + row * (kTileHeight + kGutter);
        for (uint32_t y = 0; y < kTileHeight; ++y)
            std::copy_n(
                d_tiles[idx].rgba.begin() + static_cast<std::ptrdiff_t>(y) * width * 4,
                width * 4,
                sheet.rgba.begin() +
                    static_cast<std::ptrdiff_t>(
                        (static_cast<size_t>(top + y) * sheet.width + left) * 4));
    }
    return gfx::writePng(d_path, sheet);
}

} // namespace grphx

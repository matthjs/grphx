#include "game/emote_wheel.hpp"

#include "game/emotes.hpp"

#include <glm/gtc/constants.hpp>
#include <imgui.h>

#include <cmath>
#include <format>
#include <string>

namespace grphx
{

namespace
{

constexpr size_t kSlots = 8;
constexpr float kAimReach = 160.0f; // mouse movement (pixels) that reaches the rim
constexpr float kDeadZone = 35.0f;  // less movement points at nothing

constexpr float kSlotAngle = glm::two_pi<float>() / static_cast<float>(kSlots);

// Screen angle of a slot's centre: slot 0 at the top, then clockwise (screen y points down).
float slotAngle(size_t slot)
{
    return -glm::half_pi<float>() + static_cast<float>(slot) * kSlotAngle;
}

ImVec2 onCircle(ImVec2 center, float radius, float angle)
{
    return {center.x + radius * std::cos(angle), center.y + radius * std::sin(angle)};
}

} // namespace

void EmoteWheel::open()
{
    d_open = true;
    d_aim = glm::vec2(0.0f);
}

std::optional<size_t> EmoteWheel::close()
{
    std::optional<size_t> const chosen = selected();
    d_open = false;
    return chosen;
}

void EmoteWheel::cancel()
{
    d_open = false;
}

void EmoteWheel::aim(float dx, float dy)
{
    d_aim += glm::vec2(dx, dy);
    float const length = glm::length(d_aim);
    if (length > kAimReach)
        d_aim *= kAimReach / length;
}

std::optional<size_t> EmoteWheel::selected() const
{
    if (glm::length(d_aim) < kDeadZone)
        return std::nullopt;
    float const angle = std::atan2(d_aim.y, d_aim.x) + glm::half_pi<float>();
    auto const slot =
        static_cast<size_t>(std::lround(angle / kSlotAngle) + static_cast<long>(kSlots)) % kSlots;
    if (slot >= d_emotes.size())
        return std::nullopt;
    return slot;
}

void EmoteWheel::draw(float scale) const
{
    if (not d_open)
        return;
    ImDrawList *draw = ImGui::GetForegroundDrawList();
    ImVec2 const size = ImGui::GetIO().DisplaySize;
    ImVec2 const center{size.x * 0.5f, size.y * 0.5f};
    float const outer = 170.0f * scale;
    float const inner = 70.0f * scale;
    float const gap = 0.025f; // radians between slots
    std::optional<size_t> const chosen = selected();

    for (size_t slot = 0; slot < kSlots; ++slot)
    {
        bool const filled = slot < d_emotes.size();
        ImU32 color = IM_COL32(20, 22, 28, 110); // empty
        if (chosen and *chosen == slot)
            color = IM_COL32(235, 240, 250, 215);
        else if (filled)
            color = IM_COL32(20, 22, 28, 185);
        // The ring segment as small convex quads: ImGui fills convex shapes only.
        constexpr size_t kSteps = 8;
        float const start = slotAngle(slot) - 0.5f * kSlotAngle + gap;
        float const step = (kSlotAngle - 2.0f * gap) / static_cast<float>(kSteps);
        for (size_t idx = 0; idx < kSteps; ++idx)
        {
            float const from = start + step * static_cast<float>(idx);
            float const to = from + step;
            draw->AddQuadFilled(
                onCircle(center, inner, from),
                onCircle(center, outer, from),
                onCircle(center, outer, to),
                onCircle(center, inner, to),
                color);
        }
        if (not filled)
            continue;
        std::string const label = std::format("{}  {}", slot + 1, d_emotes[slot].name);
        ImVec2 const textSize = ImGui::CalcTextSize(label.c_str());
        ImVec2 const middle = onCircle(center, 0.5f * (inner + outer), slotAngle(slot));
        bool const lit = chosen and *chosen == slot;
        draw->AddText(
            {middle.x - 0.5f * textSize.x, middle.y - 0.5f * textSize.y},
            lit ? IM_COL32(20, 22, 28, 255) : IM_COL32(240, 242, 248, 255),
            label.c_str());
    }

    std::string const title = chosen ? d_emotes[*chosen].name : "Emotes";
    ImVec2 const titleSize = ImGui::CalcTextSize(title.c_str());
    draw->AddText(
        {center.x - 0.5f * titleSize.x, center.y - 0.5f * titleSize.y},
        IM_COL32(240, 242, 248, 255),
        title.c_str());
    // Where the mouse points, inside the ring.
    glm::vec2 const pointer = d_aim / kAimReach * (inner - 12.0f * scale);
    draw->AddCircleFilled(
        {center.x + pointer.x, center.y + pointer.y}, 4.0f * scale, IM_COL32(240, 242, 248, 200));
}

} // namespace grphx

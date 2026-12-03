#include "game/level_menu.hpp"

#include <imgui.h>

#include <format>
#include <string>

namespace grphx
{

std::optional<Level> LevelMenu::draw(Level current, float scale) const
{
    if (not d_open)
        return std::nullopt;
    ImVec2 const display = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos({display.x * 0.5f, display.y * 0.5f}, ImGuiCond_Always, {0.5f, 0.5f});
    ImGui::SetNextWindowBgAlpha(0.85f);
    ImGuiWindowFlags const flags = ImGuiWindowFlags_NoDecoration |
        ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoFocusOnAppearing;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {18.0f * scale, 14.0f * scale});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * scale);
    std::optional<Level> chosen;
    if (ImGui::Begin("Levels", nullptr, flags))
    {
        ImGui::TextUnformatted("Levels");
        ImGui::Separator();
        ImVec2 const entry{360.0f * scale, 2.0f * ImGui::GetTextLineHeightWithSpacing()};
        for (size_t idx = 0; idx != kLevels.size(); ++idx)
        {
            LevelInfo const &info = kLevels[idx];
            bool const here = info.level == current;
            std::string const label = std::format(
                "{}  {}{}\n    {}", idx + 1, info.name, here ? "  (here)" : "", info.description);
            ImGui::PushID(static_cast<int>(idx));
            if (ImGui::Selectable(label.c_str(), here, ImGuiSelectableFlags_None, entry))
                chosen = info.level;
            ImGui::PopID();
        }
        ImGui::Separator();
        ImGui::TextDisabled("Click or press 1-%zu to travel  |  L / Esc closes", kLevels.size());
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
    return chosen;
}

} // namespace grphx

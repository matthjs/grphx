#include "game/level_menu.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <string>

namespace grphx
{

std::optional<std::string>
LevelMenu::draw(LevelIndex const &index, std::string const &current, float scale) const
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
    std::optional<std::string> chosen;
    if (ImGui::Begin("Levels", nullptr, flags))
    {
        ImGui::TextUnformatted("Levels");
        ImGui::Separator();
        ImVec2 const entry{360.0f * scale, 2.0f * ImGui::GetTextLineHeightWithSpacing()};
        for (size_t idx = 0; idx != index.levels.size(); ++idx)
        {
            LevelEntry const &info = index.levels[idx];
            bool const here = info.id == current;
            std::string const number = idx < 9 ? std::to_string(idx + 1) : " ";
            std::string const label = std::format(
                "{}  {}{}\n    {}", number, info.name, here ? "  (here)" : "", info.description);
            ImGui::PushID(static_cast<int>(idx));
            if (ImGui::Selectable(label.c_str(), here, ImGuiSelectableFlags_None, entry))
                chosen = info.id;
            ImGui::PopID();
        }
        ImGui::Separator();
        ImGui::TextDisabled(
            "Click or press 1-%zu to travel  |  L / Esc closes",
            std::min<size_t>(index.levels.size(), 9));
    }
    ImGui::End();
    ImGui::PopStyleVar(2);
    return chosen;
}

} // namespace grphx

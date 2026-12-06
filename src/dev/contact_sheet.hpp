#pragma once

#include "gfx/mesh.hpp"
#include "scene/camera.hpp"

#include <glm/glm.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// One frame of a contact sheet: the emote time to hold, the camera, and whether to keep the
// image.
struct ContactShot
{
    float       emoteTime = 0.0f;
    CameraView  view;
    std::string label;           // drawn into the top of the tile
    glm::vec2   labelPosition{0.0f};
    float       labelSize = 0.0f;
    bool        capture = false; // the shot has settled: keep this frame
};

// What a contact sheet shows.
enum class SheetKind
{
    Emote, // moments of an emote, a row from the front and a row from the side
    Model, // the character standing, from four sides, and its face from four sides
};

// The size and place of the character a contact sheet frames, in metres.
struct SheetSubject
{
    glm::vec3 feet{0.0f};
    glm::vec3 forward{0.0f, 0.0f, 1.0f};
    float     height = 1.8f;
    glm::vec3 head{0.0f, 1.55f, 0.0f}; // the head bone
    glm::vec3 boundsMin{0.0f};         // the posed skeleton's box; ignored when min == max
    glm::vec3 boundsMax{0.0f};
};

// A way to check an animation or a model without watching it: renders a series of shots and
// saves them as one image. Each shot is held for a few frames first, so temporal anti-aliasing
// and the hair settle.
class ContactSheet
{
    std::filesystem::path       d_path;
    SheetKind                   d_kind;
    size_t                      d_columns;
    float                       d_secondYaw = 90.0f; // an emote sheet's second row: degrees
    float                       d_zoom = 1.0f;       // above 1: closer
    float                       d_elevation = 0.0f;  // degrees the camera looks down from
    size_t                      d_shot = 0;          // row * d_columns + column
    size_t                      d_frame = 0;         // frames shown of this shot
    std::vector<gfx::ImageData> d_tiles;

    public:
        // `moments`: the columns of an emote sheet; a model sheet has four. `secondYaw`: the
        // angle of an emote sheet's second row, in degrees from the front towards the
        // character's right (90: the side, 180: the back). `zoom`: above 1 frames closer.
        // `elevation`: degrees above the subject every shot looks down from (90: from above).
        ContactSheet(
            std::filesystem::path path,
            SheetKind kind,
            size_t moments = 8,
            float secondYaw = 90.0f,
            float zoom = 1.0f,
            float elevation = 0.0f);

        SheetKind kind() const { return d_kind; }
        bool done() const { return d_shot >= 2 * d_columns; }
        // This frame's shot of `subject`, on a window `extent` pixels large. For an emote sheet,
        // the emote is `duration` long.
        ContactShot
        shot(SheetSubject const &subject, glm::vec2 extent, float duration, bool loops) const;
        // After each frame: `frame` is the image rendered when the shot asked for a capture.
        void advance(gfx::ImageData const *frame);
        // Writes the sheet; returns false if that failed.
        bool save() const;
};

} // namespace grphx

#pragma once

#include "app/app.hpp"
#include "core/game_loop.hpp"

#include "anim/animation.hpp"
#include "anim/emote_fit.hpp"
#include "anim/mannequin.hpp"
#include "anim/retarget.hpp"
#include "dev/contact_sheet.hpp"
#include "dev/dev_ui.hpp"
#include "game/emote_wheel.hpp"
#include "game/level_menu.hpp"
#include "game/player.hpp"
#include "game/player_camera.hpp"
#include "gfx/context.hpp"
#include "gfx/mesh.hpp"
#include "gfx/renderer.hpp"
#include "physics/physics.hpp"
#include "scene/camera.hpp"
#include "world/world.hpp"

#include <SDL3/SDL.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// The background part of a character load: CPU model, retarget and an error string.
struct CharacterLoadResult
{
    std::unique_ptr<SkinnedModel> model;
    std::unique_ptr<Retarget>     retarget;
    std::unique_ptr<EmoteFit>     fit;
    std::string                   error;
};
using CharacterLoad = std::future<std::unique_ptr<CharacterLoadResult>>;

enum class UploadState
{
    Pending,
    Ready,
    Failed
};

// A character the player can be shown as: the mannequin, or a model from the assets folder
// (assets/private/ for models that stay off the public repository). Like SkinnedModel, it may
// throw when moved (MSVC's unordered_map); the list is built once at startup.
// NOLINTNEXTLINE(bugprone-exception-escape)
struct CharacterOption
{
    std::string                   name;
    std::filesystem::path         path; // empty for the mannequin
    std::string                   variant; // of the model's overrides, empty for none
    std::optional<SkinnedModel>   model; // loaded on first use
    std::optional<Retarget>       retarget;
    std::optional<EmoteFit>       fit; // measured from the mesh, before it goes to the GPU
    gfx::MeshId                   mesh = 0;
    std::string                   error; // why it could not be loaded
    CharacterLoad                 load; // background load in flight
    std::unique_ptr<SkinnedModel> pendingModel; // loaded, waiting for the GPU
    std::unique_ptr<Retarget>     pendingRetarget;
    std::unique_ptr<EmoteFit>     pendingFit;
    std::vector<uint32_t>         pendingTextures; // bindless indices uploaded so far
    size_t                        nextImage = 0;
};

// Measures CPU time per section of the frame loop, averaged over the whole run (test log).
class CpuProfile
{
    std::array<double, 6> d_totals{};
    double                d_worstFrame = 0.0;
    uint64_t              d_start = 0;
    uint64_t              d_frames = 0;

    public:
        enum Section : size_t
        {
            PlayerUpdate,
            Physics,
            Animation,
            DevUi,
            Render,
            Frame,
        };

        void start();
        void stop(Section section);
        void addFrame(double ms);
        void log() const;
};

// One run of the game: owns the renderer, world and player for one window, and implements the
// game loop's phases.
class Session : public GameLoop
{
    AppOptions const                  d_options;
    SDL_Window                       *d_window;
    bool const                        d_automated;
    uint64_t                          d_startTicks = 0; // when the session was created
    gfx::Context                      d_context;
    gfx::Renderer                     d_renderer;
    DevUI                             d_devUI;
    Physics                           d_physics;
    World                             d_world;
    Mannequin                         d_mannequin;
    gfx::MeshId                       d_characterMesh = 0;
    Player                            d_player;
    PlayerCamera                      d_playerCamera;
    FlyCamera                         d_flyCamera;
    gfx::RenderSettings               d_settings;
    std::optional<gfx::ShadingStyle>  d_styleBeforeLambert; // F4: the style to return to
    WindowMode                        d_windowMode;
    std::vector<CharacterOption>      d_characters;
    size_t                            d_activeCharacter = 0;
    std::optional<size_t>             d_requestedCharacter;
    std::vector<Emote>                d_wheelEmotes;
    std::optional<std::string>        d_pendingEmote; // --emote, played once
    std::optional<ContactSheet>       d_contactSheet;
    std::optional<ContactShot>        d_sheetShot; // this frame's
    std::optional<gfx::ImageData>     d_sheetFrame; // the image captured for it
    uint64_t                          d_characterReadyFrame = 0; // when the requested one appeared
    DevModeState                      d_devState;
    EmoteWheel                        d_emoteWheel;
    LevelMenu                         d_levelMenu;
    std::ofstream                     d_frameLog;
    CpuProfile                        d_cpuProfile;
    PlayerInput                       d_input;
    std::vector<gfx::DrawItem>        d_draws;
    std::vector<gfx::WaterBody>       d_waterBodies;
    CameraView                        d_view;
    glm::vec3                         d_feet{0.0f};
    float                             d_shaderPollTimer = 0.0f;
    float                             d_gunCooldown = 0.0f; // seconds until the next ball can fire
    std::optional<uint32_t>           d_sceneryLevel; // World::generation of the scenery shown
    float                             d_sunElevation = 0.0f; // degrees, where a level moves it
    float                             d_mouseDx = 0.0f;
    float                             d_mouseDy = 0.0f;
    double                            d_updateMs = 0.0; // input to submit, for the frame log
    double                            d_previousCpuSeconds = 0.0; // for the game CPU reading
    uint64_t                          d_physicsTicks = 0;
    uint64_t                          d_lastTrackpadScroll = 0; // timestamp of the last one
    uint64_t                          d_frameStartTicks = 0;
    uint64_t                          d_updateStartTicks = 0;
    bool                              d_freeCamera = false;
    bool                              d_mouseLook = false; // right mouse held in dev mode
    bool                              d_mouseCaptured = false; // relative mouse mode active
    bool                              d_ballGun = false; // F5: the left button fires balls
    bool                              d_firing = false; // left mouse held with the gun on
    bool                              d_jumpPressed = false;
    bool                              d_pendingJump = false;
    bool                              d_screenshotRequested = false;
    bool                              d_lastFrame = false; // --frames: this is the last one
    bool                              d_running = true;
    int                               d_exitCode = 0;

    public:
        Session(AppOptions const &options, SDL_Window *window);
        ~Session() override;

        int exitCode() const { return d_exitCode; }

    private:
        FrameResult processInput(FrameTime const &time) override;
        void update(double fixedSeconds) override;
        void render(FrameTime const &time) override;
        double refreshSeconds() const override;

        void handleKey(SDL_KeyboardEvent const &key);
        void applyCharacter(size_t index);
        void applyWindowMode(WindowMode mode);
        void respawn();
        void restart();
        void travel(std::string const &level);
        void teleportToMarker(std::string const &name, glm::vec3 offset);
        // Gives the renderer the level's scenery when the level changes, and eases the sun
        // towards where the level puts it.
        void syncScenery(float deltaSeconds);
        void playQueuedEmotes();
        void buildGamePanels();
        void drawGameOverlay();
        void prepareDraws(FrameTime const &time);
        void drawFrame(FrameTime const &time);
        void finishFrame(FrameTime const &time);
};

} // namespace grphx

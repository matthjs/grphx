#pragma once

#include "anim/body_colliders.hpp"
#include "gfx/mesh.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// A coarse proxy for loose garments (skirts, coats, robes), built while a model loads: points on
// the garment, joined by its edges (stretch), across a point (bending) and to the garment's held
// top (long-range tethers), with triangles for the air to push on. Loose garment vertices are bound
// to the points, so they inherit the correction instead of their authored spring bones (which
// cannot bend around a leg or stay above the floor).
class ClothRig
{
    public:
        // A vertex's skinning, kept in the rig because the game releases the CPU mesh after the
        // upload; a proxy must still be able to find its skinned goal from the palette.
        struct SkinPoint
        {
            glm::uvec4 joints{};
            glm::vec4  weights{1.0f, 0.0f, 0.0f, 0.0f};
            glm::vec4  bindPosition{0.0f};
        };

        struct Proxy
        {
            glm::vec3 rest{0.0f}; // metres after the root fix
            glm::mat4 base{1.0f}; // bind space to skeleton, in the rest pose
            SkinPoint follow;     // the representative's skinning: the goal in every pose
            // How freely it swings away from that goal: 0 where the garment is held (its top),
            // 1 at the hem.
            float freedom = 0.0f;
            float mass = 0.0f;  // kilograms: its share of the garment's area
            bool  held = false; // moves with the body, not simulated
            // The held point it hangs from and the distance along the garment to it: it may
            // come no farther (a long-range attachment, so the garment never stretches).
            uint32_t anchor = 0;
            float    hang = 0.0f;
        };

        // A capsule around `node`: a segment to `end`'s origin, or (with `end` -1) a capsule in
        // the node's own frame from `offset` to `tail` (equal for a sphere), as VRM colliders are.
        struct Collider
        {
            int       node = -1;
            int       end = -1;
            glm::vec3 offset{0.0f};
            glm::vec3 tail{0.0f};
            float     radius = 0.1f;
        };

        ClothRig() = default;
        // Finds the loose garment vertices and builds their proxy. Empty when the model has none.
        static ClothRig build(SkinnedModel const &model, SkinSurface const &skin);

        bool empty() const { return d_proxies.empty(); }
        size_t size() const { return d_proxies.size(); }
        uint32_t paletteBase() const { return d_base; }
        std::span<gfx::ClothInfluence const> influences() const { return d_influences; }
        gfx::ClothInfluence const *influence(uint32_t vertex) const;
        std::vector<Proxy> const &proxies() const { return d_proxies; }
        std::vector<Collider> const &colliders() const { return d_colliders; }
        size_t boundVertices() const;
        std::span<float const> clearance() const { return d_clearance; }
        // The largest distance at rest between a bound vertex and how the proxy moves it, metres.
        float restError() const { return d_restError; }
        // Appends the proxy's matrices at rest to `palette` (for rest lengths and diagnostics).
        void writeRestJoints(SkinnedModel const &model, std::vector<glm::mat4> &palette) const;
        // Appends the proxy's matrices for `positions` and `turns` (as ClothSim gives them) to
        // a palette that already holds the model's joints. Each proxy starts from its
        // representative's pose matrix, turns about the representative's skinned position as the
        // garment around it turned, and moves to its point: so it follows the body, and the
        // simulation's swing and folds are extra.
        void writeJoints(
            SkinnedModel const &model,
            std::span<glm::mat4 const> posePalette,
            std::span<glm::vec3 const> positions,
            std::span<glm::quat const> turns,
            std::vector<glm::mat4> &palette) const;

    private:
        friend class ClothSim;

        static void addBends(ClothRig &rig);
        static void addLayers(ClothRig &rig);
        static void blendAround(ClothRig &rig);
        std::vector<std::vector<uint32_t>> neighbourhoods(size_t hops) const;
        static void weigh(ClothRig &rig);
        static void hang(ClothRig &rig);

        struct Link
        {
            uint32_t first = 0;
            uint32_t second = 0;
            float    length = 0.0f;
        };

        std::vector<Proxy> d_proxies;
        std::vector<Link>  d_links;
        std::vector<Link>  d_bends;  // across a point: resist folding
        std::vector<Link>  d_layers; // to an overlapping layer
        // Per point: the points its skin follows, with weights (see blendAround).
        std::vector<std::vector<std::pair<uint32_t, float>>> d_blend;
        std::vector<std::array<uint32_t, 3>>                 d_triangles;
        // per model vertex; unbound has zero weights
        std::vector<gfx::ClothInfluence>                     d_influences;
        std::vector<Collider>                                d_colliders;
        // Per proxy and collider: the share of the collider's radius it keeps apart at rest, so a
        // garment modelled overlapping its colliders is not pushed out standing still.
        std::vector<float> d_clearance;
        uint32_t           d_base = 0;
        float              d_restError = 0.0f;
};

// One character's cloth state for its ClothRig; allocate it while the model loads, then solve it
// with each pose. Simulated with XPBD in small substeps (Macklin et al. 2016, 2019): inextensible
// edges, soft bending, long-range tethers to the held top, a weak drive towards the animated
// shape, air drag on the triangles, and body capsules and the ground with friction.
class ClothSim
{
    std::vector<glm::vec3> d_positions; // metres after the root fix
    // The simulation, in the world: positions, velocities, and last step's animated goals and
    // body capsules (substeps move between those and this frame's). Empty until the first step
    // with time passing, and after a reset.
    std::vector<glm::vec3> d_world;
    std::vector<glm::vec3> d_velocity;
    std::vector<glm::vec3> d_goal;
    std::vector<Capsule>   d_capsules;
    std::vector<glm::vec3> d_shown; // where the skin puts each point (see show)
    std::vector<glm::quat> d_turns; // and how the garment turned around it, in the model

    public:
        ClothSim() = default;
        explicit ClothSim(ClothRig const &rig);

        void reset(ClothRig const &rig);
        bool empty() const { return d_positions.empty(); }

        // Solves the garment for this pose. With `dt` zero it takes the skinned shape, pushed out
        // of the body and the ground (a static fit, for checks and the first frame); with `dt`
        // above zero it simulates from the last step. `palette` holds the model joints (the
        // result of computePalette, before the proxy matrices are appended); `nodes` are the bone
        // transforms in metres after the root fix (posedNodes); `placement` takes those metres
        // into the world (the character's position, facing and lean), so momentum is kept in
        // the world and a turn swings the hem.
        void update(
            ClothRig const &rig,
            SkinnedModel const &model,
            std::span<glm::mat4 const> palette,
            std::span<glm::mat4 const> nodes,
            glm::mat4 const &placement = glm::mat4(1.0f),
            float dt = 0.0f);
        void writeJoints(
            ClothRig const &rig,
            SkinnedModel const &model,
            std::span<glm::mat4 const> posePalette,
            std::vector<glm::mat4> &palette) const;
        std::span<glm::vec3 const> positions() const { return d_positions; }

    private:
        void show(ClothRig const &rig, std::span<glm::vec3 const> goal);
        // Pushes d_positions out of the body and the ground, keeping the links' lengths.
        void fit(ClothRig const &rig, std::span<Capsule const> capsules);
        void simulate(
            ClothRig const &rig,
            std::span<glm::vec3 const> goal,
            std::span<Capsule const> capsules,
            glm::vec3 const &up,
            float ground,
            float dt);
};

// Diagnostics: how many simulated proxy points are inside the body colliders and the deepest one,
// in metres.
struct ClothPenetration
{
    size_t points = 0;
    float  deepest = 0.0f;
};

ClothPenetration clothPenetration(
    ClothRig const &rig,
    SkinnedModel const &model,
    std::span<glm::mat4 const> nodes,
    std::span<glm::vec3 const> positions);

} // namespace grphx

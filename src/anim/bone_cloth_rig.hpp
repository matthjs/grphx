#pragma once

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace grphx
{

struct SkinnedModel;
class SkinSurface;

// The cloth of a garment's bone chains (a skirt's or coat's VRM spring chains), built while a
// model loads: a point at each joint and at the end of each strand, linked down the strands and
// across to the neighbouring strands (structure, shear and bending), each tethered to its
// strand's root, with triangles for the air and capsules fitted to the body. BoneCloth simulates
// it and turns the bones to it, so the garment keeps the artist's skin weights: its layers and
// seams move together (Magica Cloth's BoneCloth, the anime-game standard).
class BoneClothRig
{
    public:
        struct Point
        {
            int       node = -1;      // the joint at this point, or (with `end`) the last joint
            bool      end = false;    // the strand's end: `tail` in the last joint's frame
            glm::vec3 tail{0.0f};
            glm::vec3 rest{0.0f};     // metres after the root fix, in the rest pose
            float     radius = 0.0f;  // metres
            float     freedom = 0.0f; // 0 at the strand's root to 1 kHemDepth down it
            float     mass = 0.0f;    // kilograms: its share of the garment's area
            uint32_t  anchor = 0;     // the strand's root
            float     hang = 0.0f;    // how far from the root it may get: the strand between
            // The points beside it on the neighbouring strands (-1: none), for the twist: with
            // both, the direction across is taken between them, the same for each strand.
            std::array<int, 2> sides{-1, -1};
            bool               held = false; // the root: moves with the body
        };

        struct Link
        {
            uint32_t first = 0;
            uint32_t second = 0;
            float    length = 0.0f;
        };

        // A capsule around `node`: a segment to `end`'s origin, or (with `end` -1) a capsule in
        // the node's own frame from `offset` to `tail` (equal for a sphere), as VRM colliders are.
        struct Collider
        {
            int       node = -1;
            int       end = -1;
            glm::vec3 offset{0.0f};
            glm::vec3 tail{0.0f};
            float     radius = 0.1f; // metres
        };

        BoneClothRig() = default;
        // Finds the garment chains (spring chains that are neither hair nor soft tissue) and
        // builds their cloth. Empty when the model has none.
        static BoneClothRig build(SkinnedModel const &model, SkinSurface const &skin);

        bool empty() const { return d_points.empty(); }
        size_t size() const { return d_points.size(); }
        // Whether this rig moves the joints of spring chain `chain` (SpringBones leaves them).
        bool covers(size_t chain) const { return chain < d_chains.size() and d_chains[chain]; }
        std::span<Point const> points() const { return d_points; }
        std::span<std::vector<uint32_t> const> strands() const { return d_strands; }
        // Per strand: the bone it hangs from, and that bone's up at rest in its own frame (to
        // tell how far the body is tipped from upright).
        std::span<std::pair<int, glm::vec3> const> hangsFrom() const { return d_hangsFrom; }
        std::span<Link const> structure() const { return d_structure; } // down the strands
        std::span<Link const> across() const { return d_across; }       // between strands
        std::span<Link const> shear() const { return d_shear; }
        std::span<Link const> bending() const { return d_bending; } // down the strands
        std::span<Link const> bendingAcross() const { return d_bendingAcross; }
        std::span<std::array<uint32_t, 3> const> triangles() const { return d_triangles; }
        std::span<Collider const> colliders() const { return d_colliders; }
        // Per point and collider: the share of their combined radius kept apart at rest, so a
        // garment modelled overlapping the body is not pushed out standing still.
        std::span<float const> clearance() const { return d_clearance; }

    private:
        std::vector<Point>                     d_points;
        std::vector<std::vector<uint32_t>>     d_strands; // points from root to end
        std::vector<std::pair<int, glm::vec3>> d_hangsFrom;
        std::vector<Link>                      d_structure;
        std::vector<Link>                      d_across;
        std::vector<Link>                      d_shear;
        std::vector<Link>                      d_bending;
        std::vector<Link>                      d_bendingAcross;
        std::vector<std::array<uint32_t, 3>>   d_triangles;
        std::vector<Collider>                  d_colliders;
        std::vector<float>                     d_clearance;
        std::vector<bool>                      d_chains;

        void addStrands(SkinnedModel const &model);
        void linkAcross(SkinnedModel const &model);
        void weigh();
        void fitColliders(SkinnedModel const &model, SkinSurface const &skin);
};

} // namespace grphx

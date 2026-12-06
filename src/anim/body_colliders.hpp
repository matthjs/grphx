#pragma once

#include <glm/glm.hpp>

#include <vector>

namespace grphx
{

struct SkinnedModel;

// A line segment with a radius: the shape body colliders are made of.
struct Capsule
{
    glm::vec3 start{0.0f};
    glm::vec3 end{0.0f};
    float     radius = 0.0f;
};

// Which surface of a point cloud around a bone a capsule follows.
enum class Surface
{
    Innermost, // the skin: clothing skinned to the same bone lies further out
    Outermost, // the clothes: what hair hanging over the body rests on
};

glm::vec3 closestPoint(Capsule const &capsule, glm::vec3 point);

// How far `point` is from the segment `from`-`to`.
float distanceToSegment(glm::vec3 point, glm::vec3 from, glm::vec3 to);

// The largest scale factor of a transform's axes.
float maxScale(glm::mat4 const &matrix);

// The radius of a capsule around `axis` fitted to one surface of `cloud`: per direction from the
// axis (bins along it and around it) only the nearest or farthest point counts. Returns that
// radius at the given share of the bins.
float surfaceRadius(
    std::vector<glm::vec3> const &cloud, Capsule const &axis, Surface surface, float coverage);

// Long hair falls over the shoulders, back and arms, but many models give it only head
// colliders, so it sinks into the body. Fits capsules to the upper body (over the clothes, as
// a physics asset generated from the mesh would) and adds them to every hair chain. Hair
// authored closer than that keeps its rest-pose overlap (measureRestClearance).
void fitHairColliders(SkinnedModel &model);

} // namespace grphx

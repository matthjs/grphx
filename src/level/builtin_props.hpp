#pragma once

#include "gfx/mesh.hpp"
#include "level/level_desc.hpp"
#include "physics/physics.hpp"

#include <glm/glm.hpp>

#include <optional>
#include <string>
#include <vector>

namespace grphx
{

// A prop whose mesh is made in C++ (see LevelObject::asset): its mesh and collision, in its own
// space before the object's transform.
struct BuiltinProp
{
    gfx::MeshData          mesh;
    JPH::ShapeRefC         shape; // Collision::Shape; none for props without one
    std::vector<glm::vec3> hull;  // Collision::Hull: the points to wrap
};

// The prop an object of type Builtin names; none for an unknown name.
std::optional<BuiltinProp> buildBuiltin(LevelObject const &object);
// Whether the prop depends on the object's colour, finish or height, so it can't be shared.
bool builtinTakesParameters(std::string const &asset);

} // namespace grphx

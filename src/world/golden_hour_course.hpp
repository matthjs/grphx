#pragma once

#include "world/course_layout.hpp"
#include "world/terrain.hpp"

namespace grphx
{

// The Golden Hour course: an ancient sanctuary in ruins, from a paved way over a broken bridge
// across the lake in `terrain` and up a collapsed stair to a temple on the hill. Photoscanned
// models, plants and stone textures (tools/fetch_assets.py), at golden hour.
CourseLayout goldenHourCourse(Terrain const &terrain);

} // namespace grphx

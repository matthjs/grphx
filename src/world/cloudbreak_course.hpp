#pragma once

#include "world/course_layout.hpp"
#include "world/terrain.hpp"

namespace grphx
{

// The Cloudbreak course, in the bowl `terrain` (its lake included): stepping stones across the
// lake, a reflecting hall, a foundry, floating sky stairs and a neon summit, while the sun sets.
CourseLayout cloudbreakCourse(Terrain const &terrain);

} // namespace grphx

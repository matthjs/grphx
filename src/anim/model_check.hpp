#pragma once

#include "anim/vrm.hpp"

#include <string>

namespace grphx
{

// Checks the models a name refers to (see findModels; "all" for every one), and each variant of
// their overrides, for what breaks them in the game: bone weights, the humanoid bone table, the
// face expressions the game uses, the size budget, and, while playing the game's clips on the
// model, stretched skin, parts in the ground, and hair or skirts that sink into the body, the
// ground, or jitter. Prints a report per model and, for several, a table of problems per model
// and clip. Returns the number of problems, or -1 if no model matched.
int checkModels(std::string const &name, GarmentMotion garments);

} // namespace grphx

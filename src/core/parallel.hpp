#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

namespace grphx
{

// Runs body(begin, end) over [0, count), split into one contiguous range per CPU core.
// Returns when every range is done. For heavy, independent work only (e.g. world generation):
// it starts its threads per call.
inline void parallelFor(size_t count, std::function<void(size_t, size_t)> const &body)
{
    size_t const workers = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, count);
    size_t const range = (count + workers - 1) / workers;

    std::vector<std::jthread> threads; // join when going out of scope
    for (size_t begin = range; begin < count; begin += range)
        threads.emplace_back(body, begin, std::min(count, begin + range));
    body(0, std::min(count, range)); // the calling thread takes the first range
}

} // namespace grphx

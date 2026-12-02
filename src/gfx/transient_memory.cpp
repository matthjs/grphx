#include "gfx/transient_memory.hpp"

#include "core/log.hpp"

#include <algorithm>
#include <numeric>

namespace grphx::gfx
{

namespace
{

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

std::pair<std::string, std::string> orderedPair(std::string first, std::string second)
{
    if (second < first)
        std::swap(first, second);
    return {std::move(first), std::move(second)};
}

} // namespace

TransientMemory::TransientMemory(Context &context) :
    d_context(context)
{}

TransientMemory::~TransientMemory()
{
    destroy();
}

void TransientMemory::add(char const *name, ImageSpec const &spec, Image &target)
{
    d_entries.push_back({name, spec, &target, d_context.memoryRequirements(spec)});
}

// Two images may share memory once a frame showed they are never alive together.
bool TransientMemory::share(Entry const &first, Entry const &second) const
{
    return d_enabled and d_learned and
        not d_together.contains(orderedPair(first.name, second.name));
}

// First fit, largest image first: each image goes at the lowest offset where it overlaps no
// image it may not share with. Images that need different memory types get separate groups.
void TransientMemory::place()
{
    std::vector<uint32_t> groupTypes;
    for (Entry &entry : d_entries)
    {
        auto const found = std::ranges::find(groupTypes, entry.requirements.memoryTypeBits);
        entry.group = static_cast<size_t>(found - groupTypes.begin());
        if (found == groupTypes.end())
            groupTypes.push_back(entry.requirements.memoryTypeBits);
    }

    std::vector<size_t> order(d_entries.size());
    std::ranges::iota(order, size_t{0});
    std::ranges::sort(
        order,
        [&](size_t first, size_t second)
        { return d_entries[first].requirements.size > d_entries[second].requirements.size; });

    std::vector<size_t> placed;
    for (size_t const idx : order)
    {
        Entry &entry = d_entries[idx];
        VkDeviceSize const alignment = entry.requirements.alignment;
        auto const fits = [&](VkDeviceSize offset)
        {
            for (size_t const other : placed)
            {
                Entry const &existing = d_entries[other];
                bool const overlaps = existing.group == entry.group and
                    offset < existing.offset + existing.requirements.size and
                    existing.offset < offset + entry.requirements.size;
                if (overlaps and not share(entry, existing))
                    return false;
            }
            return true;
        };
        // Candidates: the start, and right after each placed image of the group.
        VkDeviceSize best = alignUp(0, alignment);
        if (not fits(best))
        {
            best = ~VkDeviceSize{0};
            for (size_t const other : placed)
            {
                Entry const &existing = d_entries[other];
                VkDeviceSize const candidate =
                    alignUp(existing.offset + existing.requirements.size, alignment);
                if (existing.group == entry.group and candidate < best and fits(candidate))
                    best = candidate;
            }
        }
        entry.offset = best;
        placed.push_back(idx);
    }
}

void TransientMemory::create()
{
    place();
    size_t const groups = std::ranges::max(
                              d_entries,
                              {},
                              [](Entry const &entry) { return entry.group; })
                              .group +
        1;
    d_size = 0;
    d_separate = 0;
    for (size_t group = 0; group != groups; ++group)
    {
        VkMemoryRequirements combined{.size = 0, .alignment = 1, .memoryTypeBits = ~0u};
        for (Entry const &entry : d_entries)
        {
            if (entry.group != group)
                continue;
            combined.size = std::max(combined.size, entry.offset + entry.requirements.size);
            combined.alignment = std::max(combined.alignment, entry.requirements.alignment);
            combined.memoryTypeBits &= entry.requirements.memoryTypeBits;
            d_separate += entry.requirements.size;
        }
        d_memory.push_back(d_context.allocateShared(combined));
        d_size += combined.size;
    }
    for (Entry &entry : d_entries)
        *entry.target = d_context.createImageAt(entry.spec, d_memory[entry.group], entry.offset);

    // Which images overlap which: the render graph orders their uses as if they were one.
    d_aliases.assign(d_entries.size(), {});
    for (size_t first = 0; first != d_entries.size(); ++first)
    {
        for (size_t second = 0; second != d_entries.size(); ++second)
        {
            Entry const &a = d_entries[first];
            Entry const &b = d_entries[second];
            if (first != second and a.group == b.group and
                a.offset < b.offset + b.requirements.size and b.offset < a.offset + a.requirements.size)
                d_aliases[first].push_back(b.target->image);
        }
    }
    log::info(
        "Transient images: {:.1f} MB in shared memory ({:.1f} MB without sharing)",
        static_cast<double>(d_size) / (1024.0 * 1024.0),
        static_cast<double>(d_separate) / (1024.0 * 1024.0));
}

void TransientMemory::destroy()
{
    for (Entry &entry : d_entries)
        d_context.destroyImage(*entry.target);
    for (VmaAllocation &memory : d_memory)
        d_context.freeShared(memory);
    d_entries.clear();
    d_memory.clear();
    d_aliases.clear();
}

bool TransientMemory::learn(std::span<std::pair<char const *, char const *> const> together)
{
    bool conflict = false;
    for (auto const &[first, second] : together)
    {
        if (not d_together.insert(orderedPair(first, second)).second)
            continue;
        // Newly known: a problem if the two currently overlap in memory.
        for (size_t idx = 0; idx != d_entries.size(); ++idx)
        {
            if (d_entries[idx].name != first)
                continue;
            for (size_t other = 0; other != d_entries.size(); ++other)
                if (d_entries[other].name == second and
                    std::ranges::contains(d_aliases[idx], d_entries[other].target->image))
                    conflict = true;
        }
    }
    bool const first = not d_learned;
    d_learned = true;
    return conflict or (first and d_enabled);
}

std::span<VkImage const> TransientMemory::aliases(VkImage image) const
{
    auto const found = std::ranges::find_if(
        d_entries, [image](Entry const &entry) { return entry.target->image == image; });
    if (found == d_entries.end() or d_aliases.empty())
        return {};
    return d_aliases[static_cast<size_t>(found - d_entries.begin())];
}

} // namespace grphx::gfx

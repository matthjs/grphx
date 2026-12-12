#pragma once

#include "gfx/context.hpp"

#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace grphx::gfx
{

// Frame-local images that are never alive at the same time share memory (aliasing). Which
// images are alive together is learned from the render graph's frames; until a frame has shown
// it, every image gets memory of its own.
class TransientMemory
{
    struct Entry
    {
        std::string           name;
        ImageSpec             spec;
        Image                *target = nullptr;
        VkMemoryRequirements  requirements{};
        size_t                group = 0;  // images in one group share an allocation
        VkDeviceSize          offset = 0; // within it
    };

    Context                                       &d_context;
    std::vector<Entry>                             d_entries;
    std::vector<VmaAllocation>                     d_memory; // one per group
    std::vector<std::vector<VkImage>>              d_aliases; // per entry: images overlapping it
    std::set<std::pair<std::string, std::string>>  d_together; // ever alive at the same time
    bool                                           d_enabled = true;
    bool                                           d_learned = false;
    VkDeviceSize                                   d_size = 0; // all allocations together
    VkDeviceSize                                   d_separate = 0; // without sharing

    public:
        explicit TransientMemory(Context &context);
        ~TransientMemory();
        TransientMemory(TransientMemory const &) = delete;
        TransientMemory &operator=(TransientMemory const &) = delete;

        // Declares an image; create() places all declared images and makes them.
        void add(char const *name, ImageSpec const &spec, Image &target);
        void create();
        // Destroys the images and their memory, and forgets the declarations.
        void destroy();
        // Learns which images a frame keeps alive together (by name). True if the images must be
        // placed again before that frame runs: two of them share memory now, or this is the
        // first frame to show which may.
        bool learn(std::span<std::pair<char const *, char const *> const> together);
        // The other images whose memory overlaps this one's.
        std::span<VkImage const> aliases(VkImage image) const;

        // Off: every image gets memory of its own. Takes effect at the next create().
        void setEnabled(bool enabled) { d_enabled = enabled; }
        // The first graph with aliasing enabled is discarded after learning lifetimes.
        bool planning() const { return d_enabled and not d_learned; }
        bool enabled() const { return d_enabled; }
        VkDeviceSize size() const { return d_size; }
        VkDeviceSize separateSize() const { return d_separate; }

    private:
        bool share(Entry const &first, Entry const &second) const;
        VkImage imageNamed(char const *name) const;
        void place();
};

} // namespace grphx::gfx

#include "gfx/metal_fx.hpp"

namespace grphx::gfx
{

// MetalFX only exists on macOS; everywhere else this is a stub that reports it as unavailable.
struct MetalFx::Impl
{
};

MetalFx::MetalFx(Context &) :
    d_impl(std::make_unique<Impl>())
{
    d_status = "MetalFX needs macOS";
}

// Nothing here can throw during shutdown; there is no Metal counterpart.
// NOLINTNEXTLINE(bugprone-exception-escape)
MetalFx::~MetalFx() = default;

bool MetalFx::supportsRenderScale(MetalFxMode, float) const
{
    return false;
}

bool MetalFx::prepare(Image const &, Image const &, Image const *, Image const &, MetalFxMode)
{
    return false;
}

void MetalFx::release()
{
}

ExternalSubmission MetalFx::schedule(MetalFxFrame const &)
{
    return {};
}

} // namespace grphx::gfx

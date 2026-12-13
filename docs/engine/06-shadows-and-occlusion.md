# 6. Shadows and occlusion

Where light does *not* arrive. Sunlight comes from one direction, so blocking it is a visibility
test along that direction (shadow maps). Sky light comes from the whole hemisphere, so blocking it
is a fraction of that hemisphere (ambient occlusion). Covers cascaded shadow maps, screen-space AO,
and how sky light and occlusion are combined.

<img src="images/debug-shadows.jpg" width="49%"> <img src="images/debug-ao.jpg" width="49%">

*Debug views 3 and 4. Left: sun shadows, tinted by cascade (red, green, blue, yellow from near to
far). Right: ambient occlusion; grass blades darken each other and the ground under the spheres.*

## 6.1 Cascaded shadow maps (`computeCascades`, `recordShadowPass`, `shadows.slang`)

**Shadow map:** render depth from the light with an orthographic projection (the sun's rays are
parallel). A point is shadowed if its depth from the sun exceeds the stored depth.

**Cascades.** One map can't resolve both nearby and distant shadows, so the 160 m view range is
split into 4 slices, each with its own 2048² map (2048 × 2048 texels). Under perspective, on-screen
size falls as $1/d$, so geometric (logarithmic) splits keep shadow texels roughly the size of screen
pixels. Pure logarithmic splits make the first cascade tiny, so they are blended with uniform ones
($n$ = 0.1 m, $D$ = 160 m):

```math
d_i = \operatorname{mix}\Big(n + (D - n)\tfrac{i}{4},\ n\,(D/n)^{i/4},\ 0.8\Big)
```

![Cascade splits](images/cascades.svg)

**Stability.** Each cascade is fitted to a bounding sphere of its slice (rotation-invariant size),
and its centre is snapped to whole texels in light space. Otherwise shadow edges shimmer as the
camera moves.

**Shadow acne** (a surface self-shadowing due to depth quantisation) is avoided with slope-scaled
depth bias at render time (stored depth pushed away, more for surfaces steep to the light) and a
1.5-texel normal offset at lookup (the lookup point moved along the normal).

**Filtering.** Hardware comparison sampling bilinearly blends 2×2 depth tests; near cascades average
a 3×3 grid of these (**PCF**, percentage-closer filtering). At the default one-texel spacing
each axis spans four texels with weights $[1-f, 1, 1, f]$, where $f$ is the fractional texel
position. One bilinear lookup can represent each adjacent pair by sampling at the second
weight divided by the pair's total weight. Combining both axes takes four comparisons with
bilinear filtering instead of nine. Custom nonzero spacing keeps the original grid.
The last 15% of the range fades out.
The result is multiplied by the cloud shadow (ch. 5).

**Depth format.** The map stores 32-bit float depth by default. The dev panel can switch it to
16-bit (`ShadowDepth`), which halves its memory (80 MB to 40 MB) and the bandwidth of drawing it.
The orthographic depth is linear, so 16 bits give steps of a few millimetres over a cascade's
depth range, and the constant part of the depth bias (counted in steps of the format) covers them.
GPUs that can't filter 16-bit depth keep 32 bits.

**Staggered updates.** Distant shadows barely change from one frame to the next, so, as many
open-world engines do, the far cascades are redrawn less often (`shadowLayersDue`): the first
cascade and the character map every frame, the second every 2nd frame, and the outer two every
4th frame in turn. That is 2 of the 4 cascades per frame instead of 4. Receivers use the matrix each
cascade was last drawn with. Where an older cascade no longer reaches a point, the lookup moves on
to the next, coarser one. A cascade is redrawn at once when the camera has moved more than a
quarter of its radius away. All of them are redrawn after a frame without shadows, or when the
shadow distance or the character map setting changes. The cost is that things moving in the far
cascades show up to 3 frames late, which isn't visible at that distance. The dev panel can turn
it off.

**Character shadow map.** The first cascade spans several metres, so a texel is about a
centimetre: too coarse for clothing over a body, where a hem a few centimetres from the leg casts
a stair-stepped, swimming shadow and the normal offset lets light leak under it. As in many
engines (per-object or inset shadows), animated characters get their own map: a fifth layer of the
shadow map array, fitted each frame to the bounding sphere of every skinned mesh (with a margin for
motion) and snapped to whole texels. A person then gets texels of about a millimetre. Characters
cast only into this layer, the cascades hold everything else, and every receiver multiplies the
two. In light space the map covers the characters' whole silhouette, so it also contains their
shadow on the ground; receivers beyond its far plane are compared at the far plane, where only
what a character covers is stored.

With texels this small the filter can be wide and smooth: 16 comparison taps on a Poisson disk
(points spread evenly without a grid pattern), radius set in metres, rotated per point and per
frame so the remaining pattern becomes noise that TAA averages away. It can be switched off in the
dev panel, which puts the characters back in the cascades.

## 6.2 Ambient occlusion (`ambient_occlusion.slang`)

**AO** is the fraction of the hemisphere above a point that is blocked; visibility = 1 − AO. It is
estimated from the depth buffer only (**screen space**), at half resolution. Positions are
reconstructed with $(VP)^{-1}$. The normal is the one the scene pass shaded with: interpolated
across each triangle, stored octahedrally in the motion target's spare two channels. A normal
rebuilt from depth (cross products of neighbouring position differences) is flat per triangle,
so on a low-poly mesh the hemisphere, and with it the occlusion, would jump at every triangle
edge. That one remains the fallback for surfaces that store none (grass blades, whose shading
normals lean towards the sky).

**SSAO** (default). 6 cosine-weighted samples in the hemisphere within radius $R$, rotated per
pixel. A sample is occluded if the depth buffer shows a surface in front of it. Occluders farther
than ~$2R$ are ignored, which prevents halos.

**Visibility bitmask** (Therrien et al. 2023). Horizon-based methods such as GTAO march along a few
screen-space directions (slices) and track, per side, the highest *horizon angle* the depth buffer
reaches. Everything below the horizon counts as blocked, so a thin pole in front of a wall occludes
as if it were a solid slab. The bitmask method marches 3 slices too, but assumes each sample has a
finite **thickness** and marks only the angular sectors it actually covers, in a 32-bit mask.
Visibility is the fraction of unset bits. Thin occluders (grass, poles) then block only their own
sectors.

**Bounce light** (bitmask only): each newly occluded sector contributes the occluder's radiance
(its sunlight and sky light), weighted by its cosine towards the receiver. This gives one extra
diffuse bounce. The occluder normal is packed as two 5-bit octahedral coordinates in the HDR
alpha channel.

AO is upsampled with a depth-aware 3×3 tent filter (weights falling linearly from the centre); taps
are faded out as their relative depth difference goes from 1% to 4%.

## 6.3 Combining sky light (`indirect.slang`)

```math
\text{colour} = L_{sun} + L_{sky,diff}\cdot v + L_{sky,spec}\cdot so + \rho\cdot L_{bounce}
```

$v$ is the AO visibility. Specular reflection samples a narrow cone, so it uses **specular
occlusion** derived from $v$, roughness $r$ and $\mathbf{n}\cdot\mathbf{v}$ (Lagarde 2014):

```math
so = \operatorname{saturate}\left((\mathbf{n}\cdot\mathbf{v} + v)^{2^{-16r - 1}} - 1 + v\right)
```

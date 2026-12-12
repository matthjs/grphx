# 5. Sky, clouds and sky light

Besides the sun, the sky is the scene's light source. Covers how light travels through air and
clouds (participating media), the physical atmosphere, height fog, volumetric clouds, and how the
sky is turned into lighting for surfaces (image-based lighting).

## 5.1 Participating media

Light through air, cloud or water is **absorbed** ($\sigma_a$) and **scattered** ($\sigma_s$),
both per metre; **extinction** $\sigma_t = \sigma_a + \sigma_s$. Transmittance follows
**Beer-Lambert**:

```math
T = e^{-\tau}, \qquad \tau = \int \sigma_t(s)\,ds \ \ (\text{optical depth})
```

A **phase function** $p(\theta)$ is the angular distribution of scattered light (normalised over
the sphere):

- Rayleigh (molecules): $p = \frac{3}{16\pi}(1 + \cos^2\theta)$; $\sigma_s \propto \lambda^{-4}$, so
  blue scatters most.
- Mie (aerosols, Cornette-Shanks, $g = 0.8$) and Henyey-Greenstein (clouds):
  $p_{HG} = \frac{1 - g^2}{4\pi(1 + g^2 - 2g\cos\theta)^{3/2}}$; $g > 0$ is forward-peaked.

**Raymarching** integrates along a ray in steps. **Single scattering** counts light that scatters
exactly once, from the sun towards the eye:

```math
L = \int_0^D T(0, s)\;\sigma_s(s)\,p(\theta)\;T_{sun}(s)\,E_{sun}\; ds
```

Each step uses the closed-form integral for a homogeneous segment of length $\Delta$ (Hillaire),
which stays energy-conserving with few steps:

```math
L \mathrel{+}= T\,\frac{S\,(1 - e^{-\sigma_t\Delta})}{\sigma_t}, \qquad T \mathrel{\times}= e^{-\sigma_t\Delta}
```

($S$ = in-scattered light per metre.)

## 5.2 Atmosphere (`atmosphere.slang`, `sky_luts.slang`)

Physical Earth atmosphere after Hillaire (2020): planet radius 6360 km, atmosphere to 6460 km.
Densities fall exponentially with height, by a factor $e$ per **scale height** (8 km for Rayleigh,
1.2 km for Mie), plus an ozone absorption layer around 25 km. Blue sky follows from Rayleigh's
$\lambda^{-4}$; a low sun is orange because its long path removes the blue.

<img src="images/frame.jpg" width="49%"> <img src="images/sunset.jpg" width="49%">

*The same view with the sun at 48° and at 3° (`--sun-elevation 3`). Only the sun angle changed; sky
colour, cloud tint and the warm light all follow from the atmosphere model.*

Two **lookup tables** (LUTs: textures holding a precomputed function, read instead of computed) are
recomputed each frame by compute shaders:

| LUT | Size | Stores |
| --- | --- | --- |
| Transmittance | 256 × 64 | $T$ from a point (height, zenith angle = angle from straight up) to space; 40 steps |
| Sky view | 192 × 108 | Sky radiance per view direction from the camera; 32 steps |

The sky view integrates single scattering, plus a cheap stand-in for multiple scattering: a constant
fraction (12%) of the scattered sunlight, added isotropically. Without it, the sky near the horizon
and at twilight comes out too dark.

Parameterisations put more texels where values change fastest: $\sqrt{\text{height}}$ for
transmittance, $\sqrt{|\text{elevation}|}$ around the horizon for the sky view. The sky view stores
azimuth (compass direction) relative to the sun over $[0, \pi]$ (symmetric).

Derived lookups: `skyLuminance(dir)`, `sunLight()` (sun irradiance after atmospheric
transmittance), `sunDisk()`. A *stylization* slider boosts saturation for an anime look.

## 5.3 Height fog (`fogAmount`, `lighting.slang`)

Density $\rho(y) = \rho_0 e^{-ky}$. The optical depth along a ray from camera height $y_c$ over
distance $d$, climbing $\Delta y$, has a closed form:

```math
\tau = \rho_0\, e^{-k y_c}\, d\, \frac{1 - e^{-k\Delta y}}{k\Delta y}, \qquad \text{fog} = 1 - e^{-\tau}
```

The surface colour is blended towards the sky colour in the view direction by *fog*.

## 5.4 Volumetric clouds (`clouds.slang`)

Raymarched through a slab at 1.4–3.2 km, at half resolution with 40 steps (24 in the water
reflection, where the blur hides them).

Cloudbreak compresses the layer to 24 m. Noise periods and light steps shrink in proportion,
and extinction increases by the inverse factor to preserve optical depth. Rays can enter from
either side or start inside. Within 400 m below the layer and anywhere above that threshold,
`overlayMain` reconstructs each visible surface from reverse-Z depth and stops the march there.
A surface beyond the layer reuses the half-resolution cloud image. Only surfaces inside
the layer need a second march, with fewer samples for short paths. The overlay multiplies the surface
colour by transmittance and adds the scattered light. Sky pixels skip this pass because the sky
already includes the half-resolution clouds.

**Density.** Large-scale noise (15 km period) thresholded by *coverage*, times a height profile
(flat base, rounded top), eroded by smaller noise, scrolled by wind. The noise is a 64³ tileable
inverted-Worley texture (`gfx/cloud_noise.cpp`; Worley = distance to the nearest random feature
point, giving blobby cells). Each RGBA texel holds the shape and erosion fields in RG and
the next slice's values in BA. One bilinear fetch and a blend along z give a trilinear sample.
The last slice wraps to the first. The sky triangle draws at reverse-Z zero after geometry so
covered pixels can skip sky shading.

**Lighting per step:**

1. Optical depth towards the sun from 4 steps of 220 m; $T_{sun} = e^{-0.012\,\tau_{sun}}$.
2. Phase: a mix of forward ($g = 0.6$) and backward ($g = -0.25$) HG lobes. The forward lobe gives
   the silver lining.
3. Multiple scattering via Wrenninge's octaves:
   $\sum_{o=0}^{2} 0.5^o\, p(\theta, 0.5^o g)\, e^{-0.25^o \cdot 0.012\,\tau_{sun}}$, i.e. weaker,
   more isotropic, less absorbed copies. This is what keeps cloud interiors bright.
4. "Powder" term $1 - e^{-2\cdot0.012\,\tau_{sun}}$: darker edges when lit from behind the viewer.
5. Ambient sky light, increasing with height.

The anime mode replaces this with a two-tone ramp (warm white / lavender shadow), blended by
*stylization*.

Steps start at a per-pixel random offset (interleaved gradient noise, a cheap per-pixel
pseudo-random pattern), trading banding for noise that a small blur removes. Output is (light,
transmittance), composited as `sky · T + light`.

**Cloud shadows.** A 512² top-down map over 6 km: from each ground point, march towards the sun and
store $T$. Sunlight is multiplied by it.

## 5.5 Image-based lighting (`environment.slang`)

Lighting a surface with the whole sky needs the rendering-equation integral over all directions.
grphx precomputes it per frame.

1. **Environment map.** Sky plus clouds above the horizon and sunlit ground below, stored as a 128²
   **octahedral map**: directions are projected onto an octahedron
   $\mathbf{d}/\lVert\mathbf{d}\rVert_1$, then unfolded into a square (upper hemisphere in the inner
   diamond, lower in the corners). This distorts less than a latitude-longitude map and needs one
   texture instead of a cube map's six.

2. **Prefiltered specular.** Mip $m$ stores the environment convolved with (blurred by) the GGX lobe
   of roughness $m/5$. The lobe's shape depends on $\mathbf{v}$ too, which would make the table 4D,
   so it assumes $\mathbf{n} = \mathbf{v} = \mathbf{r}$ and is indexed by $\mathbf{r}$ alone. The
   cost is that reflections at grazing angles aren't stretched as they should be. Computed by Monte
   Carlo with 128 samples drawn from the visible-normal distribution (only microfacet normals the
   viewer can see), restricted to directions above the horizon (bounded VNDF sampling, Eto and
   Tokuyoshi 2023).

3. **Diffuse irradiance as SH.** Irradiance is a low-frequency function of $\mathbf{n}$, so it is
   stored as 9 coefficients of real **spherical harmonics** (the orthonormal basis on the sphere;
   bands $l = 0..2$). Convolution with the clamped cosine is diagonal in SH: band $l$ is scaled by
   $A_0 = \pi$, $A_1 = 2\pi/3$, $A_2 = \pi/4$ (Ramamoorthi and Hanrahan 2001). One workgroup
   projects 2048 samples; its threads then sum their partial results in shared memory (a
   *reduction*).

4. **BRDF LUT** (64², recomputed on shader reload). For each ($\mathbf{n}\cdot\mathbf{v}$, $r$), the
   specular lobe's directional albedo under a white environment. Schlick's Fresnel is linear in
   $F_0$, so the integral splits as $F_0 A + B$, and one table serves every material. The third
   channel holds the sheen's directional albedo.

**Split-sum approximation** (Karis 2013): the specular integral is approximated by a product of two
integrals, each precomputed above:

```math
\int L(\mathbf{l})\, f(\mathbf{l}, \mathbf{v})\, (\mathbf{n}\cdot\mathbf{l})\, d\omega
\approx \text{prefiltered}(\mathbf{r}, r)\cdot(F_0 A + B)
```

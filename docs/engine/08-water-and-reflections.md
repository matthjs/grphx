# 8. Water and reflections

Water reflects, refracts, moves and reacts to the player, which makes it the most involved surface
in grphx. Covers planar reflections (also used by the mirror), FFT ocean waves, interactive
ripples, and the water shader that combines them.

## 8.1 Planar reflections (`recordReflection`, `waterReflectionCamera`)

A flat mirror shows the scene as seen from the eye reflected through the mirror plane. grphx
renders the scene a second time from that mirrored camera into a texture, which the mirror or
water then samples.

The mirrored camera sits *behind* the mirror, so it also sees geometry on the wrong side of it:
the back of the mirror frame, or terrain under the water. Anything behind the plane must be
clipped. The trick is to make the mirror plane the camera's near plane:

- **Mirror:** an off-axis frustum (apex at the mirrored eye, not centred on the view axis) whose
  near plane is exactly the mirror rectangle.
- **Lake:** the camera is mirrored below the water level, and the projection's near plane is tilted
  to lie in the water surface. This is **oblique near-plane clipping** (Lengyel 2005). Clipping
  keeps points with depth ≥ 0, and depth is computed from one row of $P$. Replacing that row by
  $P_3 - \mathbf{C}/a$, for a clip plane $\mathbf{C}$ in view space, makes "depth = 0" coincide with
  the plane while x and y stay untouched. The scale $a$ is chosen so depth stays non-negative over
  the whole frustum (grphx adapts this to infinite reverse-Z).

Both use a mirrored `SceneData` and share the main view's lighting functions. Reflection
entry points write a single colour attachment. They skip the previous pose, motion vectors
and separate indirect lighting outputs. The mirror discards depth after drawing. The water
reflection keeps depth for ray hits and uses a half-resolution colour image with a mip chain
so rough water can read a blurred version.

## 8.2 FFT ocean waves (`waves.slang`, `wave_simulation.*`)

After Tessendorf (2001). The sea surface is modelled as a Gaussian random field: a sum of
sinusoids with random amplitudes and phases, where the expected energy at each wavelength and
direction follows a spectrum measured on real seas. The sum is evaluated on a grid with an inverse
FFT.

**Fourier recap.** A periodic field on an $L \times L$ tile sampled on an $N \times N$ grid is
exactly a sum of complex sinusoids:

```math
h(\mathbf{x}) = \sum_{\mathbf{k}} \hat h(\mathbf{k})\, e^{i\mathbf{k}\cdot\mathbf{x}}, \qquad
\mathbf{k} = \tfrac{2\pi}{L}(m, n),\ \ m, n \in \{-\tfrac N2, \dots, \tfrac N2 - 1\}
```

$|\hat h(\mathbf{k})|$ is the amplitude and $\arg \hat h(\mathbf{k})$ the phase of each wave.
Useful properties:

- $h$ is real iff $\hat h(-\mathbf{k}) = \overline{\hat h(\mathbf{k})}$ (Hermitian symmetry).
- Differentiation becomes multiplication: $\widehat{\partial_x h} = i k_x \hat h$. Slopes and other
  derivatives cost one extra transform each, with no finite differences.
- The **FFT** evaluates the sum at all $N^2$ points in $O(N^2 \log N)$ instead of $O(N^4)$; a 2D
  transform is 1D transforms along rows, then columns.

Spherical harmonics (ch. 5) play the same role on the sphere.

### Dispersion

The wave vector $\mathbf{k}$ points along the direction of travel, with $k = 2\pi/\lambda$. In deep
water (deeper than about half a wavelength), gravity waves oscillate at

```math
\omega(k) = \sqrt{g k},
```

so their phase speed $\omega/k = \sqrt{g/k}$ grows with wavelength: long waves outrun short ones.
This **dispersion** is what makes the surface look like water. Wave groups form and dissolve
instead of the whole pattern sliding rigidly.

Frequencies are rounded to multiples of $2\pi/200\,$s. The animation then repeats exactly every
200 s, so the time can wrap and the phase $\omega t$ never loses float precision.

### Spectrum: which waves, how strong

**JONSWAP** (Hasselmann et al. 1973) is a fit to North Sea measurements of the energy density per
angular frequency, for wind speed $U$ and **fetch** $F$ (the distance the wind has blown over open
water):

```math
S(\omega) = \underbrace{\frac{\alpha g^2}{\omega^5}}_{\text{high-}\omega\text{ tail}}
\underbrace{\exp\left(-\frac54\Big(\frac{\omega_p}{\omega}\Big)^4\right)}_{\text{low-}\omega\text{ cut-off}}
\underbrace{\gamma^{\,r}}_{\text{peak boost}},\qquad
r = \exp\left(-\frac{(\omega - \omega_p)^2}{2\sigma^2\omega_p^2}\right)
```

- **Peak** $\omega_p = 22\,(g^2/UF)^{1/3}$: the frequency the wind drives most. Stronger wind or
  longer fetch moves it to lower frequencies, i.e. longer waves.
- **Low-frequency cut-off:** waves much faster than the wind can't be fed by it, so energy drops
  sharply below $\omega_p$.
- **$\omega^{-5}$ tail:** short waves are saturated (they break once steep enough), so their energy
  falls off as a power law.
- **$\gamma = 3.3$ peak boost:** a young, fetch-limited sea is more sharply peaked than a fully
  developed one. $\sigma$ (0.07 below the peak, 0.09 above) sets the width of that boost.
- **$\alpha = 0.076\,(U^2/Fg)^{0.22}$:** overall energy scale.

On a small lake the fetch is short, so the waves stay short and choppy even in strong wind.

**Directional spreading** (Donelan-Banner) $\propto \operatorname{sech}^2(\beta\theta)$, with
$\theta$ the angle to the wind. Waves near the peak frequency travel almost straight downwind
(large $\beta$); shorter and longer ones spread wider.

**Initial amplitudes.** The spectrum is a density over $(\omega, \theta)$; the grid is uniform in
$\mathbf{k}$, so it is converted with the Jacobian ($d\omega/dk = g/2\omega$, and $1/k$ from polar
to Cartesian). Each grid cell then gets a complex Gaussian amplitude whose variance is the energy in
that cell:

```math
h_0(\mathbf{k}) = \frac{\xi_1 + i\xi_2}{\sqrt2}\sqrt{S(\mathbf{k})\,\Delta k^2},\qquad \xi_j \sim \mathcal N(0, 1)
```

A complex Gaussian has a uniformly random phase, so every wave starts at a random point of its
cycle. This is recomputed only when the wind changes.

### Time evolution

Each Fourier component is an independent wave that only rotates its phase over time:

```math
h(\mathbf{k}, t) = h_0(\mathbf{k})e^{i\omega t} + \overline{h_0(-\mathbf{k})}\,e^{-i\omega t}
```

The two terms are waves travelling along $+\mathbf{k}$ and $-\mathbf{k}$. Together they satisfy
Hermitian symmetry, so the spatial field is real.

### Derived fields

All are obtained by multiplying the spectrum (differentiation and related operators):

| Field | Spectrum | Use |
| --- | --- | --- |
| height | $h$ | vertical displacement |
| horizontal displacement | $-i\frac{\mathbf{k}}{k}h$ | choppiness |
| slopes | $i\mathbf{k}h$ | normals |
| displacement derivatives | $\frac{k_x k_x}{k}h,\ \ldots$ | foam |

**Choppiness.** Water particles in a real wave move in circles, not just up and down (Gerstner
waves). Moving each grid point horizontally towards the nearby crest reproduces this: crests become
sharp and troughs flat. A choppiness factor $\lambda$ scales the horizontal motion.

Two real fields $a, b$ share one complex FFT: by linearity, transforming $\hat a + i\hat b$ gives
$a + ib$, so $a$ and $b$ come out as its real and imaginary parts.

### Implementation

- **FFT:** 256², radix-2 (halving the problem at each step) **Stockham** formulation (it ping-pongs
  between two buffers, so it needs no bit-reversal permutation), in GPU shared memory (fast on-chip
  memory per workgroup). One workgroup transforms one row, then one column.
- **Cascades:** one 256² grid over a tile of size $L$ resolves wavelengths from about $L/128$ to
  $L$. Three cascades with tiles of 57, 16.3 and 4.66 m cover metres down to centimetres, each
  keeping only its own band. Their sizes aren't integer multiples of each other, so the tiles'
  repetition doesn't line up and isn't visible.

### Foam

Choppy displacement can squeeze the surface until it folds over itself, which is a breaking crest.
The **Jacobian determinant** of the horizontal map
$\mathbf{x} \mapsto \mathbf{x} + \lambda\mathbf{D}(\mathbf{x})$ measures the local area change:

```math
J = (1 + \lambda D_{xx})(1 + \lambda D_{zz}) - (\lambda D_{xz})^2
```

$J = 1$ means unchanged, $J < 1$ compressed, and $J \le 0$ folded. Foam is emitted where
$J < 0.55$ and decays exponentially, so it lingers after the crest has passed.

### LEAN mapping

Far away, one pixel covers many small waves. Averaging their normals (which is what mipmapping
does) yields a nearly flat normal, so distant water looks like a polished mirror and the sun's
reflection aliases into flickering sparkles. Real distant water instead shows a wide, soft glitter
path.

**LEAN mapping** (Olano and Baker 2010) stores the squared slopes alongside the slopes. Mipmapping
averages both, so at any pixel footprint

```math
\operatorname{Var}[s] = \mathbb E[s^2] - \mathbb E[s]^2
```

is the variance of the slopes inside the pixel. Slope variance and roughness are related by
$\alpha^2 \approx 2\sigma^2$ (exact for the Beckmann distribution, close for GGX), so it is added to
the calm-water roughness: $\alpha^2 = \alpha_0^2 + 2\sigma^2$. The highlight widens exactly as much
as the unseen waves would spread it.

## 8.3 Ripples (`rippleMain`)

FFT waves don't react to anything. For wakes, a separate 256² height field over 32 m follows the
player and integrates the 2D wave equation $\partial_t^2 h = c^2\nabla^2 h$ with the **leapfrog**
scheme: central differences in time and space, stepped at 120 Hz:

```math
h^{n+1} = \left(2h^n - h^{n-1} + C^2\,\Delta h^n\right)\cdot 0.996
```

- Storing two time levels ($h^n$, $h^{n-1}$) implicitly carries the velocity.
- $\Delta h$ is the 5-point discrete Laplacian (four neighbours minus $4h$). It pulls bumps down and
  dips up, which makes waves spread out.
- $C = c\,\Delta t/\Delta x$ is the **Courant number**. Explicit schemes are only stable if a wave
  can't cross more than a cell per step ($C \le 1/\sqrt2$ in 2D); here $C \approx 0.07$.
- The factor 0.996 is damping, so ripples die out.

Bodies in the water (player, balls) push the surface down over their cross-section, deeper the
faster they move. As they move on, the surface springs back and leaves a wake. The edges absorb
outgoing waves so nothing reflects back.

Only the water shader reads the waves and ripples, so neither is simulated while the lake is out
of view. The ripples then pause, and they resume without a long step or a jump in the bodies'
speeds.

## 8.4 Water shading (`water.slang`)

![The lake](images/lake.jpg)

*The lake: FFT waves, the reflected sky, shallow water fading in at the shore, and sun glitter.*

A 288² grid over the lake, displaced by the three cascades (each sampled at a mip level chosen by
distance, to avoid aliasing) plus the ripples. Waves are damped in the shallows. Water is drawn
after the indirect pass, reading a *copy* of the HDR image, because it needs to see what lies
beneath and a pass can't read and write the same image. Per pixel:

1. **Normal and roughness:** the normal comes from the summed slopes; roughness is calm-water
   roughness plus the LEAN variance.
2. **Reflection**, weighted by Fresnel through the BRDF table ($F_0 A + B$, with $F_0 = 0.02$ from
   water's refractive index 1.33). The planar reflection was rendered for flat water. Waves tilt the
   reflection ray, and how far that shifts the image depends on how far away the reflected object
   is, which the reflection's depth buffer gives. Rough water reads a blurrier mip. Without planar
   reflections, the prefiltered sky is used instead.
3. **Sun glint:** the GGX highlight, widened by the sun's angular radius (the sun is a disk, not a
   point).
4. **Refraction:** the scene copy is sampled at a UV offset by the normal, faking refraction. It is
   attenuated by Beer-Lambert along the path through the water, and again along the light's path
   down to the bed. Absorption is (0.40, 0.11, 0.075) per metre for RGB, so red disappears first and
   deep water turns teal.
5. **In-scattering:** water scatters sun and sky light towards the eye (single scattering with
   albedo $\sigma_s/\sigma_t$), so deep water has its own colour instead of going black. Looking
   towards a low sun, light also shines through thin wave crests.
6. **Foam** from $J$, plus an animated band along the shore.
7. The water fades in over its first 6 cm of depth, which hides a hard shoreline edge.

**Under water**, everything is attenuated by the water column between it and the camera. Looking up
shows **Snell's window**: refraction bends the whole hemisphere above the surface into a cone of
half-angle $\arcsin(1/1.33) = 48.6°$. Outside that cone, light from below is totally internally
reflected, so the surface shows the lake bed.

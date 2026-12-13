# 4. Light and surfaces

What colour a surface point gets: how much light arrives there and how its material reflects that
light towards the camera. Covers the quantities involved, the BRDF and the rendering equation, then
the physically based material grphx uses and how its energy balance is checked.

## 4.1 Notation and quantities

At a surface point, all unit vectors:

| | |
| --- | --- |
| $\mathbf{n}$ | normal |
| $\mathbf{l}$ | towards the light |
| $\mathbf{v}$ | towards the camera |
| $\mathbf{h} = \frac{\mathbf{l}+\mathbf{v}}{\lVert\mathbf{l}+\mathbf{v}\rVert}$ | half vector |
| $\mathbf{r} = 2(\mathbf{n}\cdot\mathbf{v})\mathbf{n} - \mathbf{v}$ | mirror direction |

The half vector is the normal a mirror would need to reflect $\mathbf{l}$ exactly into
$\mathbf{v}$. Code abbreviates the cosines as `nl`, `nv`, `nh`, `vh`.

- **Solid angle** $\omega$: the size of a set of directions, measured as area on the unit sphere,
  in steradians (sr; the whole sphere is $4\pi$). $\Omega$ is the hemisphere of directions above
  the surface.

- **Radiance** $L$: light along a single ray (what a pixel measures).
- **Irradiance** $E$: light arriving on a surface from all directions (lux for the sun).

Light hitting a surface at angle $\theta$ to the normal is spread over $1/\cos\theta$ more area,
so received light scales with $\mathbf{n}\cdot\mathbf{l}$ (**Lambert's cosine law**).

Reflection has two parts. **Diffuse** light enters the surface, scatters inside and leaves in all
directions: the matte colour. **Specular** light reflects off the surface itself, around the mirror
direction: the shine. A **lobe** is the shape of the reflected light's distribution around a
direction; narrow for smooth surfaces, wide for rough ones.

## 4.2 The BRDF

The **bidirectional reflectance distribution function** describes a material: how light arriving
from $\omega_i$ is reflected towards $\omega_o$. It is the ratio of reflected radiance to the
incident irradiance that causes it:

```math
f_r(\omega_i, \omega_o) = \frac{dL_o(\omega_o)}{dE_i(\omega_i)} = \frac{dL_o(\omega_o)}{L_i(\omega_i)\,(\mathbf{n}\cdot\omega_i)\,d\omega_i}
\qquad [\text{sr}^{-1}]
```

It is a density over outgoing directions, not a probability or a fraction. Sharp specular lobes
have values far above 1. A physically plausible BRDF satisfies:

- **Positivity:** $f_r \ge 0$.
- **Helmholtz reciprocity:** $f_r(\omega_i, \omega_o) = f_r(\omega_o, \omega_i)$.
- **Energy conservation:** the **directional albedo**, the fraction of light from $\omega_i$
  reflected in total, is at most 1:
  ```math
  \int_\Omega f_r(\omega_i, \omega_o)\,(\mathbf{n}\cdot\omega_o)\,d\omega_o \le 1.
  ```

Examples follow in §4.4 (Lambertian: a constant) and §4.5 (microfacet: a lobe around the mirror
direction).

## 4.3 The rendering equation

Kajiya (1986):

```math
L_o(\mathbf{x}, \omega_o) = L_e(\mathbf{x}, \omega_o)
+ \int_{\Omega} f_r(\mathbf{x}, \omega_i, \omega_o)\, L_i(\mathbf{x}, \omega_i)\, (\mathbf{n}\cdot\omega_i)\, d\omega_i
```

![The rendering equation](images/rendering-equation.svg)

| Term | Meaning |
| --- | --- |
| $L_o(\mathbf{x}, \omega_o)$ | Radiance leaving point $\mathbf{x}$ in direction $\omega_o$, e.g. towards the camera: what a pixel shows |
| $L_e(\mathbf{x}, \omega_o)$ | Light the surface emits itself; zero except for light sources |
| $\int_\Omega \dots d\omega_i$ | Sum over every incoming direction $\omega_i$ in the hemisphere $\Omega$ above the surface |
| $L_i(\mathbf{x}, \omega_i)$ | Radiance arriving at $\mathbf{x}$ from direction $\omega_i$ |
| $\mathbf{n}\cdot\omega_i = \cos\theta_i$ | Lambert's cosine law: light at a grazing angle spreads over more area |
| $f_r(\mathbf{x}, \omega_i, \omega_o)$ | The BRDF (§4.2): how much of the light from $\omega_i$ the material sends towards $\omega_o$ |

In words: the light leaving towards the eye is what the surface emits, plus, summed over all
incoming directions, the incoming light, weakened by its angle, times how much the material
redirects it towards the eye. This is the BRDF's definition integrated over all directions.

It is recursive: incoming light is the outgoing light of the first surface hit,

```math
L_i(\mathbf{x}, \omega_i) = L_o\big(r(\mathbf{x}, \omega_i), -\omega_i\big),
```

where $r(\mathbf{x}, \omega_i)$ is the first surface hit by a ray from $\mathbf{x}$ in direction
$\omega_i$. Writing one bounce (the integral) as an operator $T$, the solution is the Neumann
series $L = L_e + TL_e + T^2L_e + \dots$: emitted light, plus light after one bounce, two bounces,
and so on.

**Monte Carlo recap.** Offline path tracers estimate the integral with
$\int g \approx \frac1N\sum_i g(\omega_i)/p(\omega_i)$ for samples $\omega_i \sim p$; choosing $p$
close to $|g|$ (**importance sampling**) reduces variance. grphx uses this only for precomputation
(ch. 5) and the furnace test (§4.7).

**grphx's approximation:**

| Part | Approximation |
| --- | --- |
| $L_e$ | The sun and sky, and emissive surfaces (below). |
| Sun | Effectively a delta light: the integral collapses to $f_r\,E_{sun}\,(\mathbf{n}\cdot\mathbf{l})\cdot\text{shadow}$. |
| Sky, diffuse | Precomputed irradiance, 9 spherical-harmonic coefficients (ch. 5). |
| Sky, specular | Split-sum approximation (ch. 5). |
| Visibility | Shadow maps for the sun; screen-space ambient occlusion for the sky (ch. 6). |
| Bounces | Truncated after one, except: the ground in the sky lookup, screen-space bounce light (ch. 6), planar reflections (ch. 8), multiple-scattering compensation (§4.6). |
| Media | Air, clouds, fog, water handled separately by volume rendering (ch. 5, 7). |

Because AO should attenuate only sky light, the scene pass writes sunlight and sky light to
separate targets and combines them after AO (ch. 6).

## 4.4 Lambertian diffuse

An ideal matte surface: $f_r = \rho/\pi$, with **albedo** $\rho$ (base colour); $1/\pi$ normalises
the cosine-weighted hemisphere integral so $\rho \le 1$ conserves energy.

**Convention:** grphx folds the $1/\pi$ into the light, so diffuse shading returns
$\rho\,(\mathbf{n}\cdot\mathbf{l})$. All other BRDF terms are multiplied by $\pi$ to stay
consistent; exposure absorbs the global factor.

## 4.5 Microfacet specular

Microfacet theory models a rough surface as microscopic mirrors (**microfacets**) with a
distribution of orientations. Only facets aligned with $\mathbf{h}$ reflect $\mathbf{l}$ into
$\mathbf{v}$. Cook-Torrance:

![Microfacets](images/microfacets.svg)

```math
f_{spec} = \frac{D(\mathbf{h})\,G(\mathbf{l},\mathbf{v})\,F(\mathbf{v}\cdot\mathbf{h})}{4(\mathbf{n}\cdot\mathbf{l})(\mathbf{n}\cdot\mathbf{v})} = D\,V\,F
```

- **$D$, normal distribution** (GGX/Trowbridge-Reitz): density of facets facing $\mathbf{h}$,
  ```math
  D = \frac{\alpha^2}{\pi\left((\mathbf{n}\cdot\mathbf{h})^2(\alpha^2 - 1) + 1\right)^2},
  ```
  with $\alpha = r^2$ for perceptual roughness $r \in [0, 1]$ (the artist-facing value; squaring
  makes equal steps look roughly equally different).
- **$F$, Fresnel**: reflectance rises at grazing angles. Schlick:
  $F = F_0 + (1 - F_0)(1 - \mathbf{v}\cdot\mathbf{h})^5$, with $F_0$ (reflectance head-on)
  $\approx 0.04$ for dielectrics (non-metals), 0.02 for water, the albedo for metals.
- **$V = G/(4\,\mathbf{n}\cdot\mathbf{l}\,\mathbf{n}\cdot\mathbf{v})$, visibility**: facets
  occluding each other; height-correlated Smith (Heitz 2014, `smithVisibility`).

## 4.6 Physically Based Rendering

### What counts as PBR

**Physically based rendering** is not one formula. It is a set of constraints that make shading
follow the physics of light, so one set of material parameters looks right under any lighting
(noon, sunset, indoors) without retuning. A renderer is PBR when it has:

1. **Linear, high-dynamic-range light.** Lighting is computed on linear radiance, unclamped, and
   converted to display values only at the end (ch. 9). Physical units (lux, nits) are a further
   step: common, but not required.
2. **A physically plausible BRDF** (§4.2): positive, reciprocal, energy-conserving. A surface
   never reflects more light than it receives.
3. **Microfacet specular with Fresnel** (§4.5). *Every* material reflects, even matte ones
   ($F_0 \approx 0.04$), and reflects more at grazing angles.
4. **An energy split between diffuse and specular.** Light reflected at the surface does not also
   enter it, hence the $(1 - F)$ below.
5. **Measurable material parameters:** base colour, metallic, roughness. Not a "shininess"
   exponent or a separate specular colour tuned per scene.
6. **Consistent lighting.** Environment light goes through the same BRDF as direct light (the IBL
   of ch. 5), rather than an ambient constant.

**What PBR does not mean:** physically *correct*. Real-time PBR still approximates the rendering
equation: split sum, shadow maps, screen-space AO, a truncated number of bounces (§4.3). Solving
the equation itself, with path tracing, is a separate matter. PBR is about the materials and
light being plausible and consistent.

**Not PBR:**

- **Phong / Blinn-Phong** as usually written: highlight brightness doesn't depend on its width,
  so the material isn't energy-conserving, and there is no Fresnel. A normalised Blinn-Phong with
  Fresnel is plausible, but it is rarely used that way.
- **Stylised shading** (toon bands, wrapped Lambert): deliberately ignores the physics for a look.
- **Lighting painted into textures**, or ambient terms tuned by hand.
- **A GGX BRDF on top of non-PBR inputs.** For example, lighting done on sRGB-encoded colours, or
  light clamped to $[0, 1]$. The BRDF alone doesn't make a renderer PBR.

In grphx, only the **PBR** shading style meets all six points. **Lambert** is the energy-conserving
diffuse part on its own, with no specular. **Soft**, **Toon** and **Retro** are stylised (ch. 10).
The surrounding pipeline (physical sky, exposure, tonemapping) is the same in every style except
Retro.

### The material (`PbrShading`, `shading.slang`)

```math
f = (1 - F)(1 - m)\,f_{diffuse} + D\,V\,F\cdot c_{ms}
```

- $m$: metallic; metals have no diffuse term.
- $(1 - F)$: light reflected at the surface doesn't enter it.
- $c_{ms} = 1 + F_0\left(\frac{1}{A + B} - 1\right)$: single-scattering microfacet models lose the
  energy of multiple inter-facet bounces (up to ~50% on rough metals). $A + B$ is the lobe's
  directional albedo from the BRDF table (ch. 5) (Fdez-Agüera 2019).

Optional layers:

- **EON diffuse** (on by default): energy-preserving Oren-Nayar (Portsmouth et al. 2024). Rough
  matte surfaces are flatter and backscatter more than Lambertian ones.
- **Sheen**: fabric rim light; "Charlie" distribution peaking at grazing angles (Estevez and
  Kulla 2017).
- **Clearcoat**: a second, smooth GGX lobe with $F_0 = 0.04$ on top.

Each layer attenuates those below it by the energy it reflects.

**Emission** is the $L_e$ term: `Material::emission` is a luminance in cd/m² (nits), stored per
vertex as colour × luminance and added to the reflected light, dimmed by fog like it. It sits
with the sunlight, not the sky light, so ambient occlusion leaves it alone. Emissive surfaces
light nothing else; their glow comes from bloom (ch. 9) wherever they are much brighter than the
exposure. For scale, white paper in full sun is about 30000 cd/m²: neon at 10000 looks dim by
day and glows at night, while 160000 blooms even in daylight. Retro shading has no HDR, so there
an emissive surface is fully bright in its own colour (`GL_EMISSION`).

**Textured materials** (glTF models, `world/static_model.*`). A static mesh may carry a second
vertex stream (`gfx::TexturedVertex`: texture coordinates, a tangent and a material index) into a
table of glTF metallic-roughness materials (`gfx::TexturedMaterial`, `Renderer::addMaterial`).
The base colour texture replaces the vertex colour, the metallic-roughness texture (green
roughness, blue metallic) the vertex's values, and the normal map tilts the normal in the
tangent frame. glTF normal maps point +y up the image, towards decreasing v, so tangents are
built from the uv gradients with the bitangent along -v. Ambient occlusion (red of the occlusion
texture, or of Poly Haven's packed "arm" map) dims only the ambient light, sky diffuse and
reflections, never the sun. Meshes without the stream cost nothing extra.

## 4.7 White furnace test

An energy-conserving white material under uniform white illumination reflects exactly 1 and becomes
invisible. The *White furnace* debug view evaluates the full BRDF by Monte Carlo (64 samples per
strategy, combined with multiple importance sampling: samples from several
distributions, weighted so each counts most where it is the better estimator) to check this.

<img src="images/testbed.jpg" width="49%"> <img src="images/furnace.jpg" width="49%">

*The material test bed (front: red dielectric, back: metal, each from roughness 0 to 1; behind them
gold, copper, silver, velvet and clear coat) and the same view as a white furnace: the spheres
almost vanish, so the BRDFs neither lose nor gain much energy.*

## 4.8 Specular anti-aliasing

Normals varying within a pixel make sub-pixel highlights flicker. grphx widens the lobe by the
normal's screen-space variance (Tokuyoshi and Kaplanyan; `antiAliasedRoughness`):

```math
\sigma^2 = \tfrac14\left(\lVert\partial_x\mathbf{n}\rVert^2 + \lVert\partial_y\mathbf{n}\rVert^2\right),\qquad
\alpha'^2 = \alpha^2 + \min(2\sigma^2, 0.18)
```

## 4.9 In the code

`shadeSurface` (`lighting.slang`) per fragment:

1. Normal, shadow factor, anti-aliased roughness.
2. Sun: `sunLight() · shadow · reflectedSun(style)`.
3. Diffuse sky: SH irradiance at $\mathbf{n}$ × diffuse reflectance.
4. Specular sky (PBR): prefiltered sky at $\mathbf{r}$ × BRDF table.
5. Height fog.
6. Emission, added to the sun term.
7. Write sun and sky terms to separate targets.

Shading models implement `IShadingModel` (`direct()`, `ambient()`) in `shading.slang` (ch. 10).

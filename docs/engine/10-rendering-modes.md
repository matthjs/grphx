# 10. Rendering modes

grphx can render the same scene in several looks and show intermediate results. Covers the
shading styles, the debug views, and the other switches in dev mode.

## 10.1 Shading styles (F3, `--shading n`)

Each style implements `IShadingModel` in `shading.slang` (`direct()` for the sun, `ambient()` for
sky light). Characters can use a different style from the world.

<img src="images/style-toon.jpg" width="32%"> <img src="images/frame.jpg" width="32%"> <img src="images/style-retro.jpg" width="32%">

*Toon, PBR and Retro. Toon bands the light; Retro drops shadows, AO, clouds and exposure, lights per
vertex and adds a Blinn-Phong highlight.*

| Style | Sun term | Notes |
| --- | --- | --- |
| Soft | $\rho\,\operatorname{saturate}\left(\frac{\mathbf{n}\cdot\mathbf{l} + 0.2}{1.2}\right)$ | wrapped Lambert: softer terminator (the light/shadow boundary); stylised, not PBR |
| Toon | $\rho$ if $\mathbf{n}\cdot\mathbf{l} > 0.3$, $0.45\rho$ if $> 0$, else 0 | cel shading (cartoon-like flat bands); stylised, not PBR |
| Lambert | $\rho\,\operatorname{saturate}(\mathbf{n}\cdot\mathbf{l})$ | matte only: PBR's diffuse part without specular |
| PBR (default) | full microfacet model (ch. 4) | the only fully PBR style (§4.6); the only one with sky reflections |
| Retro | see below | applies to the whole frame |

**Retro** emulates a late-90s OpenGL 1.2 graphics card, whose lighting was fixed hardware rather
than shaders (`retro.slang`). It disables shadows, AO, exposure, bloom and reflections, and instead
uses:

- **Gouraud shading:** lighting evaluated per vertex and interpolated.
- **Blinn-Phong** specular $(\mathbf{n}\cdot\mathbf{h})^s$, with $s = 2/\alpha^2 - 2$ clamped to
  $[1, 128]$.
- Linear fog, light clamped to $[0, 1]$.
- Output quantised to RGB565 (16-bit colour: 5 bits red, 6 green, 5 blue). A 4×4 Bayer ordered
  dither, a fixed threshold pattern, turns the resulting colour bands into a fine regular pattern.

## 10.2 Debug views (`--debug-view n`)

| # | View | Use |
| --- | --- | --- |
| 1 | Normals | broken or flipped normals |
| 2 | Distance | depth and fog ranges |
| 3 | Shadows (tinted per cascade) | cascade coverage, acne |
| 4 | Ambient occlusion | AO only |
| 5 | Cloud shadows | cloud shadow map |
| 6 | White furnace | energy conservation (ch. 4) |
| 7 | Bounce light | bitmask bounce only |

## 10.3 Other switches

Stylization (realistic ↔ anime sky), AO method (SSAO / bitmask), tonemapper, spherical harmonics
(SH) vs two-sample sky light, sky reflections, planar vs environment-map water reflections, EON vs
Lambert diffuse, wireframe, and on/off for shadows, grass, water, bloom and AO.

# 9. From light to screen

The HDR image holds physical radiance, unbounded; the display needs values in $[0, 1]$. As in a
camera, this takes four steps: exposure (how bright overall), bloom (glow around bright light),
tonemapping (compressing highlights into range), and encoding for the display. They work on the
anti-aliased (and possibly upscaled) image of ch. 12.

## 9.1 Exposure (`exposure.slang`, `readExposure`)

Exposure is expressed as **EV100** (each +1 halves the light admitted; a sunny day is ~15):

```math
\text{exposure} = \frac{1}{1.2\cdot 2^{EV_{100}}}
```

(Lagarde and de Rousiers 2014; 1.2 is a sensor calibration constant.)

**Metering:** a single workgroup builds a 256-bin histogram of $\log_2$ luminance from 128 × 72
samples, centre-weighted, with surfaces weighted 16× over sky. It averages between the 50th and 95th
percentile, ignoring dark noise and specular highlights. A reflected-light meter converts the
average to an exposure, $EV_{100} = \log_2(L S / K) = \overline{\log_2 L} + \log_2(100/12.5)$, with
ISO (sensor sensitivity) $S = 100$ and the meter calibration constant $K = 12.5$ (which puts an
average scene at mid-grey). The result is clamped and offset by exposure compensation.

**Adaptation:** exponential smoothing towards the target, twice as fast when brightening.

**Pre-exposure:** the sun (128 000 lux) would overflow half floats (max 65 504). The CPU reads back
the exposure from two frames earlier and scales all lights by it before shading; the final pass
applies only the remaining ratio.

## 9.2 Bloom (`bloom.slang`)

Bright light spreads into its surroundings, as in lenses and eyes. The image is downsampled through
6 half-size mips (13-tap filter, i.e. 13 texture reads per pixel; Jimenez 2014, stable under
motion), then upsampled with a 3×3 tent filter, adding each level onto the next larger one. Mip 0
thus holds blur at all scales. Extremely bright pixels are tamed first to avoid flickering
"fireflies". The result is mixed in at a few percent.

## 9.3 Tonemapping (`present.slang`)

A tonemapping curve maps $[0, \infty)$ to $[0, 1)$, nearly linear in the mid-tones and compressing
highlights:

| Curve | Notes |
| --- | --- |
| None | clip |
| Reinhard | $x/(1 + x)$; flat highlights |
| ACES (Narkowicz fit) | filmic contrast; bright saturated colours shift towards yellow/white |
| **AgX** (default) | log encoding, then a sigmoid. Before the curve, colours are pulled slightly towards grey (an "inset" matrix), so bright saturated colours desaturate smoothly towards white instead of shifting hue. |

## 9.4 Grading and output

Warmth (white balance), saturation, shadow lift, vignette (darkened corners). Then the **sRGB**
transfer function (linear → display encoding, approximately $c^{1/2.2}$) and the ImGui overlay.

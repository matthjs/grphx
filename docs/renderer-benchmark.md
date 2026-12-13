# Renderer benchmark on Apple M5 Pro

The baseline is `ad330d0c47b65a2944ec58ca3180ae80e1c5c6ec`. The comparison build is the
working tree from this performance pass. Both builds used macOS RelWithDebInfo, Vulkan
1.4.357, the same dependency sources, and the same game assets. Each binary used its own
shader directory.

## Renderer throughput

These runs bypass presentation while still rendering through the final output pass.
The baseline needed the offscreen benchmark mode backported to it. Its rendering algorithms,
shader code, per-pass timestamps and existing upload path were unchanged. The after build
also includes the reduced overhead of normal frame timing. FPS here measures the complete
loop, including simulation. It does not measure display refresh.

Each row uses four separate 420-frame runs in before, after, after, before order.
The first 60 and last four frames are excluded per run. Each build contributes 712 measured
frames per row. The game used fixed simulation steps with VSync disabled. FPS is 1000 divided
by mean wall time in milliseconds. Percentiles use nearest rank over the pooled samples.
Lower times are better. The old and new `gpu_ms` columns have different definitions, so the
table uses `raw_ms` throughout.

The first four rows use the same stationary meadow camera with pitch −24°. Native means
2418 × 1360. AA off uses `--no-taa --render-scale 1`. TAA uses `--render-scale 1`.
Native MetalFX uses `--metalfx dlaa`. Quality uses temporal MetalFX at 1620 × 911 and
outputs 2418 × 1360. The final three scenes use Quality with their respective starting cameras.

| Workload | Before FPS | After FPS | Change | Median ms | p99 ms | Worst ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, AA off | 159.3 | 174.5 | +9.5% | 6.26 → 5.72 | 6.66 → 6.10 | 7.11 → 10.40 |
| Native, TAA | 138.3 | 148.1 | +7.1% | 7.22 → 6.74 | 7.59 → 7.15 | 7.78 → 7.87 |
| Native, MetalFX | 117.5 | 124.6 | +6.1% | 8.50 → 8.02 | 8.78 → 8.26 | 9.71 → 8.46 |
| MetalFX Quality | 166.1 | 170.6 | +2.7% | 6.01 → 5.87 | 6.43 → 6.42 | 7.29 → 6.67 |
| Meadow autopilot | 170.2 | 174.8 | +2.7% | 5.88 → 5.73 | 6.46 → 6.30 | 6.67 → 6.66 |
| Cloudbreak lake | 136.9 | 142.1 | +3.8% | 7.30 → 7.04 | 7.89 → 7.51 | 8.44 → 7.94 |
| Mirror | 197.5 | 218.2 | +10.5% | 5.10 → 4.51 | 5.54 → 5.32 | 7.82 → 5.59 |

## Presentation

The window tests used the original, unmodified executable built from the baseline commit.
The same camera and Quality settings were used, with 240 frames per run in the window and
360 per run hidden. The same exclusions leave 352 and 592 measured frames per build.
Both builds selected immediate presentation. Neither test showed higher sustained FPS.

| Workload | Before FPS | After FPS | Change | Median ms | p99 ms | Worst ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window, Quality | 120.0 | 120.0 | 0.0% | 8.03 → 8.11 | 9.29 → 9.42 | 9.33 → 9.43 |
| Hidden window, Quality | 120.0 | 120.0 | 0.0% | 8.13 → 8.62 | 9.42 → 9.28 | 9.52 → 9.56 |

## Rare slow frames

The AA-off row above has one 10.40 ms frame. Its GPU time and measured CPU phases were
normal (5.76 ms and 1.8 ms), so the time went outside the renderer. A longer run measured
how often slow frames occur: four pairs of 1,200 frames, 4,544 measured frames per build.

| Build | FPS | p99 ms | Over 7 ms | Over 8 ms | Worst ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 156.4 | 7.20 | 117 | 4 | 8.69 |
| After | 171.0 | 6.41 | 6 | 0 | 7.55 |

## Window pacing and swapchain images

In a window the compositor returns one drawable per display refresh, so on a 120 Hz display
the window cannot exceed 120 FPS. The time appears inside the final submit because MoltenVK
requests the drawable while encoding it. The scene work goes in an earlier submit, so the GPU
starts on it before that wait. The offscreen rows measure the renderer's real throughput.

An earlier version asked for two swapchain images with immediate presentation on Apple GPUs.
In a window, four pairs of 600 frames (2,144 measured each) showed no difference from three
(median 8.21 ms with two, 8.16 ms with three). In borderless fullscreen without VSync, two
images stalled badly at the lake: two runs of 600 frames gave 97.8 and 80.3 FPS with 36 and
103 frames over 14 ms. Three images gave 127.8 and 107.6 FPS with 0 and 3. The ~525 ms worst
frame in both builds is the switch to fullscreen. Every platform now asks for three images.

## Water depth test

The water pass now tests against the scene's depth (read-only, GREATER_OR_EQUAL) instead of
loading it in the shader and discarding, so the GPU skips hidden water before shading it.
Against the same tree without the change (two pairs of 600 frames, MetalFX Quality, offscreen):

| View | Before FPS | After FPS | Change |
| --- | ---: | ---: | ---: |
| Spawn, zoomed out, towards the lake (yaw 135) | 177.0 | 178.4 | +0.8% |
| Spawn, zoomed out, towards the lake (yaw 270) | 177.7 | 177.7 | 0.0% |
| Lake shore, zoomed out (yaw 45) | 168.9 | 172.6 | +2.2% |
| Cloudbreak lake | 141.9 | 143.9 | +1.4% |

Apple GPUs already remove some hidden pixels in hardware. GPUs that rely on early depth tests
should gain more.

## Tried and rejected

Drawing 64 grass blades per instance (indexed strips with primitive restart) instead of one
blade per instance. It is a common win on GPUs with wide vertex groups, but on the M5 Pro it
added 0.11 ms of GPU time and lowered FPS by 1–2% in the AA-off, Quality and lake scenes. It
was reverted. It may be worth measuring again on AMD or NVIDIA hardware.

## Interpreting the results

A faster median does not guarantee a better worst frame. Repeat on the target hardware
before generalizing to another GPU.

An isolated comparison of the previous-frame vertex work used the optimized renderer on
both sides. At native resolution with AA off, skipping unused motion work raised FPS from
172.4 to 174.3. Native temporal MetalFX measured 124.5 and 124.7 FPS, effectively unchanged.
The motion debug view still requests velocities and AO still receives surface normals.

To repeat a row, follow the benchmark instructions in the README and use the exact game
options in its `inputs.json`. Compare binaries built in separate source trees. The game
loads shaders from source, so copying an executable alone will not preserve a baseline.

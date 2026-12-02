# 7. Grass

Hundreds of thousands of blades are generated, culled and drawn entirely on the GPU every frame;
none are stored (`grass.slang`, `recordGrassCulling`, `recordGrass`). Covers where blades are
placed, how the GPU decides which to draw, how blades bend in the wind, and how they are shaded.

## 7.1 Placement

The ground around the camera is a grid of cells, one potential blade each. All per-blade randomness
(offset, height, yaw, colour) comes from an integer **hash** of the cell's world coordinates, so
blades are deterministic and don't move with the camera.

**LOD rings** (level of detail: farther away, fewer and larger blades with fewer segments):

| Ring | Radius (m) | Cell (m) | Segments |
| --- | --- | --- | --- |
| 0 | 0–18 | 0.10 | 6 |
| 1 | 12–44 | 0.20 | 4 |
| 2 | 32–96 | 0.42 | 3 |
| 3 | 76–170 | 0.85 | 2 |

Cell size scales with $1/\sqrt{\text{density}}$; blade width grows with cell size to keep apparent
coverage. Overlapping rings cross-fade blade height.

## 7.2 Culling and indirect drawing

A compute pass runs one thread per cell. It rejects cells outside the ring, off the terrain, under
water or off-screen, then appends the survivor to a blade list with an **atomic** increment (a
counter update that is safe when thousands of threads do it at once, so each gets its own slot). The
atomic counter is the `instanceCount` of an **indirect draw command** in GPU memory;
`vkCmdDrawIndirect` reads it on the GPU, so the count never goes back to the CPU.

## 7.3 Blade geometry (vertex shader)

Each blade is a strip of $6s - 3$ vertices for $s$ segments, generated from `SV_VertexID` and the
seed.

- Height from the seed and a clumping noise.
- Bending: lean, wind and player push sum to a horizontal offset $\mathbf{b}$, applied as
  $\mathbf{b}\,h\,t^2$ at height fraction $t$ (fixed root, curved blade). Strong bends shorten it.
- Wind: travelling value-noise gusts (smoothly interpolated random values) plus long sine waves
  along the wind direction (`meadow.slang`), plus per-blade flutter.
- Blades within 1.2 m of the player are pushed away with strength $(1 - d/r)^2$.
- Some blades become flowers with a camera-facing head.

## 7.4 Shading

Blades use the **terrain normal**, so the field shades as one surface rather than as noisy
individual blades. Diffuse is wrapped, $(\mathbf{n}\cdot\mathbf{l} + 0.3)/1.3$, plus a translucency
term $(-\mathbf{v}\cdot\mathbf{l})^4$ towards the tips. Colour comes from the shared meadow colour
field, darkened at the roots.

The lake reflection reuses the culled list, skipping ring 0.

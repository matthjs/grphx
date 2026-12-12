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
| 2 | 32–96 | 0.42 | 2 |
| 3 | 76–170 | 0.85 | 1 |

Cell size scales with $1/\sqrt{\text{density}}$; blade width grows with cell size to keep apparent
coverage. Overlapping rings cross-fade blade height.

## 7.2 Culling and indirect drawing

A compute pass runs one thread per cell. It rejects cells outside the ring, off the terrain, under
water or off-screen, then appends the survivor to a blade list with an **atomic** increment (a
counter update that is safe when thousands of threads do it at once, so each gets its own slot). The
atomic counter is the `instanceCount` of an **indirect draw command** in GPU memory;
`vkCmdDrawIndirect` reads it on the GPU, so the count never goes back to the CPU.

The dispatch covers a square, but the output buffer only needs space for the ring. In cell
units, expand the outer radius by two and shrink the inner radius by two, clamping it to zero.
Every cell containing an accepted root fits entirely inside this enlarged ring because its
diagonal is shorter than two. Rounding the area up bounds the blade count even when every
blade is visible. At default density the two frame slots use 46.0 MiB instead of 63.7 MiB.

The same thread also works out everything about the blade that is the same for all its corners:
height, lean, wind and player push (for this frame and the last, see 7.3), meadow colour, terrain
normal and whether it flowers. It writes them into the list entry (48 bytes per blade). Doing this
once per blade instead of once per vertex removes most of the vertex shader's work: it used to
evaluate a dozen value noises and four terrain lookups at every vertex, twice.

## 7.3 Blade geometry (vertex shader)

Each blade is one **triangle strip** of $2s + 1$ vertices for $s$ segments: the left and right
corner of each level, then the tip. A strip shares each vertex between up to three triangles, so the
vertex shader runs $2s + 1$ times per blade instead of $3(2s - 1)$ for a list of separate triangles
(13 instead of 33 for the nearest ring). Each instance of an instanced draw starts a new strip.

- Height from the seed and a clumping noise.
- Bending: lean, wind and player push sum to a horizontal offset $\mathbf{b}$, applied as
  $\mathbf{b}\,h\,t^2$ at height fraction $t$ (fixed root, curved blade). Strong bends shorten it.
- Wind: travelling value-noise gusts (smoothly interpolated random values) plus long sine waves
  along the wind direction (`meadow.slang`), plus per-blade flutter.
- Blades within 1.2 m of the player are pushed away with strength $(1 - d/r)^2$.
- Some blades become flowers with a camera-facing head.

The vertex shader places each corner twice, bent by this frame's offset and by last frame's, so the
difference is the blade's motion vector for TAA.

On Apple GPUs, which sort triangles into screen tiles before shading, every vertex's outputs are
written to memory and read back. Grass passes only the previous clip position's x, y and w and
one packed terrain normal, constant across the blade. The fragment shader recovers the current
position from the pixel centre (ch. 12). It scales the normal's horizontal components by the
stem weight before recovering its positive y from unit length. Retro shading lights grass per pixel.
The normal stays constant across a blade.

## 7.4 Shading

Blades use the **terrain normal**, so the field shades as one surface rather than as noisy
individual blades. Diffuse is wrapped, $(\mathbf{n}\cdot\mathbf{l} + 0.3)/1.3$, plus a translucency
term $(-\mathbf{v}\cdot\mathbf{l})^4$ towards the tips. Colour comes from the shared meadow colour
field, darkened at the roots.

The lake reflection reuses the two outer rings. For rings used only by the main view, a
second culling test bounds each curved blade between its root and bent tip, expanded by its
maximum width. It skips flower heads and shared rings so a second camera can still see them.

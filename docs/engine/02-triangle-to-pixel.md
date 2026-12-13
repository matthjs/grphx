# 2. From a triangle to a pixel

How geometry becomes pixels: the basics every later chapter builds on. Covers meshes, the chain of
coordinate transforms, projection and depth, shaders, textures, and culling invisible objects.

## 2.1 Meshes

Everything is drawn as triangles. A **mesh** is a vertex array plus an index array. A **vertex**
is a corner point with attributes; the **index array** lists three vertex numbers per triangle, so
corners shared by several triangles are stored once. A grphx vertex is four `vec4`s (4 floats
each, `gfx/mesh.hpp`): position (w: metallic), normal (w: roughness), colour (a: tag for ground /
surface / mirror), material layers. The **normal** is the unit vector perpendicular to the
surface; metallic and roughness are material parameters (ch. 4).

![Normals debug view](images/normals.jpg)

*Debug view 1 shows normals as colours, $(r, g, b) = \tfrac12\mathbf{n} + \tfrac12$: up-facing
surfaces are green. The faceted spheres show one normal per triangle.*

## 2.2 Transforms

A vertex goes through a chain of coordinate spaces, each step a 4×4 matrix:

```
model ──M──▶ world ──V──▶ view (camera at origin, looking down −Z) ──P──▶ clip ──÷w──▶ screen
```

- **Model space:** the object's own coordinates, as modelled.
- **World space:** shared coordinates for the whole scene, in metres, y up.
- **View space:** relative to the camera.
- **Clip space:** after projection, before dividing by $w$. The GPU clips triangles here, keeping
  $-w \le x, y \le w$.
- **Screen:** after the divide, scaled to pixels.

Points are $(x, y, z, 1)$ and directions $(x, y, z, 0)$ (**homogeneous coordinates**), so the
matrix's fourth column translates points but not directions. $M$ comes from the game per object;
$VP = P V$ is computed once per frame (`SceneData::viewProj`). Its inverse maps a pixel and its
depth back to a world position, which the sky, AO, clouds and water passes use.

## 2.3 Projection and depth

Perspective is division by distance: $P$ copies the view-space distance into $w$, and the GPU
divides by it. grphx uses an **infinite reverse-Z** projection (`scene/camera.cpp`):

```math
P = \begin{pmatrix}
f/a & 0 & 0 & 0\\
0 & -f & 0 & 0\\
0 & 0 & 0 & n\\
0 & 0 & -1 & 0
\end{pmatrix},\qquad f = \frac{1}{\tan(\text{fov}/2)}
```

with vertical field of view fov, aspect ratio $a$ (width / height) and near plane $n$ = 5 cm (the
closest distance drawn). The $-f$ flips y for Vulkan. The stored depth of a
point at distance $d$ is

```math
z = n/d
```

1 at the near plane, $\to 0$ at infinity, so there is no far plane. The **depth buffer** keeps, per
pixel, the nearest surface drawn so far; with reverse-Z "nearer" means larger, so the test is
`GREATER_OR_EQUAL` and the buffer is cleared to 0.

Why reversed: floats are densest near 0, and $n/d$ compresses distant depths. Mapping far to 0
roughly cancels the two, giving near-uniform relative precision and no **z-fighting** on distant
hills (two surfaces at nearly the same depth flickering as rounding picks one or the other).

## 2.4 Shaders

A **shader** is a small program the GPU runs in parallel on many inputs at once: every vertex,
every pixel, or every thread of a grid. Three kinds are used:

- **Vertex shader**: runs per vertex; outputs the clip-space position.
- **Fragment shader**: runs per **fragment**, a triangle's candidate for one pixel; outputs
  colour. Its inputs are the vertex outputs, interpolated across the triangle. Finding the covered
  pixels and interpolating is **rasterisation**, done by fixed hardware.
- **Compute shader**: generic grid of threads; used for the sky, clouds, AO, waves, bloom.

They write into **render targets**, the images being drawn into. Here these are mostly HDR colour
(high dynamic range: 16-bit floats, so values may exceed 1 like real light levels) plus 32-bit
depth. Shaders are written in **Slang** (`shaders/`), a shading language close to HLSL. They are
compiled at runtime on four threads and **hot-reloaded**: saving a shader file updates the running
game. On a compile error the old pipelines (compiled shaders plus GPU state, ch. 3) stay. The
compiled code (SPIR-V) is cached on disk, keyed by a hash of every shader source and the
compiler's version; when nothing changed the compiler isn't started at all. That saves about a
second of startup and about 700 MB of memory: each compiler thread holds its own copy of Slang's
core module, and the memory isn't returned after compiling.

A **fullscreen triangle** is one oversized triangle covering the whole screen. Its three vertices
are computed from `SV_VertexID` (the vertex's number, supplied by the GPU), so no vertex buffer is
needed. It runs a fragment shader on every pixel; the sky and present passes use it.

## 2.5 Textures and sampling

A **texture** is an image that shaders read; its pixels are **texels**. Shaders address it with
**UV coordinates** in $[0, 1]^2$, independent of its resolution. A lookup between texels uses
**bilinear filtering**: a weighted average of the four nearest texels.

**Aliasing.** When detail is finer than the pixel grid, each pixel samples one arbitrary point of
it. The result flickers or forms moiré patterns as the camera moves (undersampling, as in the
sampling theorem). The fix is to average the detail over the pixel's footprint first. **Mipmaps**
do this ahead of time: a chain of successively half-size, averaged copies of the texture (**mip
levels**). The GPU picks the level whose texel size matches the pixel's footprint. Mip chains also
serve as a cheap blur: rough reflections read a smaller mip.

**Texture compression.** Textures are stored **BC7**-compressed where the GPU supports it
(`gfx/texture_compression.*`): each block of 4×4 texels becomes 16 bytes (endpoint colours plus an
index per texel), a quarter of RGBA8. The GPU decodes blocks as it samples, so compressed textures
also need less memory bandwidth. Colour is stored as BC7 sRGB and data (normals, roughness) as BC7
UNORM, without the sRGB transfer functions. Encoding is slow, so it runs once per texture, cached
on disk and keyed by a hash of the image file; a character's textures are encoded on a background
thread when it first loads, the world's when a level first loads. The mip chain is made on the CPU,
colour averaged in linear light rather than in sRGB so that smaller levels don't darken. Later
loads read the blocks directly without decoding the image.

**Vertex compression.** On the CPU a character's vertex is 160 bytes of plain floats, which is easy
to edit while loading. On upload it is packed to 48 bytes (`gfx/vertex_packing.*`), as shipped games
do:
- the position stays 32-bit float, as do the UVs, which can tile beyond 0..1;
- the normal is octahedral-mapped to two 16-bit values (the same mapping as the environment map);
- the colour is 8 bits per channel, sRGB-encoded so dark tints keep their precision;
- the joint weights are 8 bits each, rounded so that they still sum to exactly 255;
- the joint indices are 16 bits each.

Expression offsets (blink, relaxed face, open mouth) and the tissue weights are half floats in a
separate buffer, stored only for the few percent of vertices that have them; a vertex holds an
index into it. The vertex shader unpacks as it reads. Index buffers are 16-bit for meshes with
at most 65,536 vertices, which is most of the scenery.

## 2.6 Frustum culling

**Culling** skips objects that can't be visible before they cost GPU time. The camera sees a
truncated pyramid, the **view frustum**. Each plane is $(\mathbf{a}, b)$ with
$\mathbf{a}\cdot\mathbf{p} + b$ the signed distance (positive inside); the planes are rows of $VP$
combined (Gribb and Hartmann). An object with **bounding sphere** $(\mathbf{c}, \rho)$ (a sphere
enclosing it) is skipped if $\mathbf{a}\cdot\mathbf{c} + b < -\rho$ for some plane (`frustumPlanes`,
`sphereVisible` in `renderer.cpp`). For mesh draws, the renderer transforms the bounding box
once per frame and shares it across camera, reflection and shadow passes. A box with world-space
half extents $\mathbf{h}$ has support radius $|\mathbf{a}|\cdot\mathbf{h}$ along the plane
normal. This gives a tighter test for terrain chunks and long walls. Animated meshes retain
extra room around their bind pose.

How the CPU hands all this to the GPU through Vulkan is chapter 3.

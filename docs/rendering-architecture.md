# Engine24 Rendering Architecture

Implementation guide for replicating mesh, graph, point cloud, and vector field rendering with a Vulkan backend.

---

## 1. Core Architecture Overview

### Entity-Component System (ECS)

The engine uses **entt** as its ECS. Every renderable object is an `entt::entity` with attached components:

- **Geometry component** (`MeshData`, `GraphData`, `PointCloudData`) — holds CPU-side data via a property system
- **View component** (`MeshView`, `GraphView`, `PhongSplattingView`, `VectorfieldView`) — holds GPU resources and rendering state
- **WorldTransformComponent** — model matrix for positioning in world space

**Vulkan equivalent:** Same ECS pattern works. Each View component would hold Vulkan descriptor sets, pipeline references, and buffer handles instead of VAO/Program.

### Property System

All geometry data lives in `PropertyContainer` instances (`Vertices`, `Edges`, `Faces`, `Halfedges`). Properties are typed, named columns (e.g., `"v:point"` → `Vector<float,3>`, `"v:normal"` → `Vector<float,3>`, `"e:color"` → `Vector<float,3>`). Properties can be added dynamically at runtime.

Key property conventions:
- `v:point` — vertex positions (vec3)
- `v:normal` — vertex normals (vec3)
- `v:color` — per-vertex RGB color (vec3)
- `v:indices` — sequential index buffer for point clouds
- `e:color` — per-edge color (vec4)
- `e:scalarfield` — per-edge scalar values (float)
- `f:indices` — triangle index buffer (uvec3)

### GPU Resource Management (`OpenGLState`)

Per-entity GPU state is managed by `OpenGLState`, a registry of named buffers, programs, textures, and VAOs keyed by entity. This avoids re-creating resources when properties change — only the data is re-uploaded.

**Vulkan equivalent:** A `VulkanState` per entity holding named `VkBuffer`/`VkDeviceMemory` pairs, `VkPipeline` handles, `VkDescriptorSet`s. Same pattern of lazy-create-on-first-use and reuse on subsequent uploads.

### Camera UBO

A shared `Camera` uniform buffer block is bound once and used by all shaders:
```glsl
layout (std140) uniform Camera {
    mat4 view;        // WORLD → CAMERA
    mat4 projection;  // CAMERA → CLIP
};
```

**Vulkan equivalent:** A single `VkBuffer` with `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`, bound to a descriptor set shared across all pipelines (set 0, binding 0).

---

## 2. Mesh Rendering

### Data Flow

```
MeshData (CPU)              MeshView (GPU)
├── Vertices                ├── VAO
│   ├── v:point (vec3)  ──► │   ├── ArrayBuffer[0] (position, location=0)
│   ├── v:normal (vec3) ──► │   ├── ArrayBuffer[1] (normal, location=2)
│   └── v:color (vec3)  ──► │   └── ArrayBuffer[2] (color, location=1)
└── Faces                   ├── ElementArrayBuffer (triangle indices)
    └── triangulated    ──► ├── Program (surface_mesh_vs + surface_mesh_fs)
                            └── num_indices = num_faces * 3
```

### View Component (`MeshView`)

```cpp
struct MeshView {
    Attribute position{0, 3, FLOAT, ...};  // location 0
    Attribute color{1, 3, FLOAT, ...};     // location 1
    Attribute normal{2, 3, FLOAT, ...};    // location 2
    VertexArrayObject vao;
    Program program;
    unsigned int num_indices;
    Vector<float, 3> uniform_color;
    bool use_uniform_color;
    float min_color, max_color;
};
```

### Setup Sequence

1. Create VAO
2. Load shader program (vertex + fragment)
3. Bind Camera UBO to shader
4. Upload vertex positions → `ArrayBuffer`, bind to attribute location 0
5. Upload vertex normals → `ArrayBuffer`, bind to attribute location 2
6. Upload vertex colors → `ArrayBuffer`, bind to attribute location 1 (or set default uniform color)
7. Triangulate faces → upload triangle indices → `ElementArrayBuffer`

### Render Pass

```
for each entity with MeshView:
    bind VAO
    bind Program
    set uniforms: light_position, min_color, max_color, use_uniform_color, uniform_color, model
    glDrawElements(GL_TRIANGLES, num_indices, GL_UNSIGNED_INT, nullptr)
unbind VAO
```

### Shaders

**Vertex shader** (`surface_mesh_vs.glsl`):
- Inputs: position (loc 0), color (loc 1), normal (loc 2)
- Computes world-space position, camera-space normal (via inverse-transpose model matrix)
- Selects between uniform color and per-vertex color
- Outputs: `gl_Position`, world-space position, normal, color

**Fragment shader** (`surface_mesh_fs.glsl`):
- Simple directional Lambertian diffuse lighting
- Normalizes color by `(color - min_color) / (max_color - min_color)`
- Light position is the camera eye (headlight)

### Vulkan Translation

| OpenGL | Vulkan |
|--------|--------|
| VAO + ArrayBuffers | `VkBuffer` per attribute + `VkVertexInputBindingDescription` / `VkVertexInputAttributeDescription` in pipeline |
| ElementArrayBuffer | `VkBuffer` with `VK_BUFFER_USAGE_INDEX_BUFFER_BIT` |
| Program (VS+FS) | `VkPipeline` with `VkShaderModule` for each stage |
| `glDrawElements(GL_TRIANGLES, ...)` | `vkCmdBindVertexBuffers` + `vkCmdBindIndexBuffer` + `vkCmdDrawIndexed` |
| Uniforms (model, light, colors) | Push constants or per-draw descriptor set with a UBO |
| Camera UBO | Shared descriptor set (set 0) with uniform buffer |

---

## 3. Point Cloud Rendering

There are **two** point cloud rendering techniques implemented. Both share the same attributes (position loc=0, color loc=1, normal loc=2, radius loc=3) and the same buffer upload pattern.

### Data Flow (shared by both techniques)

```
PointCloudData (CPU)           View (GPU)
└── Vertices                   ├── VAO
    ├── v:point (vec3)    ──►  │   ├── ArrayBuffer[0] (position, loc=0)
    ├── v:color (vec3)    ──►  │   ├── ArrayBuffer[1] (color, loc=1)
    ├── v:normal (vec3)   ──►  │   ├── ArrayBuffer[2] (normal, loc=2)
    ├── v:radius (float)  ──►  │   └── ArrayBuffer[3] (radius, loc=3)
    └── v:indices (uint)  ──►  ├── ElementArrayBuffer (sequential indices)
                               ├── Program
                               └── num_points
```

### Technique A: Impostor Spheres (`SphereView`)

Uses `GL_POINTS` with `gl_PointSize` — no geometry shader needed.

**Vertex Shader** (`impostor_spheres_vs.glsl`):
- Computes `gl_PointSize = radius / distance_to_camera` for perspective-correct sizing
- Converts radius to view-space for depth correction in fragment shader
- Requires viewport width/height uniforms for NDC conversion

**Fragment Shader** (`impostor_spheres_fs.glsl`):
- Uses `gl_PointCoord` (built-in [0,1]² within the point sprite) to create a unit circle: `if (dot(coord, coord) > 1.0) discard;`
- Computes spherical z-depth: `z = sqrt(1.0 - dist)` to create a virtual sphere surface
- **Writes `gl_FragDepth`** — adjusts per-fragment depth so spheres properly occlude each other, not just flat billboards
- Shading uses the sphere's implied normal `vec3(coord, z)` for diffuse lighting

**Render pass:** `glDrawElements(GL_POINTS, num_points, ...)`

### Technique B: Phong Splatting (`PhongSplattingView`)

Uses geometry shader to expand points into oriented quads aligned to surface normals.

**Vertex Shader** (`phong_splatting_vs.glsl`):
- Transforms each point to camera space, passes position/normal/color/radius to geometry shader
- Does **NOT** write `gl_Position` — the geometry shader handles projection

**Geometry Shader** (`phong_splatting_gs.glsl`):
- Input: `GL_POINTS` (1 vertex) → Output: `triangle_strip` (4 vertices = 1 quad)
- Builds orthonormal basis (T, B) from normal using **Frisvad 2012** method
- Emits 4 corners at `P ± R/2 * T ± R/2 * B`, each projected through the projection matrix
- Passes UV coords in [-1,1] range for circular discard

**Fragment Shader** (`phong_splatting_fs.glsl`):
- Discards fragments outside unit circle: `if (u² + v² > 1.0) discard;`
- Full **Phong lighting** (ambient + Lambertian diffuse + specular with shininess)
- Color normalized by `(color - min_color) / (max_color - min_color)`

**Render pass:** `glDrawElements(GL_POINTS, num_points, ...)`

### When to Use Which

| | Impostor Spheres | Phong Splatting |
|---|---|---|
| Shader stages | VS + FS only | VS + GS + FS |
| Orientation | Always camera-facing (billboards) | Oriented by surface normal |
| Depth handling | Per-fragment depth write (`gl_FragDepth`) | Flat quad depth (no per-fragment adjustment) |
| Performance | Faster (no GS), but `gl_FragDepth` disables early-Z | GS overhead, but early-Z preserved |
| Visual quality | Sphere-like appearance | Surface-like appearance (splats) |

### Vulkan Translation

| OpenGL | Vulkan |
|--------|--------|
| `GL_POINTS` + `gl_PointSize` (impostor) | `VK_PRIMITIVE_TOPOLOGY_POINT_LIST`, enable `shaderClipDistance`/`largePoints` feature, set `gl_PointSize` in VS |
| `gl_PointCoord` in FS | Same built-in available in Vulkan SPIR-V |
| `gl_FragDepth` write | Same built-in, but must declare `layout(depth_any) out float gl_FragDepth;` — disables early-Z |
| Geometry shader quad expansion (splatting) | **Option A:** Same GS approach — Vulkan supports it. **Option B (recommended):** Instanced rendering of a unit quad with per-instance point data (avoids GS perf penalty). **Option C:** Compute shader to generate quads into a vertex buffer. |
| Fragment discard for circular splats | Same `discard` in fragment shader |
| Phong lighting uniforms | Push constants or per-material UBO |

---

## 4. Graph Rendering

### Data Flow

```
GraphData (CPU)                GraphView (GPU)
├── Vertices                   ├── VAO
│   └── v:point (vec3)    ──►  │   └── ArrayBuffer (position, loc=0)
├── Edges                      ├── SSBO binding=2 (edge colors, vec4[])
│   ├── e:color (vec3)    ──►  ├── SSBO binding=3 (edge scalars, float[])
│   └── e:scalarfield     ──►  ├── ElementArrayBuffer (edge pairs: [v0,v1,...])
└── Halfedges                  ├── Program (graph_vs + graph_fs)
                               └── num_indices = num_edges * 2
```

### Key Differences from Mesh

1. **Primitive type:** `GL_LINES` instead of `GL_TRIANGLES`
2. **Edge colors via SSBO:** Per-edge colors are stored in a `ShaderStorageBuffer` (not vertex attributes) and indexed by `gl_PrimitiveID` in the fragment shader. This is because colors are per-edge, not per-vertex.
3. **Scalar field visualization:** Edge scalars are also in an SSBO, normalized to [0,1] and sampled from a 1D colormap texture.
4. **Index buffer:** Pairs of vertex indices `[v0, v1, v2, v3, ...]` representing line segments.

### Edge Index Extraction

```cpp
// GraphGetEdges() iterates all edges, extracts vertex pairs
for each edge e:
    v0 = vertex(e, 0)
    v1 = vertex(e, 1)
    → append {v0.idx(), v1.idx()} to index buffer
```

### Fragment Shader Modes

The graph fragment shader supports three modes (checked in order):
1. **Direct edge color:** Read `colors[gl_PrimitiveID]` from SSBO
2. **Scalar field:** Read `scalars[gl_PrimitiveID]`, normalize, sample 1D colormap texture
3. **Uniform color:** Single color for all edges

### Render Pass

```
for each entity with GraphView:
    bind VAO, bind Program
    set uniforms: min/max_color, use_scalarfield, use_uniform_color, uniform_color, model
    glDrawElements(GL_LINES, num_indices, GL_UNSIGNED_INT, nullptr)
unbind VAO
```

### Vulkan Translation

| OpenGL | Vulkan |
|--------|--------|
| `GL_LINES` | `VK_PRIMITIVE_TOPOLOGY_LINE_LIST` |
| SSBO for edge colors (binding 2) | `VkBuffer` with `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`, bound via descriptor set |
| SSBO for edge scalars (binding 3) | Same as above, different binding |
| `gl_PrimitiveID` in fragment shader | `gl_PrimitiveID` works the same in Vulkan SPIR-V |
| 1D colormap texture | `VkImage` + `VkSampler` (1D or 1xN 2D image) |
| `glDrawElements(GL_LINES, ...)` | `vkCmdDrawIndexed` with line list topology |

---

## 5. Vector Field Rendering

### Data Flow

```
Vertices (CPU)                  VectorfieldView (GPU)
├── v:point (vec3)        ──►   ├── VAO
├── v:vectorfield (vec3)  ──►   │   ├── ArrayBuffer (position, loc=0)
├── v:color (vec3)        ──►   │   ├── ArrayBuffer (color, loc=1)
└── v:length (float)      ──►   │   ├── ArrayBuffer (vector, loc=2)
                                │   └── ArrayBuffer (length, loc=3)
                                ├── ElementArrayBuffer (sequential indices)
                                ├── Program (VS + GS + FS)
                                └── num_vectors
```

### Key Technique: Geometry Shader Line Expansion

1. **Vertex Shader:** Passes position (as `gl_Position`, in object space), vector direction, color, and length to geometry shader. Does NOT apply MVP.
2. **Geometry Shader:** For each input point, emits a **line strip of 2 vertices**: the origin point and the endpoint (origin + vector * length). MVP transform is applied here.
3. **Fragment Shader:** Simple pass-through of interpolated color.

### Geometry Shader Detail

```
Input:  GL_POINTS (1 vertex)
Output: line_strip (2 vertices = 1 line segment)

For each point:
  P = position (object space)
  V = vector_direction * length_scale
  MVP = projection * view * model

  emit MVP * vec4(P, 1.0)         ← arrow base
  emit MVP * vec4(P + V, 1.0)     ← arrow tip
```

### View Component

```cpp
struct VectorfieldView {
    Attribute position{0, 3, FLOAT, ...};   // loc 0 - origin points
    Attribute color{1, 3, FLOAT, ...};      // loc 1 - per-vector color
    Attribute vector{2, 3, FLOAT, ...};     // loc 2 - direction vectors
    Attribute length{3, 1, FLOAT, ...};     // loc 3 - magnitude scale
    VertexArrayObject vao;
    Program program;
    unsigned int num_vectors;
    // uniform fallbacks
    Vector<float, 3> uniform_color;
    bool use_uniform_color;
    float uniform_length;
    bool use_uniform_length;
};
```

### Multiple Vector Fields per Entity

`VectorfieldViews` (plural) is a component containing `std::unordered_map<std::string, VectorfieldView>`. This allows multiple named vector fields (e.g., `"v:local_frame_x"`, `"v:local_frame_y"`, `"v:local_frame_z"`) to be rendered simultaneously on the same point set.

### Render Pass

```
for each entity with VectorfieldViews:
    for each named VectorfieldView:
        bind VAO, bind Program
        set uniforms: use_uniform_length, uniform_length,
                      min/max_color, use_uniform_color, uniform_color, model
        glDrawElements(GL_POINTS, num_vectors, GL_UNSIGNED_INT, nullptr)
unbind VAO
```

### Vulkan Translation

| OpenGL | Vulkan |
|--------|--------|
| GS line expansion from points | **Option A:** Same GS approach (Vulkan supports it). **Option B (recommended):** Compute shader pre-pass to generate line vertices, then draw as `VK_PRIMITIVE_TOPOLOGY_LINE_LIST` without GS. |
| `GL_POINTS` → GS → line_strip | `VK_PRIMITIVE_TOPOLOGY_POINT_LIST` + geometry shader |
| Per-vector uniforms (length, color) | Push constants or per-draw UBO |

---

## 6. Common Patterns for Vulkan Port

### Buffer Upload Pattern (All Types)

Every renderable follows the same buffer upload pattern:

```
set_<attribute>(entity_id, property_name):
    1. Get property data from PropertyContainer
    2. Get or create named VkBuffer in VulkanState
    3. Map memory / staging buffer → copy data → flush
    4. Record attribute binding info in View component
```

### Attribute Binding

In OpenGL, attributes are bound via VAO with `glVertexAttribPointer`. In Vulkan:

```cpp
// Pipeline creation time:
VkVertexInputBindingDescription bindings[] = {
    {0, sizeof(vec3), VK_VERTEX_INPUT_RATE_VERTEX},  // position
    {1, sizeof(vec3), VK_VERTEX_INPUT_RATE_VERTEX},  // color
    {2, sizeof(vec3), VK_VERTEX_INPUT_RATE_VERTEX},  // normal
};
VkVertexInputAttributeDescription attrs[] = {
    {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},  // position
    {1, 1, VK_FORMAT_R32G32B32_SFLOAT, 0},  // color
    {2, 2, VK_FORMAT_R32G32B32_SFLOAT, 0},  // normal
};

// Draw time:
VkBuffer vertexBuffers[] = {posBuffer, colorBuffer, normalBuffer};
VkDeviceSize offsets[] = {0, 0, 0};
vkCmdBindVertexBuffers(cmd, 0, 3, vertexBuffers, offsets);
```

### Uniform/Color Mode Toggle

All view types support switching between:
- **Per-vertex attribute** (data from property)
- **Uniform fallback** (single value for all primitives)

In OpenGL this is done by enabling/disabling vertex attributes and using `glVertexAttrib*` defaults. In Vulkan, use a uniform/push constant flag (`use_uniform_color`) and branch in the shader — the shader already has this logic.

### Recommended Vulkan Pipeline Layout

```
Set 0: Global (Camera UBO) — shared across all draws
Set 1: Per-material (light params, colors, flags) — per pipeline/material
Set 2: Per-draw (model matrix) — push constant is ideal for this

Push Constants: model matrix (64 bytes), use_uniform_color (4 bytes), etc.
```

### Draw Call Summary

| Type | Topology | Index Type | Shaders | Special |
|------|----------|------------|---------|---------|
| Mesh | Triangles | Triangle indices (uvec3) | VS + FS | Phong headlight |
| Point Cloud (Impostor) | Points | Sequential indices | VS + FS | `gl_PointSize` + `gl_PointCoord` + `gl_FragDepth` for sphere impostors |
| Point Cloud (Splatting) | Points | Sequential indices | VS + GS + FS | GS expands to normal-oriented quads, fragment discard for circles |
| Graph | Lines | Edge pairs (uint×2) | VS + FS | SSBOs for per-edge color, `gl_PrimitiveID` indexing |
| Vector Field | Points | Sequential indices | VS + GS + FS | GS expands to line segments |

### Rendering Order

The main loop renders all view types in sequence. Each type queries the ECS for all entities with that view component:

```
clear framebuffer (color + depth)
render all MeshViews        (triangles, depth tested, back-face culled)
render all PhongSplattingViews  (point splats, depth tested, blended)
render all GraphViews       (lines, depth tested)
render all VectorfieldViews (lines via GS, depth tested)
render GUI (ImGui)
swap buffers
```

### Global GL State

Set once at init, applies to all rendering:
- Depth test: `GL_LESS`
- Face culling: `GL_BACK`, `GL_CCW` front
- Blending: `GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA`
- Program point size: enabled

**Vulkan equivalent:** These are all part of `VkGraphicsPipelineCreateInfo` — configured per-pipeline or via dynamic state.

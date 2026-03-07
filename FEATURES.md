# Engine24 - Comprehensive Feature Documentation

## Context

This document provides a thorough description of Engine24's architecture and best features, written with enough detail that each feature could be reimplemented in another engine. Engine24 is a **3D geometry processing and scientific visualization engine** built in C++20 with OpenGL rendering. It is oriented toward computational geometry research — mesh processing, point cloud analysis, Gaussian mixture modeling, and spectral geometry — rather than game development.

---

## 1. Architecture: ECS + Plugin + Module Pattern

### Core Design (`include/Core/Engine.h`)
The engine is built around **EnTT**, an entity-component-system (ECS) library. The central `Engine` class is a **singleton** wrapping:
- `entt::registry` — the global ECS state holding all entities and components
- `entt::dispatcher` — a typed event bus for decoupled communication

**Key API pattern:**
```cpp
Engine::State()       // Access the global registry
Engine::Context()     // Registry-wide singletons (modules, plugins)
Engine::Dispatcher()  // Typed event dispatch
Engine::add_module<T>()  // Register a module singleton
Engine::add_plugin<T>()  // Register a plugin singleton
Engine::has<Component>(entity)    // Check if entity has component
Engine::require<Component>(entity) // Get-or-emplace component
```

### Module System (`include/Core/Module/`)
Modules are engine subsystems registered as singletons in the registry context. Each module hooks into the engine's frame lifecycle (`begin_frame`, `update`, `end_frame`). The `GuiModule` base class adds ImGui rendering hooks (`render_menu`, `render_gui`, `render`).

### Plugin System (`include/Core/Plugin.h`, `include/Plugins/`)
Plugins extend `GuiModule` and follow the same lifecycle. Available plugins:
- **PluginEntity** — Entity creation/management
- **PluginFrameTimer** — Performance profiling
- **PluginInput** — Input event handling
- **PluginKDTree** — Spatial indexing
- **PluginPicker** — 3D object picking
- **PluginPointCloud** — Point cloud operations
- **PluginPointCloudSampling** — Resampling algorithms
- **PluginSelection** — Entity selection management
- **PluginIcp** — Iterative Closest Point registration
- **PluginViewVectorfields** — Vector field visualization

### Command Pattern (`include/Commands/`)
A **double-buffered command queue** (`CommandDoubleBuffer`) decouples command submission from execution:
- `AbstractCommand` — base with `execute()` virtual
- `Task` — wraps a `std::function<void()>` callback
- `CompositeCommand` — chains multiple sub-commands
- Typed templates: `Load<Component>`, `Setup<Component>`, `Cleanup<Component>`

Commands are submitted to the "next" buffer and executed from the "current" buffer after a swap, avoiding frame-order issues.

---

## 2. Halfedge Mesh Data Structure

### Files
- `include/Core/Geometry/Mesh/SurfaceMesh.h` — Top-level class
- `include/Core/Geometry/Mesh/MeshInterface.h` — Full halfedge interface
- `include/Core/Geometry/Mesh/GeometryData.h` — Underlying property containers

### Design
The mesh uses a **halfedge connectivity** representation separating **data** (`MeshData`) from **interface** (`HalfedgeMeshInterface`). This is derived from the PMP (Polygon Mesh Processing) library design.

**Property system:** Each mesh element type (Vertex, Halfedge, Edge, Face) has a generic property container supporting named, typed properties:
```cpp
VertexProperty<Vector<float,3>> normals = interface.add_vertex_property<Vector<float,3>>("v:normal");
```

**Connectivity queries via circulators:**
- `VertexAroundVertexCirculator` — iterate 1-ring neighbors
- `HalfedgeAroundVertexCirculator` — iterate outgoing halfedges
- `EdgeAroundVertexCirculator` — iterate incident edges
- `FaceAroundVertexCirculator` — iterate incident faces
- `VertexAroundFaceCirculator` / `HalfedgeAroundFaceCirculator` — iterate face boundary

**Topology operations:**
- `add_vertex`, `add_face`, `add_triangle`, `add_quad`
- `split(Face)`, `split(Edge)` — refinement
- `collapse(Halfedge)` — simplification with `is_collapse_ok` guard
- `flip(Edge)` — edge flipping with `is_flip_ok` guard
- `insert_edge`, `insert_vertex`
- `delete_vertex`, `delete_edge`, `delete_face` with `garbage_collection`
- `find_halfedge`, `find_edge` — adjacency queries
- `is_boundary`, `is_manifold`, `is_isolated`, `valence`

**Reimplementation notes:** The key insight is the halfedge index encoding: `get_opposite(h)` uses `h.idx() ^ 1` (even/odd pairing), and `get_edge(h)` uses `h.idx() >> 1`. This makes opposite-halfedge and edge lookup O(1) without storage.

---

## 3. Point Cloud Processing

### Files
- `include/Core/Geometry/PointCloud/PointCloud.h`
- `include/Core/Geometry/PointCloud/PointCloudInterface.h`
- `include/Core/Geometry/PointCloud/PointCloudCompute.h`
- `include/Core/Geometry/PointCloud/PointCloudToGraph.h`

### Design
Same data/interface separation as meshes. `PointCloudData` holds a `Vertices` property container with named properties. The interface provides `add_vertex`, `set_points`, and property accessors.

**Key algorithms:**
- Normal estimation via local covariance PCA
- Point cloud to graph conversion (via k-NN)
- Sampling strategies (via `PluginPointCloudSampling`)

---

## 4. Graph Data Structure

### Files
- `include/Core/Geometry/Graph/Graph.h`
- `include/Core/Geometry/Graph/GraphInterface.h`

Uses the same data/interface pattern. Edges stored as vertex pairs with property containers. Supports Laplacian operator construction on graphs (`GraphLaplacianOperator`).

---

## 5. Gaussian Mixture Model Framework

This is the most mathematically sophisticated feature of Engine24.

### 5a. Core Gaussian Types

**`GaussianUtils.h`** — CUDA-compatible Gaussian evaluation:
- Parameterization: mean μ, log-standard-deviations (log σ), unit quaternion (local→world rotation)
- `GaussianLogPdf` / `GaussianPdf` — evaluate probability density
- `GaussianPdfGradHess` — compute pdf, gradient (∇p), and Hessian (∇²p) in a single pass, without ever building the full covariance matrix Σ. Uses quaternion rotations to transform to local diagonal coordinates.

**Key mathematical detail (for reimplementation):**
```
Given: x, μ, log_σ = (s₁,s₂,s₃), quaternion q (local→world)
σ = exp(log_σ)            // standard deviations
λ = 1/σ²                  // precision eigenvalues
y = R^T(x - μ)            // transform to local frame
md² = Σᵢ λᵢ yᵢ²           // Mahalanobis distance²
log p = log_norm - 0.5 md²
∇ₓ log p = R (-λ ⊙ y)     // gradient of log-pdf in world
∇²ₓ log p = -A = -R diag(λ) R^T  // Hessian (constant in x!)
∇ₓ p = p · ∇ₓ log p
∇²ₓ p = p · (∇log p · ∇log p^T + ∇²log p)
```

### 5b. Level-Set Curvature Analysis

**`GaussianUtils.h`** also provides:
- `GaussianLevelSetPrincipalCurvatures` — compute principal curvatures (k₁, k₂) and directions of a single Gaussian's iso-surface at any point x
- `GaussianMixtureLevelSetCurvatures` — same for an entire mixture F = Σ wᵢfᵢ
- `GaussianMixtureLevelSetCurvatures_Lean` — memory-lean version that avoids building 3x3 matrices by using only matrix-vector products (`apply_Av`)

**Algorithm:** Project the Hessian of F onto the tangent plane of the level set using the shape operator S = -(1/‖∇F‖) P H P, where P = I - nn^T. Eigenvalues of the resulting 2x2 matrix give principal curvatures.

### 5c. Covariance Representations (`include/Core/Covariance.h`, `Gaussian/CovarianceInterface.h`)

Multiple covariance storage strategies:
- `CovarianceMatrix<T,N>` — upper-triangular storage of full matrix
- `CovarianceRS<T,N>` — rotation matrix + scale vector (SVD-based)
- `CovarianceRS3<T>` — rotation as AngleAxis + scale (compact 3D)
- `CovarianceInterface<T>` — quaternion + scale parameterization with lazy reconstruction

All implement a common interface: `build`, `inverse`, `determinant`, `apply(vec)`, `as_matrix`.

### 5d. Gaussian Mixture Operations

- **`GaussianProduct.h`** — Closed-form product of two Gaussians: compute new mean, covariance, weight
- **`GaussianFitting.h`** — Weighted least-squares Gaussian fitting from point sets
- **`GaussianMixture.h`** — Full GMM with `fit()`, `pdf()`, `gradient()`, `hessian()`, `normal()`, `ortho_projector()`, `second_fundamental_form()`
- **`GaussianMahalonobisDistance.h`** — Mahalanobis distance
- **`GaussainBhattacharyyaDistance.h`** — Bhattacharyya distance between Gaussians
- **`GaussianKullbackLeiblerDivergence.h`** — KL divergence
- **`GaussianNormalizationFactor.h`** — Normalization constant computation

### 5e. Gaussian Galerkin Laplacian (`GaussianGalerkinLaplacian.h`)

This is a research-grade feature: assembling a **Laplace-Beltrami operator on implicit surfaces defined by Gaussian mixtures**.

**Algorithm:**
1. Build AABBs around each Gaussian (k-sigma extent)
2. Construct an Octree for spatial acceleration
3. Find overlapping pairs via AABB intersection queries
4. For each pair (i,j): compute product Gaussian parameters (C_ij, μ_ij, Σ̃_ij)
5. Project onto the level set F=c using Newton iteration to find anchor point x̂
6. Freeze a tangent plane at x̂
7. Integrate mass term M_ij (inner product of basis functions on the surface)
8. Integrate stiffness term A_ij (gradient coupling)
9. Assemble sparse Laplacian S and mass matrix M with sanitization and optional mass lumping

**Output:** `LaplacianMatrices` struct with S (stiffness), M (mass), and lazy-computed L = M⁻¹S, L_sym = M^{-1/2} S M^{-1/2}.

---

## 6. Spectral Geometry / Laplacian Eigen-decomposition

### Files
- `include/Core/LaplacianOperator.h`
- `include/Core/LaplacianChecks.h`

### Design
`LaplacianMatrices` manages the standard FEM-style pair (S, M) with lazy computation of derived operators. Includes **quality checks** on assembly:
- Symmetry verification
- Zero row-sum check
- Non-positive off-diagonal check
- Diagonal dominance
- Mass matrix SPD verification

**Eigendecomposition** via Spectra library:
- **Generalized path:** S v = λ M v using shift-invert mode (`SymGEigsShiftSolver`)
- **Standard path:** L_sym u = λ u using `SymEigsShiftSolver`
- Automatic sigma adjustment to avoid singularity at σ=0

---

## 7. Spatial Data Structures

### KD-Tree (`include/Core/KDTreeCpu.h`)
- Wraps **nanoflann** for CPU-based spatial indexing
- Implements `SpatialHierarchyQuery` interface with:
  - `knn_query` — k-nearest neighbors
  - `radius_query` — all points within radius
  - `closest_query` — single nearest neighbor
  - Batch versions of all queries

### Octree (`used in GaussianGalerkinLaplacian`)
- AABB-based octree for accelerating overlap queries between Gaussians
- Configurable split strategy (median), max depth, leaf size

### AABB (`include/Core/Geometry/AABB/`)
- Axis-aligned bounding box with min/max representation
- Utilities for intersection, containment, merging

---

## 8. Rendering System

### Architecture
- **`Renderer`** (`include/Core/Renderer/Renderer.h`) — manages OpenGL context, framebuffer clearing, ImGui integration, viewport/DPI
- **`IRenderPass`** — abstract interface: `execute(renderer, registry, camera)`
- **`MeshRenderPass`** — renders triangle meshes with shader programs
- **`VectorfieldRenderPass`** — renders vector fields as arrows using geometry shaders

### Shader Pipeline (GLSL 330 core)

**Point cloud rendering:**
- **Impostor spheres** (`impostor_spheres_vs/fs.glsl`): Renders points as screen-space spheres with correct depth. Fragment shader computes sphere normal from `gl_PointCoord`, adjusts `gl_FragDepth` for proper depth testing, and applies Phong shading.
- **Phong splatting** (`phong_splatting_vs/gs/fs.glsl`): 3-stage pipeline:
  - VS: transform points to camera space, output position + normal + color + radius
  - GS: expand each point into an oriented quad (triangle strip, 4 vertices) using Frisvad's orthonormal basis construction from the surface normal
  - FS: discard fragments outside unit circle (circular splat), apply full Phong lighting (ambient + Lambertian diffuse + specular with attenuation)

**Mesh rendering:**
- `surface_mesh_vs/fs.glsl` — standard mesh rendering
- `surface_mesh_vertex_normal_cs.glsl` — **compute shader** for GPU vertex normal computation

**Vector field rendering:**
- `vector_vs/gs/fs.glsl` — geometry shader expands line segments into arrow glyphs

**Object picking:**
- `picking_vs/fs.glsl` — renders entity IDs to a framebuffer for GPU-based picking

**Graph rendering:**
- `graph_vs/fs.glsl` — renders graph edges

### Camera System (`include/Core/Camera/`)
- Perspective/orthographic camera with view and projection matrices
- Uniform Buffer Object (UBO) binding for view/projection shared across all shaders

---

## 9. Transform System

### Files
- `include/Core/Transform/TransformComponent.h`
- `include/Core/Transform/WorldTransformComponent.h`
- `include/Core/Transform/TransformSystem.h`

### Design
- **`TransformComponent`**: local TRS (position as vec3, rotation as quaternion, scale as vec3). `matrix()` computes the model matrix as `Translate * Rotate * Scale`.
- **`WorldTransformComponent`**: accumulated world-space transform
- **`DirtyLocalTransform`**: tag component for incremental updates
- **`TransformSystem`**: propagates dirty local transforms through the hierarchy

---

## 10. Entity Hierarchy (`include/Core/Hierarchy.h`)

Parent-child relationships between entities:
- `set_parent(child, parent)` — establish relationship
- `destroy_entity` — cascading destruction through children

---

## 11. 3D Picking System

### Files
- `include/Core/Picker.h`, `include/Core/PickerSystem.h`

### Design
The `Picked` struct stores:
- Entity ID + `is_background` flag
- Picked vertex/edge/face indices
- Configurable pick radius
- Coordinate space mappings (screen, NDC, world, etc.)

Picking is done via a dedicated render pass that writes entity/primitive IDs to a framebuffer, then reads back the pixel under the cursor.

---

## 12. GPU Acceleration (CUDA)

### Files: `Cuda/`
- **K-means clustering** (`kmeans.cu`) — GPU-accelerated k-means
- **BVH construction** (`BVHCuda.h`) — bounding volume hierarchy on GPU
- **KD-Tree sampling** (`KDTreeSampling.cu`) — GPU-accelerated spatial sampling
- **Local Gaussians** (`LocalGaussians.h`) — local Gaussian fitting on GPU
- **Half-edge mesh** (`Hem.h`) — mesh operations on GPU

All CUDA code uses the `CUDA_HOST_DEVICE` macro for dual CPU/GPU compilation.

---

## 13. Math Foundation

### Custom Math Layer (`include/Core/MatVec.h`)
Dual math library approach:
- **GLM** for rendering math (Vector, Matrix, Quaternion templates wrapping glm types)
- **Eigen** for scientific computation (used in Gaussian, Laplacian, covariance code)

Custom utilities: `SafeNormalize`, 2D `perp`, manual 3x3 `determinant`/`inverse` (avoids Eigen overhead for small matrices).

### CUDA-compatible math (`GaussianUtils.h`)
Standalone vector/matrix ops using the GLM-based `Vector`/`Matrix`/`Quaternion` types with `CUDA_HOST_DEVICE` annotations, avoiding Eigen dependency in device code.

---

## 14. Asset Management

### Files
- `include/Core/AssetManager.h`, `AssetHandle.h`, `IAsset.h`, `IAssetLoader.h`

Handle-based asset system with loader abstraction. Assets are referenced by opaque handles, supporting deferred loading and caching.

---

## 15. Application Framework (`Apps/Application.h`)

Minimal application skeleton:
```cpp
Application app;
app.init(1280, 720, "My App");
app.run();    // main loop: begin_frame → update → end_frame → swap
app.cleanup();
```

Owns: `Engine`, `Platform`, `Window`, `Renderer`, `PickerSystem`.

---

## 16. File I/O

- **OBJ loading** via tinyobjloader
- **PLY loading** via happly
- **SurfaceMeshIo** / **PointCloudIo** — format-agnostic load/save

---

## 17. GUI System

Built on **ImGui** with extensions:
- **ImGuizmo** — 3D manipulation gizmos (translate, rotate, scale)
- **ImPlot** — data plotting
- **ImNodeFlow** — node graph editor
- **MetricsGui** — performance metrics overlay

Each Plugin/Module provides `render_menu()` (menu bar items) and `render_gui()` (inspector panels).

---

## 18. Registration Algorithm (ICP)

The `PluginIcp` implements **Iterative Closest Point** for aligning two point clouds or meshes. Additionally, `SurfaceMeshCompute.h` contains `PT1A` and `P1PX` functions for **CPD (Coherent Point Drift)** style registration with Gaussian parameters (sigma², c).

---

## Summary of Standout Features for Reimplementation

| Feature | Why It's Notable | Complexity |
|---------|-----------------|------------|
| **Gaussian Galerkin Laplacian** | Research-grade: FEM on implicit Gaussian surfaces | Very High |
| **Gaussian curvature analysis** | Principal curvatures from mixture level sets without meshes | High |
| **Halfedge mesh with property system** | Clean data/interface separation, PMP-derived | Medium |
| **Phong splatting pipeline** | 3-stage VS→GS→FS with Frisvad basis and circular splats | Medium |
| **Impostor sphere rendering** | Correct depth for point cloud spheres | Medium |
| **Covariance type hierarchy** | Multiple parameterizations (matrix, RS, quaternion+scale) | Medium |
| **Double-buffered command queue** | Thread-safe deferred execution | Low-Medium |
| **Laplacian eigendecomposition** | Both generalized and standard paths with quality checks | Medium |
| **CUDA Gaussian evaluation** | Same math code on CPU and GPU via `CUDA_HOST_DEVICE` | Medium |

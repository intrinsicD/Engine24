# Engine24 -- Architectural Patterns & Design Reference

A comprehensive catalog of every reusable pattern found in the Engine24 codebase.
Use this as a reference when building new geometry/graphics/ECS projects.

---

## Table of Contents

1. [Engine Architecture (ECS + Singleton + Service Locator)](#1-engine-architecture)
2. [Module System (Plugin Architecture)](#2-module-system)
3. [Property System (Type Erasure + SoA + Traits)](#3-property-system)
4. [Geometry Data Layer (Composition over Inheritance)](#4-geometry-data-layer)
5. [Geometric Traits Dispatch (Double Dispatch via Template Specialization)](#5-geometric-traits-dispatch)
6. [Spatial Data Structures (Octree, KD-Tree, BVH)](#6-spatial-data-structures)
7. [Laplacian / Spectral Computation (Lazy Evaluation + Validation)](#7-laplacian--spectral-computation)
8. [Gaussian Mixture Models (Quaternion Decomposition + Matrix-Free Methods)](#8-gaussian-mixture-models)
9. [CUDA / GPU Patterns](#9-cuda--gpu-patterns)
10. [Event System (Typed Pub-Sub)](#10-event-system)
11. [Camera & Transform (Dirty Flags + SRT Decomposition)](#11-camera--transform)
12. [Rendering / View Components](#12-rendering--view-components)
13. [GUI Integration (ImGui Module Pattern)](#13-gui-integration)
14. [Resource Pooling (Handle-Based Ownership)](#14-resource-pooling)
15. [Build System Patterns](#15-build-system-patterns)

---

## 1. Engine Architecture

**Files:** `include/Core/Engine.h`

### Pattern: Singleton + ECS + Service Locator + Dependency Injection

The `Engine` class wraps an `entt::registry` (ECS world state) and an `entt::dispatcher` (event bus) behind a singleton interface.

```cpp
// Singleton access
static Engine *Instance();
static entt::registry &State();
static entt::registry::context &Context();
static entt::dispatcher &Dispatcher();
```

**ECS (Entity-Component-System):** Components are attached to entities via template helpers:

```cpp
template<typename Component>
static bool has(entt::entity entity) {
    return State().all_of<Component>(entity);
}

// Lazy initialization -- get-or-create semantics
template<typename Component>
static Component &require(entt::entity entity) {
    return State().get_or_emplace<Component>(entity);
}
```

`require()` uses `get_or_emplace`, a **lazy initialization** idiom that prevents null-component errors. If the component doesn't exist, it's created with default values.

**Service Locator (via entt::context):** Modules are stored as singletons-by-type in the registry context:

```cpp
template<typename Module>
static Module &add_module() {
    return Context().emplace<Module>(Dispatcher());
}
```

The dispatcher is forwarded as a constructor argument -- a form of **dependency injection**.

**Double Buffering:** `handle_command_double_buffer()` and `handle_buffered_events()` queue commands/events during a frame and flush between frames, preventing mutation during iteration.

### How to reuse

- Use `entt::registry` as your central world state.
- Store per-entity data as components; store global/shared state in `registry::context`.
- Inject the dispatcher into modules at construction time.
- Provide `require<T>()` (get-or-emplace) as the default component accessor to eliminate null checks.

---

## 2. Module System

**Files:** `include/Core/Module/Module.h`

### Pattern: Template Method + Strategy + Composite

The `Module` base class defines a **lifecycle skeleton** with virtual hooks:

```cpp
class Module {
public:
    virtual void activate() {}
    virtual void deactivate() {}
    virtual void begin_frame() {}
    virtual void update() {}
    virtual void render() {}
    virtual void render_menu() {}
    virtual void render_gui() {}
    virtual void end_frame() {}
};
```

**Idempotent Activation Guard:**

```cpp
bool base_activate() {
    if (!activated) {
        activated = true;
        Log::Info("Activate {}", name);
        return true;
    } else {
        Log::Warn("Already active {}", name);
        return false;
    }
}
```

Every concrete module follows:

```cpp
void ModuleMesh::activate() {
    if (base_activate()) {
        // one-time setup here
    }
}
```

**Composite Pattern:** `Modules` container has the same lifecycle interface as `Module` but delegates to all contained modules:

```cpp
class Modules {
    std::vector<std::unique_ptr<Module>> modules;
    void begin_frame() { for (auto &m : modules) m->begin_frame(); }
    void update()      { for (auto &m : modules) m->update(); }
    // ...
};
```

**Layered Hierarchy:**

```
Module
  +-- GuiModule          (GUI-only modules)
  |     +-- ImGuiModule  (concrete ImGui integration)
  +-- ComponentModule<T> (parameterized by component type, adds pool management)
```

`ComponentModule<T>` combines **Abstract Factory** + **Object Pool** via `PoolHandle<T>`:

```cpp
virtual PoolHandle<T> create(entt::entity entity_id, const T &object) = 0;
virtual void remove(entt::entity entity_id) = 0;
```

### How to reuse

- Define a base class with virtual lifecycle hooks (activate, update, render, etc.).
- Use `base_activate()` / `base_deactivate()` guards to prevent double-init bugs.
- Store modules in a composite container with `std::unique_ptr` ownership.
- For resource-managing modules, parameterize with `ComponentModule<T>` to get pool + factory.

---

## 3. Property System

**Files:** `include/Core/Properties.h`

### Pattern: Type Erasure + Handle/Proxy + SoA + Traits

**Type Erasure:** `BasePropertyArray` defines a type-erased interface. `PropertyArray<T>` is the concrete typed implementation:

```cpp
class BasePropertyArray {
    virtual void reserve(size_t n) = 0;
    virtual void resize(size_t n) = 0;
    virtual void swap(size_t i0, size_t i1) = 0;
    virtual std::shared_ptr<BasePropertyArray> clone() const = 0;
};

template<class T>
class PropertyArray final : public BasePropertyArray { ... };
```

**Handle/Proxy Pattern:** `Property<T>` is a lightweight handle wrapping `shared_ptr<PropertyArray<T>>`:

```cpp
template<typename T>
class Property {
    std::shared_ptr<PropertyArray<T>> m_parray;
public:
    T &operator[](size_t i);
    T *data();
    std::vector<T> &vector();
    explicit operator bool() const { return m_parray != nullptr; }
};
```

**Struct-of-Arrays (SoA):** Each property is a contiguous `std::vector<T>`. `PropertyContainer` manages multiple such arrays in parallel, kept in sync by size. This is cache-friendly for iterating a single attribute across all elements.

**Prototype Pattern:** `clone()` provides polymorphic deep copying:

```cpp
std::shared_ptr<BasePropertyArray> clone() const override {
    auto sptr = std::make_shared<PropertyArray<T>>(m_name, m_value);
    sptr->m_data = m_data;
    return sptr;
}
```

**Traits-Based Extension:**

```cpp
StringTraits<T>::ToString(m_data[i])   // serialization
DimTraits<T>::GetDims(m_value)          // dimensionality query
```

New types extend the property system by specializing these traits -- no modification to `PropertyArray` needed.

**bool Specialization Guard:** `std::vector<bool>` doesn't provide contiguous storage, so `data()` is explicitly disabled:

```cpp
template<>
inline const bool *PropertyArray<bool>::data() const {
    assert(false);
    return nullptr;
}
```

### How to reuse

- Use type erasure (virtual base + templated derived) for heterogeneous collections.
- Provide lightweight handle types that wrap shared_ptr to the storage.
- Use SoA layout for cache-friendly iteration.
- Extend serialization and queries via trait specializations, not class modification.
- Always guard against `vector<bool>` in generic code.

---

## 4. Geometry Data Layer

**Files:** `include/Core/Geometry/Mesh/SurfaceMesh.h`, `PointCloud/PointCloud.h`, `Graph/Graph.h`

### Pattern: Composition over Inheritance (Data + Interface)

All three geometry types follow the same structural template:

```cpp
class SurfaceMesh {
    MeshData data;                  // plain aggregate -- raw storage
    HalfedgeMeshInterface interface; // non-owning facade over data
};
```

The `data` member owns the raw arrays. The `interface` member holds a reference to `data` and provides the manipulation API.

**Critical Pattern: Reference Rebinding on Copy/Move**

After any copy or move, the `interface` must be rebound to `this->data`:

```cpp
SurfaceMesh(const SurfaceMesh &other)
    : data(other.data),
      interface(data) {}  // rebind to OWN data

SurfaceMesh &operator=(const SurfaceMesh &other) {
    if (this != &other) {
        data = other.data;
        interface = HalfedgeMeshInterface(data);  // reconstruct on own data
    }
    return *this;
}
```

Without this, the interface would point at the source object's data -- a dangling reference bug.

### How to reuse

- Separate raw storage (data) from algorithms/API (interface) via composition.
- When a non-owning interface holds a reference to the owning data member, **always rebind** in copy/move constructors and assignment operators.
- This pattern makes it easy to swap interfaces or provide multiple interfaces over the same data.

---

## 5. Geometric Traits Dispatch

**Files:** `include/Core/Geometry/AABB/AABB.h`, `GeometricTraits.h`

### Pattern: Double Dispatch via Partial Template Specialization

Geometric operations are defined as trait struct specializations, not member functions:

```cpp
// Forward declarations (GeometricTraits.h):
template<typename Object1, typename Object2> struct ClosestPointTraits;
template<typename Object1, typename Object2> struct SquaredDistanceTraits;
template<typename Object1, typename Object2> struct ContainsTraits;
template<typename Object1, typename Object2> struct IntersectsTraits;
template<typename Object1, typename Object2> struct IntersectionTraits;
```

Concrete specializations provided per geometry pair:

```cpp
template<typename T>
struct ContainsTraits<AABB<T>, Vector<T, 3>> {
    static bool contains(const AABB<T> &aabb, const Vector<T, 3> &point) { ... }
};

template<typename T>
struct ContainsTraits<AABB<T>, AABB<T>> {
    static bool contains(const AABB<T> &a, const AABB<T> &b) { ... }
};
```

**VecTraits -- Math Library Adapter:**

```cpp
template<typename S, int L, glm::qualifier Q>
struct VecTraits<glm::vec<L, S, Q>> {
    static glm::vec<L,S,Q> cwiseMin(...);
    static glm::vec<L,S,Q> cwiseMax(...);
    static S dot(...);
};
```

This wraps GLM behind a uniform interface, making it possible to swap math libraries by providing a different `VecTraits` specialization.

**StringTraits -- External Serialization:**

```cpp
template<typename T>
struct StringTraits<AABB<T>> {
    static std::string ToString(const AABB<T> &aabb);
};
```

### How to reuse

- Define geometric operations as trait templates with two type parameters.
- Each geometry type provides its own specializations in its own header.
- New geometry types can add operations without modifying existing code (Open/Closed Principle).
- Wrap your math library behind a `VecTraits` / `MatTraits` adapter for portability.
- Keep serialization external via `StringTraits`.

---

## 6. Spatial Data Structures

**Files:** `include/Core/Octree.h`, `Cuda/BVHCuda.h`

### Pattern: Flat-Array Tree + Strategy + Branch-and-Bound

**Flat Node Pool:** Nodes are stored in a contiguous array, referencing children by index:

```cpp
struct Node {
    std::array<size_t, 8> children;  // index-based, not pointer-based
    AABB<float> aabb;
    // ...
};
// Null sentinel: std::numeric_limits<size_t>::max()
```

This is cache-friendly and avoids pointer chasing.

**Strategy Pattern (SplitPolicy):**

```cpp
struct SplitPolicy {
    SplitPoint split_point = SplitPoint::Center;  // Center, Mean, or Median
    bool tight_children = false;
    float epsilon = 0.0f;
};
```

**Loose Octree with Straddlers:** Elements spanning multiple octants are stored at the parent node rather than duplicated into children.

**Best-First KNN (Branch-and-Bound):**

```cpp
std::priority_queue<Trav, std::vector<Trav>, std::greater<Trav>> pq;
// + BoundedHeap<QueueElement> for k-best results
// Prune branches where distance > current k-th best (tau)
```

**Iterative Stack-Based Range Queries:**

```cpp
std::vector<size_t> stack{0};
while (!stack.empty()) {
    size_t node_idx = stack.back();
    stack.pop_back();
    // ... check intersections, push children ...
}
```

**Traits Integration:** The octree delegates all geometric predicates to the traits system:

```cpp
IntersectsTraits<AABB<float>, AABB<float>>::intersects(node.aabb, query_aabb);
SquaredDistanceTraits<AABB<float>, Vector<float,3>>::squared_distance(node.aabb, point);
```

**Abstract Interface for Spatial Queries:**

```cpp
class SpatialHierarchyQuery {
    virtual void build(const std::vector<Vector<float, 3>> &positions) = 0;
    virtual QueryResult knn_query(...) const = 0;
    virtual QueryResult radius_query(...) const = 0;
    virtual QueryResult closest_query(...) const = 0;
};
```

Both `BVHCuda` and CPU `KDTree` implement this, allowing polymorphic swapping of backends.

### How to reuse

- Store tree nodes in a flat array with index-based children (not pointers).
- Make the split strategy runtime-configurable.
- Use `BoundedHeap` + priority queue for KNN with branch pruning.
- Use explicit stack instead of recursion for traversal.
- Decouple geometric predicates via traits so the tree code never hardcodes geometry math.
- Define an abstract query interface to swap CPU/GPU backends.

---

## 7. Laplacian / Spectral Computation

**Files:** `include/Core/LaplacianOperator.h`

### Pattern: Lazy Evaluation + Dependency Chain + Precondition Validation

**Memoized Computation with Dependency Chain:**

```cpp
void create_M_inv(bool force = false) {
    if (!force && M_inv_exists()) return;  // memoization guard
    // ... expensive computation ...
}

void create_L(bool force = false) {
    if (!force && L_exists()) return;
    create_M_inv(force);    // dependency: L needs M_inv
    L = M_inv * S;
}
```

The `force` parameter allows cache invalidation when input data changes.

**Precondition Validation (Diagnostic Pattern):**

```cpp
auto result = AnalyzeLaplacian(S, &M);
if (!result.symmetric)           Log::Error("S is not symmetric");
if (!result.zero_row_sum)        Log::Error("S rows don't sum to zero");
if (!result.nonpos_offdiag)      Log::Error("S has positive off-diagonal entries");
if (!result.diagonally_dominant) Log::Error("S is not diagonally dominant");
if (!result.M_spd)               Log::Error("M is not SPD");
```

This validates mathematical invariants (symmetry, row sums, diagonal dominance, SPD) before proceeding.

### How to reuse

- Use memoization guards (`if (!force && exists()) return`) for expensive derived quantities.
- Chain dependencies so computing L auto-triggers computing M_inv.
- Provide a `force` flag for explicit cache invalidation.
- Validate matrix properties (symmetry, definiteness, etc.) with a dedicated diagnostic function before proceeding with numerical algorithms.

---

## 8. Gaussian Mixture Models

**Files:** `include/Core/Gaussian/GaussianUtils.h`, `GaussianMixtureInterface.h`, `GmmUtils.h`

### Pattern: Quaternion Decomposition + Matrix-Free Hessian + Galerkin FEM

**Quaternion + Diagonal Decomposition (avoiding full 3x3 storage):**

Instead of storing full covariance matrices, the codebase factors `Sigma = R * diag(sigma^2) * R^T` and stores a quaternion `q` (rotation R) + 3 diagonal values:

```cpp
const Vector<T, 3> y = rotate_by_unit_quat_conjugate(quat, x - mean);
const T md2 = (y.x * inv_sigma.x)^2 + (y.y * inv_sigma.y)^2 + (y.z * inv_sigma.z)^2;
```

This saves memory and is GPU-friendly (7 floats vs 9 for a symmetric 3x3).

**Matrix-Free Hessian (Av-Products):**

The "lean" variant never materializes the Hessian matrix. Instead it computes `H * v` on-the-fly:

```cpp
auto H_times_v = [&](const Vector<T, 3> &v) -> Vector<T, 3> {
    // For each Gaussian i:
    //   Hv += f_i * [ (g_i . v) * g_i - A_i * v ]
    // where A_i * v = apply_Av(q, lambda, v) -- no matrix formed
};
```

`apply_Av` computes `R * diag(lambda) * R^T * v` via three quaternion rotations, avoiding matrix storage entirely.

**Galerkin FEM Assembly on GMM Level Sets:**

1. Compute product Gaussian parameters: `mu_ij`, `Sigma_ij`
2. Project to the level set surface via Newton iteration
3. Build tangent-plane basis and project covariances to 2D
4. Compute overlap K_ij, mass M_ij, and stiffness A_ij integrals
5. Assemble into sparse Eigen matrices via `Eigen::Triplet<T>`

**Dual Math Library Support (GLM vs Eigen):**

`MatTraits` and `VecTraits` abstract over both libraries:

```cpp
// Eigen path:
Matrix<T, 3, 3> inv = (Sigma_i + Sigma_j).inverse();
// GLM path:
Matrix<T, 3, 3> inv = MatTraits<Matrix<T, 3, 3>>::inverse(Sigma_i_inv + Sigma_j_inv);
```

### How to reuse

- Factor covariance as quaternion + diagonal to reduce storage and enable GPU-friendly computation.
- Use matrix-free Hessian-vector products (Av-products) instead of forming full matrices.
- Wrap math library calls behind `MatTraits`/`VecTraits` to support multiple backends.
- For FEM on implicit surfaces: project to the surface, build local tangent frames, assemble via Eigen triplets.

---

## 9. CUDA / GPU Patterns

**Files:** `Cuda/src/kmeans.cu`, `Cuda/src/local_gaussians.cu`, `Cuda/src/hem_test.cu`

### Pattern: DeviceData/DeviceDataPtr Pair + SoA + Dual-Target Math

**DeviceData / DeviceDataPtr Separation:**

```cpp
struct KmeansDeviceData {
    thrust::device_vector<vec3> positions;     // OWNS GPU memory
    thrust::device_vector<unsigned int> labels;
    KmeansDeviceDataPtr get_ptrs() { ... }     // extracts raw pointers
};

struct KmeansDeviceDataPtr {
    thrust::device_ptr<vec3> d_positions;      // lightweight, kernel-passable
    thrust::device_ptr<unsigned int> d_labels;
};
```

The "Data" struct manages lifetime on the host side. The "Ptr" struct is a lightweight pointer bundle that can be captured by device lambdas. This pattern repeats identically across all CUDA modules.

**Host-Device Transfer Pipeline:**

1. Convert engine types (`Vector<float,3>`) to CUDA types (`vec3`) on the host
2. Upload to `thrust::device_vector`
3. Execute kernels
4. Copy back and convert via `DeviceToHost()` functions

**Structure-of-Arrays (SoA) for GPU:**

All CUDA data uses separate `thrust::device_vector` per attribute (never AoS):

```cpp
thrust::device_vector<vec3> means;
thrust::device_vector<mat3> covs;
thrust::device_vector<float> weights;
```

**CUDA_HOST_DEVICE for Portable Math:**

All math functions in `GaussianUtils.h` and `MatVec.h` are annotated `CUDA_HOST_DEVICE`, enabling single-source compilation for both CPU and GPU.

**Two Kernel Launch Styles:**

```cpp
// Style 1: thrust::for_each with device lambda
thrust::for_each(thrust::device,
    thrust::make_counting_iterator<uint32_t>(0),
    thrust::make_counting_iterator<uint32_t>(N),
    [ptrs] __device__(uint32_t idx) { ... });

// Style 2: Traditional CUDA kernel
__global__ void my_kernel(...) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) { ... }
}
// Launch: my_kernel<<<numBlocks, 256>>>(...);
```

**Fixed-Size Per-Thread Arrays:**

```cpp
unsigned int indices[32];  // stack-allocated per thread, no dynamic alloc
```

**Atomic Accumulation:**

```cpp
atomicAdd(&((*new_sum)[0]), query[0]);
// Custom atomicMaxFloat via atomicCAS for unsupported operations
```

### How to reuse

- Separate GPU memory ownership (DeviceData) from kernel-passable pointers (DeviceDataPtr).
- Always use SoA layout for GPU data.
- Mark all shared math functions `CUDA_HOST_DEVICE` for single-source portability.
- Provide `DeviceToHost()` conversion functions with explicit type mapping.
- Use fixed-size stack arrays in kernels to avoid dynamic allocation.

---

## 10. Event System

**Files:** `include/Events/EventsCallbacks.h`, `include/Events/EventsKeys.h`

### Pattern: Typed Publish-Subscribe (Fully Decoupled)

Events are plain structs, one per event type:

```cpp
namespace Events::Callback {
    struct MouseCursor { double xpos, ypos; };
    struct MouseButton { int button, action, mods; };
    struct Drop { int count; const char **paths; };
}
namespace Events::Key {
    struct F { int action; };
    struct C { int action; };
}
```

**Subscription in activate(), disconnection in deactivate():**

```cpp
void ModuleCamera::activate() {
    Engine::Dispatcher().sink<Events::Callback::MouseCursor>()
        .connect<&on_mouse_cursor>();
}
void ModuleCamera::deactivate() {
    Engine::Dispatcher().sink<Events::Callback::MouseCursor>()
        .disconnect<&on_mouse_cursor>();
}
```

For member functions:

```cpp
Engine::Dispatcher().sink<Events::Callback::Drop>()
    .connect<&ModuleMesh::on_drop_file>(this);
```

### How to reuse

- Define one struct per event type (no inheritance, no enum-based dispatch).
- Use `entt::dispatcher` for type-safe pub-sub.
- Connect during activation, disconnect during deactivation -- this prevents dangling listeners.
- Modules never hold references to each other; they communicate only through events.

---

## 11. Camera & Transform

**Files:** `include/Core/Camera/Camera.h`, `include/Core/Transform/TransformComponent.h`

### Pattern: Dirty Flags + SRT Decomposition + UBO Upload

**Dirty-Flag GPU Upload:**

```cpp
if (camera.dirty_view) {
    ubo.buffer_sub_data(glm::value_ptr(camera.view), sizeof(camera.view));
    camera.dirty_view = false;
}
if (camera.dirty_proj) {
    ubo.buffer_sub_data(glm::value_ptr(camera.proj), sizeof(camera.proj), sizeof(camera.view));
    camera.dirty_proj = false;
}
```

Camera data is uploaded to a **Uniform Buffer Object** bound at binding point 0, shared across all shaders.

**SRT Decomposition:**

```cpp
struct TransformComponent {
    Vector<float, 3> position;
    Quaternion<float> rotation;
    Vector<float, 3> scale;
    Matrix<float, 4, 4> matrix() { return T * R * S; }
};
```

`DirtyLocalTransform` is an **empty tag component** used as a dirty flag in the ECS.

**Auto-Fit on Load:**

```cpp
mat4 T_to_origin  = translate(mat4(1), -local.aabb.center());
mat4 S_uniform    = scale(mat4(1), vec3(uniform_scale));
mat4 T_to_view    = translate(mat4(1), view_center);
mat4 model_matrix = T_to_view * S_uniform * T_to_origin;
```

This normalizes loaded geometry to fit the camera view.

### How to reuse

- Store camera matrices + dirty flags; only upload to GPU when dirty.
- Use a UBO for camera data shared across all shaders.
- Decompose transforms into position/rotation/scale for intuitive manipulation; compose to mat4 for rendering.
- Use empty tag components as dirty flags in ECS.
- Auto-fit loaded geometry by centering and uniform-scaling to the view.

---

## 12. Rendering / View Components

**Files:** `src/Core/ModuleGraphView.cpp`

### Pattern: View Component + Named Buffer Registry

A `GraphView` struct (ECS component) bundles all GPU state per entity:

```cpp
struct GraphView {
    VAO vao;
    ShaderProgram program;
    bool visible;
    // ... attribute bindings, uniforms
};
```

**Setup** creates/populates GPU buffers from property arrays. **Render** iterates all entities with the view component:

```cpp
for (auto [entity, view] : Engine::State().view<GraphView>().each()) {
    if (!view.visible) continue;
    view.program.use();
    view.vao.bindAndDraw();
}
```

**Named Buffer Registry (OpenGLState):**

```cpp
auto b_position = openGlState.get_buffer(property_name);
if (!b_position) {
    b_position = ArrayBuffer();
    b_position.create();
    openGlState.register_buffer(property_name, b_position);
}
```

This prevents duplicate buffer creation and provides name-based lookup for GPU resources.

### How to reuse

- Bundle all GPU state (VAO, shaders, uniforms) into an ECS component per entity.
- Use `registry.view<ViewComponent>()` to batch-render all entities of a type.
- Track GPU buffers by name in a per-entity registry to avoid duplication.

---

## 13. GUI Integration

**Files:** All `Module*.cpp` files

### Pattern: Three-Layer GUI with Static Toggle

Every module implements up to three GUI hooks:

| Hook | Purpose | Scope |
|------|---------|-------|
| `render_menu()` | Menu bar items | Always runs |
| `render_gui()` | Standalone windows | Toggled by `static bool` |
| `show_gui(entity_id)` | Entity-specific content | Called from `render_gui()` |

**Toggle Pattern:**

```cpp
static bool gui_enabled = false;

void ModuleMesh::render_menu() {
    if (ImGui::BeginMenu("Module")) {
        ImGui::MenuItem("Info", nullptr, &gui_enabled);
        // ...
    }
}

void ModuleMesh::render_gui() {
    if (!gui_enabled) return;
    // ... render window ...
}
```

**Picked Entity Pattern:** GUI operates on the currently-picked entity:

```cpp
auto &picked = Engine::Context().get<Picked>();
show_gui(picked.entity.id);
```

### How to reuse

- Separate menu registration from window rendering from entity-specific content.
- Use file-scoped `static bool` for window toggle state, wired to `ImGui::MenuItem`.
- Store the "picked/selected" entity in the ECS context; GUI modules read it to show context-sensitive panels.

---

## 14. Resource Pooling

**Files:** `src/Core/ModuleMesh.cpp`, `include/Core/Module/Module.h`

### Pattern: Handle-Based Pool with Smart Handles

```cpp
auto &pool = Engine::Context().get<MeshPool>();
MeshHandle handle = pool.create_smart_handle(object);
Engine::State().emplace<MeshHandle>(entity, handle);
```

- The **pool** owns the actual mesh data.
- The **handle** is a lightweight index+generation pair stored as an ECS component.
- Multiple entities can share the same mesh data via handles.
- Smart handles manage reference counting for automatic cleanup.

### How to reuse

- Store large resources (meshes, textures) in a central pool.
- Give entities lightweight handles (index + generation) instead of owning the data.
- Use smart handles for automatic reference-counted cleanup.

---

## 15. Build System Patterns

**Files:** `CMakeLists.txt`, `CopyShaders.cmake`

### Pattern: Monolithic Library + Asset Pipeline

**Single Library Target:**

```cmake
project(Engine24 LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
add_library(Engine24)
# Sources accumulated via add_subdirectory
```

**CUDA as First-Class Language:** Declared in `project()` so CMake handles `.cu` compilation natively.

**Reusable Asset Copy Function:**

```cmake
include(${CMAKE_SOURCE_DIR}/CopyShaders.cmake)
copy_shaders(${SHADER_DIR} ${SHADER_OUTPUT_DIR})
```

Used for both shaders and fonts.

**Directory Structure:**

```
include/   -- public headers
src/       -- implementation
ext/       -- third-party (git submodules)
Apps/      -- executables
Graphics/  -- shaders in Graphics/glsl
Cuda/      -- GPU compute
```

### How to reuse

- Use a single library target with sources from multiple subdirectories.
- Declare CUDA in `project(LANGUAGES)` for native compilation support.
- Create reusable CMake functions for asset deployment (shaders, fonts, data files).
- Keep third-party dependencies as git submodules in `ext/`.

---

## Quick Reference: All Patterns at a Glance

| # | Pattern | Location | Key Benefit |
|---|---------|----------|-------------|
| 1 | Singleton + ECS + Service Locator | `Engine.h` | Single entry point, type-safe global state |
| 2 | Lazy Initialization (`get_or_emplace`) | `Engine::require<T>()` | No null-component errors |
| 3 | Double Buffering (command queue) | `Engine.h` | Safe mutation during iteration |
| 4 | Template Method + Lifecycle Hooks | `Module.h` | Uniform module lifecycle |
| 5 | Idempotent Activation Guard | `Module::base_activate()` | Prevents double-init bugs |
| 6 | Composite (module container) | `Modules` class | Uniform single/multi dispatch |
| 7 | Abstract Factory + Object Pool | `ComponentModule<T>` | Pooled resource management |
| 8 | Type Erasure | `BasePropertyArray` | Heterogeneous property storage |
| 9 | Handle/Proxy | `Property<T>` | Lightweight typed access |
| 10 | Struct-of-Arrays (SoA) | `PropertyContainer` | Cache-friendly iteration |
| 11 | Prototype (clone) | `BasePropertyArray::clone()` | Polymorphic deep copy |
| 12 | Traits/Policy | `StringTraits`, `DimTraits` | Open extension without modification |
| 13 | Composition over Inheritance | `SurfaceMesh`, `PointCloud`, `Graph` | Data/interface separation |
| 14 | Reference Rebinding | Copy/move ctors | Prevents dangling references |
| 15 | Double Dispatch (template specialization) | `GeometricTraits` | Type-pair operation dispatch |
| 16 | Math Library Adapter | `VecTraits`, `MatTraits` | Library portability |
| 17 | Flat-Array Tree | `Octree` | Cache-friendly spatial indexing |
| 18 | Strategy (runtime policy) | `SplitPolicy` | Configurable tree construction |
| 19 | Branch-and-Bound KNN | `Octree::query_knn` | Efficient nearest-neighbor search |
| 20 | Lazy Eval + Dependency Chain | `LaplacianMatrices` | Avoid redundant computation |
| 21 | Precondition Validation | `AnalyzeLaplacian()` | Catches math errors early |
| 22 | Quaternion Decomposition | `GaussianUtils.h` | Compact covariance storage |
| 23 | Matrix-Free Hessian | `GaussianUtils.h` | No matrix materialization |
| 24 | DeviceData/DeviceDataPtr | All `.cu` files | Separate ownership from kernel args |
| 25 | `CUDA_HOST_DEVICE` portable math | `GaussianUtils.h`, `MatVec.h` | Single-source CPU+GPU |
| 26 | Typed Pub-Sub Events | `Events/*.h` | Fully decoupled modules |
| 27 | Dirty Flags + UBO Upload | `Camera`, `Transform` | Minimal GPU transfers |
| 28 | Tag Components as Dirty Flags | `DirtyLocalTransform` | Zero-cost ECS dirty marking |
| 29 | View Component | `GraphView` | Per-entity GPU state bundle |
| 30 | Named Buffer Registry | `OpenGLState` | Prevents duplicate GPU buffers |
| 31 | Three-Layer GUI | All modules | Separated menu/window/entity GUI |
| 32 | Handle-Based Pool | `MeshPool` + `MeshHandle` | Shared resource ownership |

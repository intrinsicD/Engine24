# Engine24 - Excellent Patterns Report

A curated catalog of the well-designed, reusable architectural patterns found in the Engine24 codebase. Every pattern below is worth adopting in other C++ projects.

---

## 1. Centralized Engine Singleton with EnTT Registry

**Files:** `include/Core/Engine.h`

The engine centralizes all global state into a single `entt::registry`, with access through static methods. This eliminates scattered global state while keeping access ergonomic.

```cpp
struct Engine {
    static entt::registry &State();          // Global ECS state
    static entt::registry::context &Context(); // Module/service locator
    static entt::dispatcher &Dispatcher();     // Event bus

    template<typename Component>
    static Component &require(entt::entity entity) {
        return State().get_or_emplace<Component>(entity);
    }

    template<typename Module>
    static Module &add_module() {
        return Context().emplace<Module>(Dispatcher());
    }
};
```

**Why this is excellent:**
- `entt::registry::context` doubles as a **service locator** - modules register themselves into it, making them retrievable by type without a custom DI framework.
- `require()` uses `get_or_emplace` which is a "lazy initialization" pattern - components are created on first access, eliminating ordering headaches.
- The static interface avoids passing the engine pointer through every function signature while still having a concrete instance underneath (not a raw global).

**Reuse recipe:** Any project needing centralized state + service location + event dispatch. Replace `entt::registry` with your preferred ECS or just use the context as a typed service locator.

---

## 2. Type-Erased Property Container System

**Files:** `include/Core/Properties.h`

A fully generic, dynamically-typed property system that stores heterogeneous data in parallel arrays, accessed by string name with compile-time type safety at the access site.

```
BasePropertyArray (virtual interface)
  └── PropertyArray<T> (concrete typed storage, backed by std::vector<T>)

Property<T> (lightweight typed handle, holds shared_ptr to PropertyArray<T>)

PropertyContainer (owns vector<shared_ptr<BasePropertyArray>>, manages lifecycle)
```

**Key design decisions:**
- **Type erasure via virtual base class** - `BasePropertyArray` defines `reserve()`, `resize()`, `push_back()`, `swap()`, `clone()` so the container can manage all arrays uniformly without knowing their types.
- **Shared ownership via `shared_ptr`** - `Property<T>` handles share ownership of the underlying `PropertyArray<T>`, so handles remain valid even if the container is modified.
- **`get_or_add()` pattern** - Idempotent property creation. Call it anywhere without worrying if the property already exists.
- **Deep copy semantics** - `PropertyContainer::operator=` clones every property array, making value semantics work correctly for geometry data.
- **Dimension introspection** - `dims()` on each property enables filtering properties by dimensionality (e.g., "give me all 3D vector properties").

```cpp
// Usage
PropertyContainer container;
auto positions = container.get_or_add<Vector3>("v:position");
auto normals   = container.get_or_add<Vector3>("v:normal");
container.push_back(); // extends ALL properties in lockstep
positions[0] = {1, 2, 3};
```

**Why this is excellent:** This is the same pattern used in production mesh processing libraries (PMP, OpenMesh, CGAL) for good reason. It gives you struct-of-arrays performance with dynamic schema flexibility. The `"v:position"` naming convention with namespace prefixes is also clean.

**Reuse recipe:** Any data-oriented system where entities have extensible attributes: geometry, particle systems, database rows, spreadsheet cells, ECS component storage.

---

## 3. Generational Object Pool with Reference-Counted Handles

**Files:** `include/Core/Pool/Pool.h`, `include/Core/Pool/PoolHandle.h`

A pool allocator with generational handles that prevent use-after-free, combined with automatic reference counting for lifecycle management.

**Pool:**
- Stores objects in a `PropertyContainer` (reusing pattern #2).
- Maintains a free list (`std::queue<size_t>`) for O(1) slot recycling.
- Each slot has a **generation counter** that increments on reuse.

**PoolHandle:**
- Stores `{pool*, index, generation}`.
- Copy increments ref count; move transfers ownership without ref count change.
- Destructor decrements ref count; when it hits zero, the slot is returned to the free list.
- Provides `operator*()`, `operator->()`, and implicit conversion to `T&`.

```cpp
Pool<Mesh> mesh_pool;
PoolHandle<Mesh> h = mesh_pool.create_smart_handle(Mesh{});
// h acts like a smart pointer
h->vertices.push_back();
// Copy increases ref count
PoolHandle<Mesh> h2 = h;
// When both go out of scope, the slot is recycled
```

**Why this is excellent:**
- Generational handles are the gold standard for safe references in pool allocators (used by Flecs, Bevy, Unity DOTS).
- Building the pool on top of `PropertyContainer` means pool metadata (ref counts, generations) are themselves property arrays - a beautiful composition of patterns.
- The ref counting is manual but correct (proper copy/move/destruct semantics with self-assignment protection).

**Reuse recipe:** Resource management in games, GPU resource handles, any system where objects are frequently created/destroyed and you need stable references.

---

## 4. Module/Plugin Lifecycle Architecture

**Files:** `include/Core/Module/Module.h`, `include/Core/Plugin.h`

A clean lifecycle abstraction for engine subsystems with explicit activation, frame hooks, and event-driven communication.

```cpp
class Module {
    virtual void activate();    // Register event callbacks
    virtual void deactivate();  // Unregister event callbacks
    virtual void begin_frame();
    virtual void update();
    virtual void render();
    virtual void render_menu();
    virtual void render_gui();
    virtual void end_frame();
protected:
    bool base_activate();   // Idempotent activation guard with logging
    bool base_deactivate(); // Idempotent deactivation guard with logging
};
```

**Key design decisions:**
- **Activation guards** - `base_activate()` returns false if already active, preventing double-initialization bugs. Subclasses call it at the top of their `activate()`.
- **Explicit activate/deactivate** - Rather than relying on constructor/destructor for event registration, this separates object lifetime from active participation. Modules can exist without being active.
- **Frame lifecycle hooks** - The `begin_frame` / `update` / `render` / `render_menu` / `render_gui` / `end_frame` sequence gives clear ordering guarantees.
- **Plugin extends Module** - Plugins are modules with additional GUI capabilities, creating a clean hierarchy: `Module -> GuiModule -> Plugin`.

**Reuse recipe:** Any application with pluggable subsystems: game engines, editor tools, audio workstations, simulation frameworks.

---

## 5. Typed Event System with Template Events

**Files:** `include/Events/EventsMain.h`, `include/Events/EventsEntity.h`

Events are plain structs dispatched through EnTT's dispatcher. Entity-related events are templated on the component type, giving compile-time event specificity.

```cpp
// Lifecycle events - empty marker structs
namespace Events {
    struct Initialize {};
    struct Startup {};
    struct Synchronize {};
    struct Shutdown {};
}

// Entity events - templated on component type
namespace Events::Entity {
    template<typename Component> struct PreAdd  { entt::entity entity_id; };
    template<typename Component> struct PostAdd { entt::entity entity_id; };
    template<typename Component> struct PreRemove { entt::entity entity_id; };
    template<typename Component> struct PostRemove { entt::entity entity_id; };
}
```

**Why this is excellent:**
- `PreAdd<Mesh>` and `PreAdd<PointCloud>` are **different types** at compile time, so you can subscribe to mesh additions without receiving point cloud additions. No runtime type checks, no string matching.
- Empty marker structs for lifecycle events have zero runtime cost.
- The Pre/Post pattern enables validation before changes and reaction after changes (transaction-like semantics).

**Reuse recipe:** Any event-driven architecture. The template-on-component trick works anywhere you have typed categories of events.

---

## 6. Command Pattern with Double Buffering

**Files:** `include/Commands/Command.h`, `include/Commands/CommandDoubleBuffer.h`

A classic command pattern with a practical twist: double-buffered execution so commands enqueued during execution don't interfere with the current batch.

```cpp
struct AbstractCommand {
    virtual void execute() const = 0;
    std::string name; // for debugging/logging
};

struct Task : AbstractCommand {
    std::function<void()> callback;
};

struct CompositeCommand : AbstractCommand {
    CompositeCommand &add_command(std::shared_ptr<AbstractCommand> command);
    // executes all sub-commands in order
};

// Typed command stubs for component lifecycle
template<typename Component> struct Load    : AbstractCommand { entt::entity entity_id; };
template<typename Component> struct Setup   : AbstractCommand { entt::entity entity_id; };
template<typename Component> struct Cleanup : AbstractCommand { entt::entity entity_id; };
```

**Double buffer:**
```cpp
struct DoubleCommandBuffer {
    CommandBuffer &current(); // read from this
    CommandBuffer &next();    // write to this
    void swap_buffers();      // swap after processing current
    void handle();            // process current, then swap
};
```

**Why this is excellent:**
- **Double buffering** solves the "commands spawning commands" problem - new commands go into `next()` while `current()` is being drained, avoiding infinite loops or missed commands.
- **`CompositeCommand`** gives you transaction-like grouping for free.
- **Typed `Load`/`Setup`/`Cleanup` templates** provide a standardized component lifecycle protocol. The default implementations log a TODO, so you immediately see what needs implementing.
- Every command carries a `name` string - invaluable for debugging command queues.

**Reuse recipe:** Undo/redo systems, deferred rendering commands, network command queues, any producer-consumer pipeline where producers and consumers may overlap.

---

## 7. GLM-Eigen Zero-Copy Interop Layer

**Files:** `include/Core/GlmToEigen.h`

A bridge that lets you use GLM types (optimized for graphics/GPU) and Eigen types (optimized for linear algebra) interchangeably, without copying data.

```cpp
// Zero-copy mapping: creates an Eigen::Map over GLM memory
template<typename T, int N, glm::qualifier Q>
Eigen::Map<Eigen::Matrix<T, N, 1>> Map(glm::vec<N, T, Q> &data) {
    return Eigen::Map<Eigen::Matrix<T, N, 1>>(glm::value_ptr(data), N);
}

// Unified pointer access regardless of library
template<typename T, int N, glm::qualifier Q>
T *DataPtr(glm::vec<N, T, Q> &data) { return glm::value_ptr(data); }

template<typename T, int N>
T *DataPtr(Eigen::Vector<T, N> &data) { return data.data(); }
```

**Why this is excellent:**
- `Eigen::Map` creates a view over existing memory - no allocation, no copy. You can call Eigen's SVD on a GLM matrix stored in a vertex buffer.
- `DataPtr()` provides a single generic entry point for any code that just needs a raw pointer, regardless of which math library the data lives in.
- Both const and non-const overloads are provided, preserving const-correctness.

**Reuse recipe:** Any project using two math libraries (GLM+Eigen is extremely common in graphics research). This pattern generalizes to any pair of libraries with compatible memory layouts.

---

## 8. Configurable Scalar/Index Type System

**Files:** `include/Core/Types.h`, `include/Core/EngineDefines.h`

Build-time switches that let the entire engine run in float or double precision, and with 32-bit or 64-bit indices.

```cpp
// Controlled by CMake defines
#ifdef BCG_SCALAR_TYPE_64
    using ScalarType = double;
#else
    using ScalarType = float;
#endif

#ifdef BCG_INDEX_TYPE_64
    using IndexType = uint64_t;
#else
    using IndexType = uint32_t;
#endif

// All downstream types derive from these
using PointType    = Vector<ScalarType, 3>;
using NormalType   = Vector<ScalarType, 3>;
using ColorType    = Vector<ScalarType, 3>;
using TexCoordType = Vector<ScalarType, 2>;
```

**Why this is excellent:**
- A single `#define` propagates precision changes through the entire codebase. No hunting for hardcoded `float` types.
- Index type configurability means the engine can handle meshes with >4 billion elements when needed, or save memory with 32-bit indices by default.
- The named type aliases (`PointType`, `NormalType`, `ColorType`) convey semantic meaning while being structurally identical - self-documenting code.

**Reuse recipe:** Scientific computing, CAD/geometry processing, any domain where precision requirements vary between applications.

---

## 9. Geometry Data Model with Halfedge Topology

**Files:** `include/Core/Geometry/GeometryData.h`, `include/Core/Geometry/Mesh/MeshInterface.h`

A clean geometry data model that separates **storage** from **algorithms** using the Interface pattern, built on top of the property container system.

**Storage layer (data structs):**
```cpp
struct Vertices  : PropertyContainer { /* + deleted tracking, iterators */ };
struct Halfedges : PropertyContainer { /* + deleted tracking, iterators */ };
struct Edges     : PropertyContainer { /* + deleted tracking, iterators */ };
struct Faces     : PropertyContainer { /* + deleted tracking, iterators */ };

// Composed into geometry-specific bundles
struct PointCloudData { Vertices vertices; };
struct GraphData      { Vertices vertices; Halfedges halfedges; Edges edges; };
struct MeshData       { Vertices vertices; Halfedges halfedges; Edges edges; Faces faces; };
```

**Algorithm layer (interfaces):**
```cpp
struct HalfedgeMeshInterface {
    explicit HalfedgeMeshInterface(MeshData &data); // non-owning reference

    // Topology traversal
    Vertex to_vertex(Halfedge h) const;
    Halfedge get_opposite(Halfedge h) const; // Bit trick: h^1
    Halfedge rotate_cw(Halfedge h) const;

    // Circulators for range-based iteration
    VertexAroundVertexCirculator get_vertices(Vertex v) const;
    FaceAroundVertexCirculator get_faces(Vertex v) const;

    // Modification operations
    Vertex add_vertex(const PointType &p);
    Face add_triangle(Vertex v0, Vertex v1, Vertex v2);
    void collapse(Halfedge h);
    void flip(Edge e);
};
```

**Why this is excellent:**
- **Separation of data and algorithms** - The same `MeshData` can be operated on by different interface objects. This is the "data-oriented" approach to mesh processing.
- **Property container as base class** - Every geometry container inherits from `PropertyContainer`, so adding per-vertex normals or per-face colors is just `vertices.get_or_add<Vector3>("v:normal")`. No recompilation.
- **Halfedge pair bit trick** - `get_opposite(h)` uses `h.idx() ^ 1` (equivalently `h&1 ? h-1 : h+1`), exploiting that halfedges are allocated in pairs. Zero-cost opposite lookup.
- **Circulators** - Templated circulator types (`VertexAroundVertexCirculator`, etc.) provide range-based-for iteration over topology neighborhoods.
- **Lazy deletion with garbage collection** - Elements are marked deleted but not removed immediately. `garbage_collection()` compacts when needed. This avoids invalidating indices during batch operations.

**Reuse recipe:** Mesh processing, graph algorithms, any domain with topological data structures. The storage/interface separation works equally well for scene graphs, circuit graphs, or road networks.

---

## 10. Python-Like Iteration Utilities

**Files:** `include/Core/Utils.h`

Lightweight, header-only utilities that bring Python's iteration ergonomics to C++.

```cpp
// Python-like range(min, max, step)
for (auto i : Range(0, 10, 2)) { ... }

// Python-like enumerate
for (auto [idx, value] : Enumerate(my_vector)) { ... }

// Zip two vectors into pairs
auto pairs = Zip(keys, values);

// Sort one vector, keeping a second vector in sync
SortByFirst(distances, indices, /*descending=*/false);
```

**Why this is excellent:**
- The `RangeHelper` and `EnumerateHelper` are zero-cost abstractions - they compile down to the same code as a manual loop.
- `SortByFirst` is a surprisingly common operation (sorting indices by distance, sorting labels by score) that usually requires boilerplate.
- Clean template design: `Enumerate` works with any iterable, `Range` works with any arithmetic type.

**Reuse recipe:** Drop these into any C++ project's utility header. They're universally useful.

---

## 11. Domain-Specific Exception Hierarchy

**Files:** `include/Core/Exceptions.h`

Custom exceptions that inherit from the correct standard library base class, providing domain-specific error categorization.

```cpp
class InvalidInputException : public std::invalid_argument { using std::invalid_argument::invalid_argument; };
class SolverException        : public std::runtime_error    { using std::runtime_error::runtime_error; };
class AllocationException    : public std::length_error     { using std::length_error::length_error; };
class TopologyException      : public std::logic_error      { using std::logic_error::logic_error; };
class IOException            : public std::runtime_error    { using std::runtime_error::runtime_error; };
class GLException            : public std::runtime_error    { using std::runtime_error::runtime_error; };
```

**Why this is excellent:**
- Each exception inherits from the **semantically correct** standard base class (`invalid_argument` for precondition violations, `logic_error` for topology bugs, `runtime_error` for I/O).
- The `using` declaration inherits the constructor - zero boilerplate per exception type.
- Catching `std::invalid_argument` catches `InvalidInputException` too, so code that doesn't know about the engine's exceptions still works correctly.

**Reuse recipe:** Any project. Define your domain exceptions this way and you get semantic categorization for free.

---

## 12. Compile-Time Traits System

**Files:** `include/Core/Traits/` directory

A comprehensive traits system providing compile-time introspection and operations on math types.

```cpp
// String conversion - works with any type that has operator<<
template<typename T> struct StringTraits {
    static std::string ToString(const T &value) {
        std::ostringstream oss;
        oss << value;
        return oss.str();
    }
};
// Specializations for GLM types, Eigen types, etc.

// Dimension introspection
template<typename T> struct DimTraits {
    static size_t GetDims(const T &) { return 1; } // scalar default
};
template<typename T, int N, glm::qualifier Q>
struct DimTraits<glm::vec<N, T, Q>> {
    static size_t GetDims(const glm::vec<N, T, Q> &) { return N; }
};

// Vector operations
template<typename T> struct VecTraits {
    static auto dot(const T &a, const T &b);
    static auto normalize(const T &v);
    static auto cwiseMin(const T &a, const T &b);
    static auto outer_product(const T &a, const T &b);
    // All marked CUDA_HOST_DEVICE for GPU compatibility
};
```

**Why this is excellent:**
- **Open for extension** - Adding support for a new vector type means adding a trait specialization, not modifying algorithms.
- **CUDA-compatible** - The `CUDA_HOST_DEVICE` macro on trait methods means the same code compiles for both CPU and GPU.
- **Unified API across libraries** - `VecTraits::normalize()` works the same whether `T` is `glm::vec3` or `Eigen::Vector3f`.

**Reuse recipe:** Any project using multiple math libraries or targeting both CPU and GPU. The traits pattern is the standard C++ way to achieve this.

---

## 13. BoundedHeap for K-Nearest Neighbor Queries

**Files:** `include/Core/BoundedHeap.h`

A max-heap that maintains only the k smallest elements, designed for nearest-neighbor searches.

```cpp
template<typename T>
class BoundedHeap {
    void push(const T& item) {
        if (data_.size() < max_size_) {
            data_.push_back(item);
            std::push_heap(data_.begin(), data_.end());
        } else if (item < data_.front()) {
            std::pop_heap(data_.begin(), data_.end());
            data_.back() = item;
            std::push_heap(data_.begin(), data_.end());
        }
    }
    T threshold() const; // Current worst element = pruning distance
    std::vector<T> get_sorted_data() const; // Non-destructive sorted output
};
```

**Why this is excellent:**
- `push()` is O(log k) and the early-exit (`item < data_.front()`) means most candidates are rejected in O(1) once the heap is full.
- `threshold()` enables **pruning** in spatial search - skip entire subtrees whose minimum distance exceeds the current worst neighbor.
- `get_sorted_data()` copies then sorts, preserving the heap for continued use.
- Uses `std::push_heap`/`std::pop_heap` from `<algorithm>` rather than `std::priority_queue`, giving direct access to the underlying data.

**Reuse recipe:** KNN queries, beam search, top-k filtering, any "best N out of M" selection problem.

---

## 14. FileWatcher with Callback-Based Hot Reload

**Files:** `include/Core/FileWatcher.h`

A simple file modification watcher that triggers callbacks when files change.

```cpp
struct File {
    std::string path;
    std::function<void()> callback;
    std::chrono::file_clock::time_point last_write_time;
};

class FileWatcher {
    void watch(File &file);
    void remove(const std::string &filepath);
    std::vector<File> check(bool force = false);
    std::unordered_map<std::string, File> watched;
};
```

**Why this is excellent:**
- **Per-file callbacks** - Each watched file has its own callback, so shader hot-reload and config hot-reload can have completely different handlers.
- **Polling-based** - `check()` is called from the main loop, no threads needed. The `force` parameter triggers all callbacks regardless of modification time (useful for "reload all").
- **`std::chrono::file_clock`** - Uses the C++20 file clock type rather than raw `stat()` calls, which is portable and type-safe.
- Minimal and focused - no over-engineering, just the essential operations.

**Reuse recipe:** Shader hot-reload, config hot-reload, asset pipelines, development tools. This minimal design is intentionally easy to extend (add debouncing, add recursive directory watching, etc.).

---

## 15. Logger with fmt and Variadic Templates

**Files:** `include/Core/Logger.h`

A logging system that separates compile-time format string validation from runtime output.

```cpp
namespace Log {
    void Info(const std::string &message);  // Runtime dispatch

    template<typename... Args>
    void Info(fmt::format_string<Args...> format, Args &&... args) {
        Info(fmt::format(format, std::forward<Args>(args)...)); // Compile-time checked
    }

    void Progress(unsigned int iter, unsigned int size, unsigned int bar_width = 50);
    void Progress(float progress, unsigned int bar_width = 50);
}
```

**Why this is excellent:**
- `fmt::format_string<Args...>` validates format strings **at compile time** - a typo in your format string is a compiler error, not a runtime crash.
- The template overload forwards to the string overload, so the actual I/O logic (coloring, output stream selection) lives in one place in the .cpp file.
- `Progress()` with both integer (iter/total) and float (0.0-1.0) signatures covers the two most common progress reporting patterns.
- `TODO()` as a log level is pragmatic - it marks unimplemented code paths that are hit at runtime, making them visible without crashing.

**Reuse recipe:** Any C++ project. This is the right way to do logging with fmt.

---

## 16. Timer and TimeTicker for Frame Timing

**Files:** `include/Core/Timer.h`

Two complementary timing abstractions: one for measuring intervals, one for frame-to-frame deltas.

```cpp
struct Timer {
    Timer &start();
    Timer &stop();
    Timer &update(); // stop + compute delta
    float delta;     // seconds since start
};

class TimeTicker {
    double tick() {
        auto now = Clock::now();
        auto elapsed = now - m_last_time_point;
        m_last_time_point = now;
        return elapsed.count();
    }
};
```

**Why this is excellent:**
- `Timer` uses method chaining (`timer.start().stop()`) - fluent API.
- `TimeTicker::tick()` returns the time since the last call and resets - perfect for frame delta calculation in a game loop: `double dt = ticker.tick();`.
- Uses `std::chrono::high_resolution_clock` with proper `Duration = std::chrono::duration<float>` for direct float output without manual conversion.

**Reuse recipe:** Game loops, benchmarking, animation systems.

---

## Summary: Architectural Principles

The patterns above share several recurring design principles worth internalizing:

1. **Type erasure + typed handles** - Store heterogeneous data uniformly (PropertyContainer, Pool), but access it with compile-time type safety (Property<T>, PoolHandle<T>).

2. **Composition over inheritance** - The ECS architecture, PropertyContainer as base for geometry, Pool built on PropertyContainer - everywhere, complex behavior is assembled from simple parts.

3. **Separation of data and algorithms** - MeshData holds data; MeshInterface provides operations. This enables multiple algorithms on the same data without coupling.

4. **Idempotent operations** - `get_or_add()`, `base_activate()`, `require()` - operations that are safe to call multiple times eliminate ordering dependencies and initialization bugs.

5. **Zero-cost interop** - The GLM-Eigen bridge uses `Eigen::Map` for zero-copy views. The traits system dispatches at compile time. The event system uses template types for zero-runtime-cost filtering.

6. **Explicit lifecycle management** - Modules have activate/deactivate separate from construction/destruction. Pools have explicit destroy. Commands are explicit objects. Nothing is implicit or magic.

7. **Build-time configurability** - Scalar precision, index size, CUDA support - all controlled by compile-time switches that propagate cleanly through type aliases.

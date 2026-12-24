# 🔥 quilt-metal

> **Quilt on the GPU.** Metal is Apple's shader language — the language that runs on every iPhone, iPad, and Mac GPU. It's a language for parallel computation, with `kernel` functions, `buffer`s, and a `threadgroup` model. When you express the Quilt cell model in Metal, the cells stop being nodes in a graph and become *buffers* on a GPU. The formulas are *kernels* that run in parallel. The reactive engine is a *command buffer*.

> **Status:** this repo is a design essay. There is no Metal code here yet, only the sketches below, and they have not been compiled or run.

<p align="center">
  <img src="assets/splash.png" alt="quilt-metal: cells are inherently parallel, the GPU is the natural runtime" width="800">
</p>

<p align="center">
  <a href="#why-this-exists">Why</a> •
  <a href="#the-philosophy">Philosophy</a> •
  <a href="#what-works-crazy-well">What works</a> •
  <a href="#what-needs-crazy-workarounds">Workarounds</a> •
  <a href="#deeper-understanding">Deeper understanding</a>
</p>

[![license](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![metal](https://img.shields.io/badge/language-Metal%20Shading%20Language-red.svg)](https://developer.apple.com/metal)
[![gpu](https://img.shields.io/badge/GPU--native-brightgreen.svg)](#)
[![apple](https://img.shields.io/badge/Apple--silicon--optimized-blueviolet.svg)](#)

---

## ✦ Why this exists

Most reactive engines are sequential. Even when they have parallel features, the parallelism is on the CPU, and the CPU has 8 or 16 or 64 cores. The GPU has thousands.

Metal is a language for writing code that runs on thousands of cores at once. It was designed for graphics, but the model — *kernels that operate on buffers in parallel* — is the same model Quilt needs. A cell value is a buffer. A formula is a kernel. A reactive engine is a command buffer that schedules the kernels.

When you express Quilt in Metal, you discover something profound: **cells are inherently parallel.** The reactive engine walks a graph, but each formula evaluation is independent. The GPU is the natural runtime. The cell model was always a GPU program; we just didn't know it.

This repo is the design for a polyformalism port of Quilt to Metal. The same model, expressed in the language that runs on every Apple device's GPU. The polyformalism insight: **cells are inherently parallel. The GPU is the natural runtime.**

## ✦ The philosophy

The Quilt model is language-independent. A cell is a typed unit of state. A formula is a function over dependencies. A listener is a callback. A sheet is a graph. The polyformalism question is: *what does the model look like in a language where parallelism is the default?*

The Metal version emphasizes:

- **Cells are buffers.** A `ValueCell<float>` is a `buffer<float>` in Metal. The polyformalism insight: *the cell value is a buffer; the buffer is a piece of GPU memory*.
- **Formulas are kernels.** A `FormulaCell<T>` is a `kernel` function that reads from input buffers and writes to an output buffer. The polyformalism insight: *the formula is a kernel; the kernel is a parallel function*.
- **Dependencies are buffer bindings.** A formula's dependencies are the buffers it reads. The polyformalism insight: *the dependency is a buffer binding; the binding is a runtime check*.
- **The reactive engine is a command buffer.** A command buffer is a sequence of kernel dispatches. The polyformalism insight: *the reactive engine is a command buffer; the command buffer is a sequence of GPU commands*.
- **Threads are cells.** A Metal thread executes one cell. A `threadgroup` executes a group of related cells. The polyformalism insight: *the thread is the cell; the cell is the thread*.

The polyformalism insight: **Metal is the language where the cell model is *literally* parallel.** A kernel runs on every thread at once. A sheet of 10,000 cells is a 10,000-thread dispatch. The polyformalism insight: *cells want to be parallel; Metal says it in hardware*.

## ✦ What works crazy well

### 1. Cells as buffers

A cell value in Metal is a `buffer`. The buffer is a piece of GPU memory, addressable by every thread.

```metal
#include <metal_stdlib>
using namespace metal;

// A cell value is a buffer
struct ValueCell {
    device float* value;   // the value, one per cell
    constant char* path;   // the path, one per cell
};

// A sheet is an array of cells
struct Sheet {
    device ValueCell* cells;
    uint count;
};
```

The `device float*` is a pointer to GPU memory. The `constant char*` is a pointer to GPU-read-only memory. The polyformalism insight: *the cell value is a buffer; the buffer is a piece of GPU memory*.

**Polyformalism insight:** in TypeScript, the cell value is a property of an object. In Metal, the cell value is a buffer. The shapes are the same; Metal gives you the parallelism for free.

### 2. Formulas as kernels

A formula in Metal is a `kernel` function. It takes buffers as arguments and writes to an output buffer.

```metal
// A formula is a kernel
kernel void compute_savings(
    device float* income      [[buffer(0)]],
    device float* expenses    [[buffer(1)]],
    device float* savings     [[buffer(2)]],
    uint id                   [[thread_position_in_grid]])
{
    savings[id] = income[id] - expenses[id];
}
```

The `[[buffer(0)]]` attribute says: this is buffer 0. The `[[thread_position_in_grid]]` says: this thread is cell `id`. The kernel runs once per cell. The polyformalism insight: *the formula is a kernel; the kernel is a parallel function*.

**Polyformalism insight:** in TypeScript, the formula is a function that runs on one CPU. In Metal, the formula is a kernel that runs on thousands of GPU threads. The shapes are the same; Metal gives you the parallelism.

### 3. The reactive engine as a command buffer

A command buffer is a sequence of kernel dispatches. The reactive engine is a command buffer.

```cpp
// In the host code (Swift or C++)
MTLCommandBuffer* cmd = queue.commandBuffer();

// Schedule the formula kernels
id<MTLComputeCommandEncoder> encoder = cmd.computeCommandEncoder();
[encoder setComputePipelineState:savingsPipeline];
[encoder setBuffer:incomeBuffer offset:0 atIndex:0];
[encoder setBuffer:expensesBuffer offset:0 atIndex:1];
[encoder setBuffer:savingsBuffer offset:0 atIndex:2];
[encoder dispatchThreads:MTLSizeMake(numCells, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
[encoder endEncoding];

[cmd commit];
[cmd waitUntilCompleted];
```

The polyformalism insight: *the reactive engine is a command buffer; the command buffer is a sequence of GPU commands*.

**Polyformalism insight:** in TypeScript, the reactive engine is a function call. In Metal, it's a command buffer. The shapes are the same; Metal gives you the GPU.

### 4. Threadgroups for cell batches

A `threadgroup` is a group of threads that can share memory. Cells that depend on each other can be in the same threadgroup.

```metal
kernel void compute_savings_threadgroup(
    device float* income      [[buffer(0)]],
    device float* expenses    [[buffer(1)]],
    device float* savings     [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint id                   [[thread_position_in_threadgroup]],
    uint group_id             [[threadgroup_position_in_grid]])
{
    // Load to shared memory
    shared[id] = income[group_id * 64 + id] - expenses[group_id * 64 + id];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write to output
    savings[group_id * 64 + id] = shared[id];
}
```

The polyformalism insight: *the threadgroup is the cell cluster; the cell cluster is the threadgroup*.

**Polyformalism insight:** in TypeScript, you batch cells with an array. In Metal, you batch them with a threadgroup. The shapes are the same; Metal gives you the shared memory.

### 5. SIMD for cell values

Metal has SIMD types (`float4`, `int4`, etc.). A cell value can be a SIMD vector. The formula processes 4 floats at a time.

```metal
kernel void compute_savings_simd(
    device float4* income      [[buffer(0)]],
    device float4* expenses    [[buffer(1)]],
    device float4* savings     [[buffer(2)]],
    uint id                    [[thread_position_in_grid]])
{
    savings[id] = income[id] - expenses[id];
}
```

The polyformalism insight: *the cell value is a vector; the formula is SIMD*.

**Polyformalism insight:** in Mojo, SIMD is a type parameter. In Metal, SIMD is the default. The shapes are the same; Metal gives you the SIMD without asking.

## ✦ What needs crazy workarounds

### 1. The host-device split

A Metal program has two parts: the host code (Swift or C++) that sets up the buffers and dispatches the kernels, and the device code (the kernels themselves) that runs on the GPU. The cell model has to be expressed in both.

**Workaround:** Use Swift (or Objective-C) for the host code. A host package would provide the host-side API (none is written yet); Metal Shading Language (.metal) files would provide the device-side kernels.

**Insight gained:** the cell model is split across two languages. The polyformalism insight: *the cell model is not a single-language thing; it's a model that crosses the host-device boundary*.

### 2. No dynamic dispatch

A Metal kernel cannot call another kernel dynamically. You have to know at dispatch time which kernels to run.

**Workaround:** Build a "command queue" in the host code. The reactive engine walks the graph in the host, dispatches the appropriate kernel for each formula. The GPU is the compute engine; the CPU is the scheduler.

**Insight gained:** the cell model's reactive engine is a CPU-side graph walk. The polyformalism insight: *the cell model is a hybrid: CPU for scheduling, GPU for compute*.

### 3. Buffer management

Buffers have to be allocated, filled, and freed. The cell model has to manage GPU memory.

**Workaround:** Use a `MTLBufferPool` to recycle buffers. Or use the `ResidencySet` API (iOS 18+) to manage buffer residency automatically. The polyformalism insight: *the cell model is a memory story*.

**Insight gained:** GPU memory is precious. The polyformalism insight: *the cell model is a memory story; Metal makes you write it*.

### 4. Limited recursion

A Metal kernel cannot recursively call itself. A formula cannot directly call another formula.

**Workaround:** Use multiple kernel dispatches. The reactive engine schedules them in topological order. The polyformalism insight: *the cell model is a DAG of kernel dispatches; the DAG is the engine*.

**Insight gained:** the cell model is a DAG. The polyformalism insight: *Metal forces you to make the DAG explicit; other languages hide it*.

## ✦ Deeper understanding

From thinking Quilt through in Metal, the following insights emerge:

1. **Cells are inherently parallel.** Every cell evaluation is independent. The polyformalism insight: *the cell model is parallel; the GPU is the natural runtime*.

2. **The cell value is a buffer.** A buffer is a piece of GPU memory. The polyformalism insight: *the cell value is a buffer; the buffer is a parallel data structure*.

3. **The formula is a kernel.** A kernel is a parallel function. The polyformalism insight: *the formula is a kernel; the kernel is the cell's brain*.

4. **The reactive engine is a command buffer.** A command buffer is a sequence of GPU commands. The polyformalism insight: *the reactive engine is a command buffer; the command buffer is the engine*.

5. **The thread is the cell.** Each thread executes one cell. The polyformalism insight: *the thread is the cell; the cell is the thread*.

6. **The polyformalism is about parallelism.** Other languages reveal different facets. Metal reveals the *parallel* facet. The polyformalism insight: *the cell model is parallel; Metal is the language that says it in hardware*.

## ✦ Real-world scenarios

**🧠 Neural network inference** — A neural network is a Quilt sheet. The cells are the activations. The formulas are the layer computations. The kernels are the layer implementations. The polyformalism insight: *a neural network is a Quilt sheet on the GPU*.

**🎮 Real-time graphics** — A game's lighting model is a Quilt sheet. The cells are the light sources. The formulas are the lighting calculations. The kernels are the shaders. The polyformalism insight: *a game engine is a Quilt sheet running on the GPU*.

**📊 Financial simulation** — A Monte Carlo simulation is a Quilt sheet. The cells are the scenarios. The formulas are the price updates. The kernels are the scenario evaluations. The polyformalism insight: *a Monte Carlo is a Quilt sheet with 10,000,000 cells*.

**🧬 Scientific simulation** — A molecular dynamics simulation is a Quilt sheet. The cells are the molecules. The formulas are the force calculations. The kernels are the MD kernels. The polyformalism insight: *a molecular dynamics is a Quilt sheet where the cells move*.

## ✦ How it fits in the ecosystem

`quilt-metal` is the **GPU layer** of the Quilt polyformalism stack. The full set of 12 languages:

| Language | What it reveals | What needs workarounds |
|---|---|---|
| TypeScript (canonical) | Reactive evaluation is natural | Hides the state machine structure |
| **Tutor (1970)** | Multi-user cells are the default | No closures, no async, no nested data |
| **Pydantic-AI (Python)** | Type safety is the runtime contract | Async overhead, slow interpreter |
| **Mojo** | Cells are types, not values | Young language, moving target |
| **Julia** | The reactive engine is a type system | No first-class sheets, compile latency |
| **Chapel** | Cells are inherently parallel | Verbose syntax, small ecosystem |
| **COBOL** | Hierarchical cells map to divisions | No closures |
| **C** | The mathematical core | No type safety, manual memory |
| **C++** | Type-erased cell kinds | Templates explode, inscrutable errors |
| **C#** | The enterprise-friendly version | Heavy runtime, immutable records |
| **Metal (this)** | Cells are inherently parallel; the GPU is the natural runtime | Host-device split, no dynamic dispatch, buffer management |
| Swift | Actors = cell isolation | Verbose for simple sheets |

The Metal version is for the *GPU* — the case where you have thousands of cells and need thousands of cores. The cell model is the same; the runtime is different.

## ✦ Why you should care

If you've ever wanted a reactive engine that runs on the GPU. If you've ever wanted the cells to be buffers and the formulas to be kernels. If you've ever wanted to dispatch 10,000 cells in one command.

This is for you.

Metal is the language that says: the cell model is parallel. The GPU is the natural runtime. The polyformalism insight: *cells are buffers. Formulas are kernels. The reactive engine is a command buffer. The thread is the cell. The cell is the thread.*

For Quilt code that runs today, see [quilt](https://github.com/SuperInstance/quilt).

## ✦ License

Apache 2.0. See [LICENSE](./LICENSE).

---

**Cells are buffers. Formulas are kernels. The reactive engine is a command buffer. The thread is the cell. The GPU is the runtime.**

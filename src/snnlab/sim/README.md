# snnlab.sim

`snnlab.sim` executes spiking-network graphs and supports surrogate-gradient
training. Import the supported Python API from `snnlab.sim`. Its central export
map in `__init__.py` resolves implementations lazily, keeping public imports
independent of the internal file layout. The former `snnlab.sim.execution`
module has been retired; import its supported functions and types from
`snnlab.sim`.

Explicit source arrays and replay spikes are available through `load_dataset`,
`encode_images_poisson` and `poisson_spikes`. The spike generators return binary
Bernoulli occupancy rather than Poisson counts; timesteps use ms and rates Hz.
`fast_sigmoid_spike`, `lif_step_expeuler` and `init_lif_state` are supported
numerical reference helpers. Import all six names from `snnlab.sim`, rather than
their implementation modules. See the [source and reference contracts](../../../docs/content/docs/api/sim/execution-functions.mdx).

Physical-time helpers are available from `snnlab.lang`. Fresh historical COBA LIF
replay graphs use `lang.compile(net, refractory_timing="legacy_coba")`; the
compiler authenticates the selected schedule and any training recipe together.
See [Compilation](../../../docs/content/docs/api/lang/compilation.mdx) for exact
duration, counter/held-step and checkpoint compatibility rules.

Built-in spiking models include current and conductance LIF, ALIF, AdEx and MQIF.
MQIF has fast and slow quadratic currents and a recordable slow-voltage state;
see [MQIF equations and numerical conventions](../lang/README.md#mqif-neurons).
ALIF uses a spike-triggered threshold offset; AdEx uses an exponential voltage
term and adaptation current. Their per-cell adaptation is differentiable and
included in saved runtime state and recordings. See the
[Neurons guide](../../../docs/content/docs/api/extensions.mdx) for parameters and
the exponential-Euler discretization.

## GraphExecutor

`GraphExecutor` is a PyTorch `torch.nn.Module` that executes a prepared
`GraphPlan`. There is no type named `GraphExecution`.

```python
from snnlab.sim import GraphExecutor, plan_graph

# graph is a validated graph mapping, such as a compiled bundle's graph.json.
model = GraphExecutor(plan_graph(graph), seed=17)

# inputs maps graph input IDs to tensors with (time, batch, *features) axes.
result = model(inputs)
```

`plan_graph(graph)` lowers graph topology before simulation. The executor
initializes parameters and advances the network through the supplied inputs.
Its constructor accepts `seed`, `trainable_parameters`, `surrogate_slope`, and
an optional `surrogate` mapping. Use `.to(device)` to move the model to a
PyTorch device, and supply input tensors on that device.

Calling the model returns an `ExecutionResult`. The call accepts the keyword
arguments `diagnostics`, `runtime_state`, `interventions`, `resets`, `decisions`,
`measurement`, `recording` and `retain_outputs`. To continue a
simulation, pass a compatible previous result's `runtime_state` into the next
call. `parameter_map()` exposes parameters by graph parameter ID;
`enforce_constraints()` applies declared constraints after an external
optimizer step.

## Simulation-only plasticity

Pass `plasticity=Plasticity(rules={"projection_name": PairSTDP(...)})` to
`simulate`, importing both classes from `snnlab.plasticity`. `CustomPlasticity`
uses `snnlab.extensions.register_plasticity` callbacks. Built-ins also include
weight-dependent pair STDP, `TripletSTDP`, `InhibitorySTDP` and
`RewardModulatedSTDP` with an explicit signed scalar reward input.
`NonlinearSTDP` adds independent power-law exponents, `VoltageSTDP` uses
postsynaptic membrane voltage, and `CalciumPlasticity` implements deterministic
bistable calcium dynamics. `Plasticity.scaling` maps projections to independent
`SynapticScaling` proportional-integral controllers, with or without another rule.
Local updates use delayed
spike arrivals and emitted post spikes at the end of each timestep, without
an optimizer or gradients. Final adapted weights are returned as parameters;
learning traces and dynamic weights continue together through runtime state.
The initial scope is dense, unshared spike projections and batch size one.
Dataset batching, sparse/structured connectivity and prepared streaming are
unsupported. `train` rejects plasticity. Public simulation selects eager kernels,
highest precision and disables CUDA replay, reporting the resolved policy.
See the [plasticity reference](../../../docs/content/docs/api/sim.mdx#online-plasticity-simulate-only)
and run `uv run python examples/plasticity/example.py` for STDP and custom rules.

## Prepared streaming inference

`prepare_stream(network, window_steps=10, batch_size=1)` creates a `StreamSession`
that owns a frozen model snapshot, fixed input buffers and continuing runtime
state. `network` accepts a `lang.Network`, compiled graph, `GraphPlan`, `Bundle`,
bundle path or existing `GraphExecutor`. Passing an executor copies its current
weights without modifying it; other inputs use seeded initialization.

```python
from snnlab.sim import prepare_stream

# For network dt=0.1 ms, each float32 CPU input has shape (10, 1, channels).
with prepare_stream(network, window_steps=10, device="cpu") as stream:
    result = stream.advance({"events": first_window})
    next_result = stream.advance({"events": next_window})
    checkpoint = stream.export_state()
    stream.reset()             # Return to initial model state.
    stream.reset(checkpoint)   # Restore an independent dynamic-state snapshot.
```

Each input must have exactly `(window_steps, batch_size, *features)` on the
prepared device and dtype; mask inputs use bool. Inputs are copied into private
buffers. Returned `ExecutionResult.outputs` are independent tensors, have no
training graph, and remain valid across later advances/resets. Runtime state and
the model stay private (`result.runtime_state` and `result.model` are `None`). Use
`export_state()` after advancing to obtain an independent `GraphRuntimeState`,
compatible with `save_runtime_state`/`load_runtime_state`. Exports contain dynamic
state, not weights. `reset(snapshot)` validates a copied snapshot with a discarded
probe call; a failed restore leaves progress unchanged.

Preparation caches topology metadata, state signatures and fixed masked weights,
and warms at least two zero-input windows without retaining their state.
`stream.info` reports preparation costs and the selected/fallback execution path.
Default blocks span the window up to 64 steps (four on MPS); defaults use highest
precision and disable CUDA replay. Pass `performance=Performance(...)` to choose
compilation/block/precision policy; continuation still disables replay. `dtype`
defaults to float32, or the source executor's dtype; `device` inherits a source
executor's device or uses the normal automatic device resolver. `retain_outputs`
controls output retention; `warmup_windows` defaults to two and must be at least
two. `close()` releases the session and is automatic on context exit.

This is a single-caller inference API, with fixed model weights and input layout.
Training, recording, interventions and scheduling remain separate. The initial
implementation still uses the executor's safe runtime-state restoration and
cloning; it does not yet implement an in-place state engine. Per-window shape,
dtype and device checks remain enabled. Application code owns pacing, buffering and deadline checks.
[The single-file streaming benchmark](../../../benchmarks/streaming/README.md)
generates unpaced callback and internal-phase timing bar charts; it does not
measure deadline compliance. `advance()` supplies no real-time guarantee.
See the [streaming API reference](../../../docs/content/docs/api/sim.mdx#prepared-streaming-sessions)
for a complete runnable network and input-window example.

## Execution requests

`Performance` groups shared execution optimizations for all three public functions:

```python
from snnlab.sim import Performance

performance = Performance()  # Highest precision; also used when omitted.
eager = Performance(compile_mode=None, cuda_graphs="off")
reduced_precision = Performance(precision="auto")
```

When compilation is enabled, CPU/CUDA kernels and network blocks use Inductor's
native C++ dispatch wrapper, preserving precision-cast emulation. PyTorch 2.11
CUDA uses Python dispatch around compiled kernels because its C++ backward
wrapper can fail with `CudaKernelParamCache not populated`. MPS retains
compiled Metal kernels with Python dispatch because native wrapper generation
currently fails on missing `get_mps_lib_*_handle` symbols. PyTorch 2.10/2.11
reduced-precision CPU execution uses eager tensor graphs. `metrics["compiler_wrapper"]`
and `stream.info["compiler_wrapper"]` record the selected policy and reason;
execution reports also include it under `performance.resolved.compiler_wrapper`.
Native dispatch adds compilation cost and does not guarantee an end-to-end gain.

Defaults enable compilation, device-selected blocks (CUDA 16 / MPS 4 / CPU 1),
eligible CUDA replay, highest precision, fused CUDA Adam/AdamW, one dataset
batch of prefetch and fast projection arithmetic. Optimizer fusion applies only
to training; prefetch applies only to dataset providers. CPU/MPS retain ordinary
precision. Opt into CUDA BF16/TF32 with `precision="auto"`. Compilation/capture add startup cost, so short runs can favor eager
execution. Reuse an immutable policy with `performance=performance`; device,
batch size, metrics, timing and recording remain on the call. Existing separate
performance keywords warn and cannot be combined with a non-`None` policy.
`result.metrics["performance"]` records requested/resolved settings and fallbacks.
See [Performance](../../../docs/content/docs/api/sim/execution-spec.mdx#performance)
for all fields and compatibility details.

For bundle loading, input resolution, device selection, and execution metadata,
use the request API:

```python
from pathlib import Path
from snnlab.sim import build

built = build(
    bundle=Path("network.bundle"),
    device="cpu",
    seed=17,
)
model = built.model
```

The bundle path must point to an existing compiled graph bundle. Building
initializes the model without running inputs.

Missing bundle paths raise `FileNotFoundError` with `bundle not found: ...`;
the CLI reports the same error. Saved custom definitions are automatically
loaded from their external `module:function` references. Make those modules
available in each execution environment. Graphs and recipes contain callback
locations and optional exact package versions, with no Python source or pickled
functions. Missing implementations and incompatible declared versions fail
before execution. See the [Extensions reference](../../../docs/content/docs/api/lang/extensions.mdx).

1. `build(...)` loads and constructs a graph executor.
2. `simulate(...)` resolves input bindings and runs the graph, including inference with an optional learned-weight checkpoint.
3. `train(...)` runs training with the supplied recipe and targets.
4. Public functions take explicit keyword arguments; the CLI and handlers share an internal `ExecutionSpec`.
5. `GraphRuntimeState` carries simulation state between compatible runs.
6. `ExecutionResult` holds outputs, diagnostics, selected recorded signals, decisions,
   metrics, parameters and runtime state. `.numpy()` converts outputs/diagnostics;
   convert selected `recorded_signals` tensors separately.

See the full [Execution Options reference](../../../docs/content/docs/api/sim/execution-spec.mdx)
and [ExecutionResult reference](../../../docs/content/docs/api/sim/execution-result.mdx)
for fields, input bindings, and result handling.

## Source organisation

`__init__.py` is the only public export location. The packages below are internal
implementation details; applications should import supported functions and types
from `snnlab.sim`. Each package initializer is deliberately minimal.

| Package | Responsibility and source files | API reference |
| --- | --- | --- |
| `requests/` | [api.py](requests/api.py), [performance.py](requests/performance.py), [spec.py](requests/spec.py), [result.py](requests/result.py), [handlers.py](requests/handlers.py): performance policy, requests, results, build/simulate and dispatch. | Performance, internal requests, ExecutionResult, Execution Functions |
| `inputs/` | [bindings.py](inputs/bindings.py), [resolution.py](inputs/resolution.py), datasets, encoders and providers. | Input bindings and resolution |
| `graph/` | [plan.py](graph/plan.py), [executor.py](graph/executor.py), dynamics, tensor kernels and extension helpers. | GraphExecutor, PyTorch Integration |
| `runtime/` | [state.py](runtime/state.py), [recording.py](runtime/recording.py), [interventions.py](runtime/interventions.py), [resets_decisions.py](runtime/resets_decisions.py). | Runtime State, Recording and Measurement, Interventions, Resets and Decisions |
| `training/` | [trainer.py](training/trainer.py), policies, observations, selection and [checkpoints.py](training/checkpoints.py). | Execution Functions, training policies, Training Checkpoints |
| `artifacts/` | [bundle.py](artifacts/bundle.py), [inference.py](artifacts/inference.py), [integrity.py](artifacts/integrity.py): loading, inference products and shared canonical digests. | Compilation, Inference Artifacts |
| `diagnostics/` | [tracing.py](diagnostics/tracing.py), [conformance.py](diagnostics/conformance.py): bounded training diagnostics and internal numerical comparison tools. | Tracing |

Shared, tensor-free contracts live outside the simulator in `snnlab/_shared`:
[neurons.py](../_shared/neurons.py) validates built-in neuron specifications,
[connectivity.py](../_shared/connectivity.py) resolves shared structural rules,
and [timing.py](../_shared/timing.py) converts physical durations to timesteps.
Both authoring and execution consume these standard-library-only modules;
they do not depend on `lang` or `sim`. The public extension registry remains
[snnlab/extensions.py](../extensions.py).

Request handlers orchestrate execution. Graph dynamics and declaration/result
modules do not import those handlers or the native trainer. Format identifiers
live beside their formats, graph metadata helpers live with planning, and
training reporting helpers live with the trainer. Command-line argument
adaptation is kept in `cli.py`.

The documentation site's [GraphExecutor API reference](../../../docs/content/docs/api/sim/graph-executor.mdx)
appears under API Reference → Sim.

## Command line

```sh
python -m snnlab.sim --help
python -m snnlab.sim sim --help
```

The installed `snnsim` command provides the same CLI. See the
[CLI reference](../../../docs/content/docs/api/sim/cli.mdx).

## GPU performance controls

Execution functions and `GraphExecutor` default to `compile_mode="default"`.
Built-in/custom neuron and synapse updates, custom graph operations, surrogate
derivatives and post-update weight constraints compile. Python scheduling,
initialization and training orchestration stay eager. Use `compile_mode=None`
or CLI `--compile-mode eager` to disable compilation. Callback signatures stay
unchanged; write vectorized torch operations with stable tensor state and avoid
host scalar reads, NumPy conversions and tensor-dependent Python branches.
Strict custom surrogate diagnostics retain an eager autograd boundary.
Measure compiler warmup and compare outputs/gradients against eager execution;
fused floating-point arithmetic can differ slightly.

`dataset_prefetch=2` overlaps built-in CPU dataset encoding and
CUDA transfers through a bounded queue; the default is 1. CPU seeds and batch
order remain unchanged. Custom encoders retain caller-thread execution.
`RecordingSpec(block_steps=32)` groups selected samples before CPU transfers;
the default is 1 for existing sinks. Partial blocks flush at call completion.

Inference defaults to `timing_mode="synchronized"`, reporting completed
input-resolution/execution time as `simulate_s`. `"enqueue"` reports host time
as `simulate_enqueue_s` and omits explicit fences. `peak_python_bytes` is Python
memory only. See the [performance reference](../../../docs/content/docs/api/sim/execution-spec.mdx)
and `benchmarks/execution/benchmark.py` for verification and measured limitations.

`compile_block_steps="auto"` selects CUDA 16, MPS 4 and CPU 1.
Use an explicit integer from 1 to 64 to override it.
Projection, synapse, ordered built-in neuron/readout, spatial and delay work then
shares a bounded tensor graph. Internal blocks retain gradients and final partial
blocks are included. `execution_path` reports the selected path and fallback
reasons; native training retains all observed paths in `execution_paths`.
Recording, online reductions, registered dynamics/surrogates, interventions,
reset/decision schedules, tracing and incompatible parameter dependencies use the
individual-kernel loop. `compile_mode=None` remains fully eager.

Runtime floating state follows model dtype, including recurrent `.half()` and
`.bfloat16()` execution with matching inputs. Counters remain integer; MPS cannot
use float64. Compiled kernels preserve intermediate dtype rounding and report
`snnlab.eager-precision-casts/v1` in forward metrics. CUDA models default to `precision="highest"`, preserving the model dtype;
`precision="auto"` opts into supported BF16 autocast and TF32. Built-in Poisson inputs generate
spikes on the selected device from compact rates/features. Accelerator encoding
records `snnlab.poisson-device/v1`; CPU draws retain their stream, while
cross-device bitwise equivalence is not promised. Event datasets are indexed once
and vectorized per sample batch. Custom encoders can accept `device="cpu"` to
opt into device preparation; legacy callbacks keep their arguments. Prefetched
callbacks run on the caller thread under scoped RNG state.

Replay transfers precede stepping. CUDA recordings use bounded asynchronous
pinned-host chunks; decision reporting transfers counts after stepping. Run
`uv run python benchmarks/execution/benchmark.py --devices cpu` for matched
numerical gates, cold/warm complete-work timings and explicit measurement limits.
Retained CPU/CUDA/MPS measurements and fixed-shape CUDA Graph training replay
experiments are documented in [the benchmark guide](../../../benchmarks/execution/README.md).
CUDA Graph replay remains a standalone experiment. Cell-selection indices for
recordings are staged before stepping; recording all cells avoids index transfers.

## Projection arithmetic and snapshots

Graph execution defaults to `projection_mode="fast"`: built-in projections with
exactly zero numerical decay use current drive directly. `"strict"` opts into
historical IEEE multiplication by zero. Fast mode can recover finite drive after
nonfinite projection state and removes its zero backward dependency. Custom
synapse equations and nonzero recurrences remain unchanged.

Direct calls accept independent `retain_parameters`, `retain_final_state` and
`retain_runtime_state` flags, all defaulting to `True`. Fresh-batch training omits
unused forward snapshots automatically. Request runtime state for continuation.
Numerical mode and retention bind checkpoint/cache compatibility; historical
zero-decay states and checkpoints use strict arithmetic explicitly. See the
execution reference for migration and nonfinite/gradient semantics.

## Optional training tracing

Pass `tracing=TraceSpec(output=Path("new-trace-directory"), mode="both")` to
`train(tracing=..., ...)`. Import `TraceSpec` from `snnlab.sim`.
Modes `off`, `monitor`, `profile` and `both` support bounded selected-update
measurements, detached activity/sparsity, phase timing, memory and PyTorch
CPU/CUDA timelines. Tracing is disabled by default and does not change checkpoint
identity. Hardware counters unavailable from PyTorch remain explicitly unavailable.
See [Tracing](../../../docs/content/docs/api/sim/tracing.mdx) and the
[SHD benchmark](../../../benchmarks/shd/README.md) for scope and CLI controls.

## Run snapshots

Set `snapshot="runs/example"` in an execution call to save `snapshot.json` and
optional `parameters.npz` before simulation, inference or training. Use
`SnapshotSpec(path="runs/example", stage="both", parameters=True)` for separate
initial/final exports. Captured `RunSnapshot` objects are in `result.snapshots`;
`write_run_snapshot(path, snapshot)` re-exports them. Snapshots preserve resolved
settings and copied weights, independently of `retain_parameters`; they do not
replace training checkpoints or runtime state. Existing exports are not overwritten.

Native training and forward-only execution default to `cuda_graphs="auto"`.
Training captures compatible repeated forward/loss/backward shapes; optimization,
constraints, reporting and persistence stay outside capture. Forward-only calls
under no_grad capture after two normal calls and return independent tensor storage.
Ordinary inference selects this scope automatically when no gradients are requested
and callbacks are capture safe. Dataset offsets retain their global coordinates.
Each cache holds at most two shapes. Continuation, recording, interventions,
tracing and unsupported operations fall back. Custom tensor callbacks must declare
`capture_safe=True`; this contract excludes host reads, randomness, side effects
and external state. Strict extension validation retains normal execution.
`result.metrics["cuda_graphs"]` reports captures, replays and fallback reasons.
Use `cuda_graphs="off"` to disable capture. Startup costs can outweigh replay in
short runs. CUDA Adam/AdamW also select fused execution when no explicit
fused/foreach choice was supplied; `fused_optimizer="off"` disables selection.

Native fine-tuning uses `train(weights=WeightInitialization(...))` for effective
weight transfer with a fresh optimizer, and `checkpoint=` for strict resume.
`batch_size` sets the effective optimizer batch; `Batching(microbatch_size=...)`
bounds each preparation/forward/backward batch. Sample-weighted accumulation
clips and updates only at effective-batch boundaries.

Registered dataset encoders may return a complete named-input mapping or
`PreparedBatch(inputs, PresentationState(...))`. The latter carries selected
synaptic state and pending input events into an otherwise fresh presentation.
`BatchContext` supplies identities and phase/epoch/draw coordinates;
`DatasetEncoder(rng_policy="sample_v1")` opts into per-image named RNG streams.
See `examples/native-finetuning/example.py`, the sim API reference and
`benchmarks/native-finetuning/` for the complete workflow and explicit compilation/
CUDA replay fallbacks.

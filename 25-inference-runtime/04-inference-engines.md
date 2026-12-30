# Inference Engine Architecture

## TL;DR

A batch of 128 single-token requests and one prompt of 128 tokens both put 128 rows through the dense projections. They have different attention boundaries, page tables, output counts and legal execution paths. An engine that chooses a captured graph from row count alone can produce incorrect results without a shape error.

Think of the engine as a scheduler, a memory manager and an executor that agree on one iteration. The scheduler chooses logical work. The memory manager grants capacity and pins state. The executor must run exactly that work on compatible buffers and report which positions actually completed.

## Establish the Execution Boundary

A typical server separates API handling and tokenization from an engine loop with one or more device workers. The engine owns request state, scheduling and KV allocation. A model runner materializes input IDs, positions, query offsets, sequence lengths, block tables, adapter selectors and sampling metadata. Device workers execute the model, exchange intermediate results and return sampled IDs or logits.

```mermaid
flowchart TD
    G["API and tokenizer"] --> Q["Waiting and active requests"]
    Q --> S["Schedule one iteration"]
    M["KV page manager"] --> S
    S --> B["Materialize batch metadata"]
    B --> W["Device workers"]
    W --> C["Commit actual progress"]
    C --> Q
    C --> E["Output stream"]
```

The following is a reference design. Specific processes, scheduler policies and capture support vary by engine version. Pin the runtime revision, backend, device architecture, quantized artifact and configuration in a benchmark. A model name and a command-line concurrency limit are insufficient to reproduce execution.

| Implementation | Mechanism worth inspecting | Question for a trace |
|---|---|---|
| [vLLM](https://docs.vllm.ai/en/v0.36.0/design/arch_overview/) | Engine core, scheduling of missing computed positions and worker execution | Was a request waiting on token budget, KV capacity or execution? |
| [SGLang](https://arxiv.org/abs/2312.07104) | RadixAttention for reusable prefixes and branching programs | Did routing preserve the common prefix across calls? |
| [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/latest/torch/scheduler.html) | In-flight batching and request scheduling in the PyTorch backend | Which context chunks fit alongside generation steps? |

These mechanisms overlap across projects. Compare the same correctness fixture and workload on each candidate. Avoid assigning an engine a permanent performance ranking from a feature list.

## Schedule an Iteration That Can Finish

Represent a request with known token IDs, computed length, reserved growth, deadline, last output time, cancellation generation and any pending speculative tokens. A prompt has many known but uncomputed IDs. Ordinary decode often has just one. The scheduler needs a position budget, a sequence limit, physical page credits and a time estimate. A count of tokens alone cannot distinguish reading 512 short histories from reading 512 long ones.

```text
plan = new_iteration(epoch)
for request in order_by_service_policy(active, waiting):
    if cancelled_or_expired(request): retire(request)
    else:
        span = next_eligible_positions(request, plan.remaining)
        if empty(span) or exceeds_time_budget(plan, span): continue
        lease = kv.try_reserve_and_pin(request, span)
        if lease: plan.add(request.id, request.generation, span, lease)
if plan.empty(): wait_for_progress_or_reject_impossible_work()
else:
    broadcast_same_plan_to_group(plan)
    submit_with_completion_event(plan)
    commit_only_validated_positions_on_completion(plan)
```

Separate the decision to launch from the decision to commit. A stream may already contain the next iteration when cancellation arrives. Match completions to request ID, generation and planned position range. Return unused reservations on rejection. Avoid launching a second overlapping write to a tail unless an explicit dependency protects it.

Suppose 80 decode sequences are due, the budget is 256 tokens and 12 sequences cross a page boundary. Only ten free pages remain. The token budget can serve all 80. The memory plan cannot, unless two pages can be reclaimed or existing credits cover them. Decide which two wait, report the reason and reserve a path to progress. A loop that repeatedly skips all requests needing a new page can deadlock despite available compute.

Preemption by recomputation frees live KV and creates future prefill work. Offload can trade that computation for bandwidth. Monitor preemptions per completed request, recomputed positions and queue age. Once victims re-enter faster than useful work retires, reduce admission. Increasing batch size under this feedback loop can deepen the collapse.

## Compilation, Fusion and CUDA Graph Replay

Compilation specializes a computation and can fuse operations or choose a more efficient kernel. CUDA Graph capture records a sequence of device operations and dependencies for later replay with less host launch work. A compiled model can run eagerly. A replay can include kernels generated without a model compiler.

For ordinary fixed-address capture, allocate persistent input, output and workspace buffers. Warm up on the intended streams. Capture only operations compatible with the path. On replay, update **contents** in the captured buffers after the previous consumer has finished. Rebinding a Python variable to a different tensor leaves a captured pointer unchanged. Copy or consume outputs before the next replay overwrites them. Do not rely on a host-side conditional executed during capture to re-evaluate on every replay.

| Path | Good candidate | Cost to include |
|---|---|---|
| Full graph | Stable decode shapes with supported attention and collectives | Capture time, graph-private pools and padded lanes |
| Piecewise graph | Dynamic attention between repeatable dense regions | Eager boundaries, extra launches and synchronization |
| Eager fallback | Rare shapes, unsupported operators or debugging | Host launch gaps and dynamic dispatch |

The [vLLM CUDA Graph design](https://docs.vllm.ai/en/latest/design/cuda_graphs/) describes dispatch between full and piecewise replay. A safe dispatch key depends on what the captured operations assume. Query shape, decode uniformity, speculation width, active adapters, attention backend and collective participation may matter. Dynamic lengths can remain data when the kernel reads them from stable buffers.

With capture sizes 32 and 64, 33 active rows may run in a 64-row graph. The 31 unused rows occupy 48.4% of the padded shape. That fraction is not a measured time penalty. Mask dummy slots from cache writes, sampling and output, then compare padded replay with eager execution at 33 and a new capture at an intermediate size. If another graph saves 40 microseconds per matching step but costs two seconds to capture, it needs 50,000 matching replays just to amortize startup. Lost KV capacity can dominate that tradeoff.

## Select the Numerical Path Before Capturing It

Weight-only quantization reduces the bytes a bandwidth-limited decode reads. A W4A16 path stores four-bit weights and uses 16-bit activations. It may unpack and dequantize weights in a fused kernel. A W8A8 path also quantizes activations. Check accumulator precision, group size, scale dtype, packing order and supported device instructions. An artifact that fits in memory can still be slower if the runtime expands it before every matrix product.

- **GPTQ** uses calibration inputs and approximate second-order information to compensate for weight quantization errors. Evaluate layer output error on held-out activations, including domains missing from calibration.
- **AWQ** uses activation statistics to identify important channels and rescale them for weight quantization. Verify the transformed weights and the matching activation scaling.
- **SmoothQuant** shifts part of the activation range into weights. For an invertible diagonal $S$, the identity $XW=(XS^{-1})(SW)$ holds before rounding. Choose the scale by measuring the error on **both** sides.

For symmetric four-bit groups of 128 weights with a two-byte scale and no zero point, 64 bytes of payload plus two bytes of scale give 4.125 bits per weight. Against BF16 the ideal reduction is about 3.88 times for quantized matrices only. Unquantized layers, padding, graph pools and KV do not shrink by that factor. Qualify prefill and decode independently because their matrix shapes can dispatch different kernels.

## When the Engine Shares Memory With the User

A local coding assistant competes with the editor, compiler and desktop for memory. For a hypothetical machine with 16 GiB, assume 5 GiB is already in active use and allow 1.5 GiB for inference workspaces and runtime state. The remaining 9.5 GiB must hold weights and history. The BF16 example needs 11.06 GiB of weights before a single token. If a measured packed artifact occupies 4 GiB resident, the arithmetic leaves 5.5 GiB. At 128 KiB per cached position that gives a ceiling of 45,056 positions before allocator overhead, headroom and the model's own limit. File size alone cannot establish residency.

[llama.cpp](https://github.com/ggml-org/llama.cpp) can distribute work between CPU and accelerator backends. GGUF packages tensors and metadata. Inspect tensor types, backend placement and the actual KV representation after loading. A mapped file may fault in pages during the first prompt. On a discrete device, distinguish a one-time weight upload from activations crossing a partition on every token. On Apple silicon, [MLX](https://github.com/ml-explore/mlx) lets CPU and GPU operations access shared memory. They still contend for bandwidth and must respect dependencies. Synchronize before stopping the timer for lazily evaluated work.

With a compatible GGUF model already on disk, the following [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) commands separate prompt processing from generation. Set `MODEL` to the file path. Check the flags against the installed revision.

```bash
llama-bench -m "$MODEL" -p 512,2048 -n 0 -r 5
llama-bench -m "$MODEL" -p 0 -n 128 -d 0,2048,8192 -r 5
```

The second sweep changes the context already present before generation. Require a model that supports the largest depth plus 128 new tokens. Record backend, number of offloaded layers, threads, cache dtype, memory pressure, major faults and sustained rates after the device warms up. Repeat with the editor and build workload active. These microbenchmarks isolate engine work. Measure time to useful completion in the application separately.

[MLX LM](https://github.com/ml-explore/mlx-lm) exposes both a prefill step size and a rotating KV limit. Smaller prefill steps can lower transient peaks while processing the full prompt. A rotating cache can remove earlier evidence. Verify older file references and amended instructions before treating these two memory controls as interchangeable.

## Coordinate Workers and Transfer State

Tensor-parallel ranks must enter compatible collectives in the same order. Pipeline stages must agree on microbatch identity. Expert-parallel ranks must agree on dispatch counts. An adapter miss or a graph miss on one rank can stall peers. Validate plan compatibility before entering the collective region, and recover the affected group together after a lost participant.

In disaggregated serving a prefill group prepares state for a decode group. A transfer of 8,192 positions at 128 KiB per position moves 1 GiB of logical KV. A sustained 40 GiB/s path has a 25 ms payload floor before queueing, conversion and installation. If separation saves 18 ms of interference, a fully exposed handoff loses. Overlapping transfer with computation helps only for layers ready early enough.

A handoff needs a destination reservation, versioned layout, request epoch, computed length, page ownership and a readiness event. Specify which group samples the first token. If prefill samples it, send that token and the **pre-sampling computed length** so decode consumes it once. Keep the source lease until the destination confirms installation or the attempt is fenced. On a lost acknowledgement, query the destination's epoch before retrying. Two workers should never stream two continuations for the same attempt.

## Failure Modes

| Observation | Evidence | Recovery |
|---|---|---|
| Wrong results only after graph replay | Buffer addresses, padded indices, metadata generation | Disable the affected capture and compare with eager execution |
| Latency cliff at one batch size | Graph hit mode, padding, kernel dispatch and free KV | Adjust buckets after measuring memory and time |
| Devices idle, engine queue grows | Rejected plans by token, page and time budget | Resolve impossible reservations and bound new admission |
| First token repeated after transfer | Token ownership and computed index on both workers | Fence the old producer and restore the correct continuation |

## Decision Framework

Start with eager execution and a fixed trace. Verify request isolation under reordering, cancellation and forced page movement. Introduce batching, quantization, compilation, capture and disaggregation one at a time. For each change measure peak residency, deadline success and output quality. Keep an eager reference and a known-compatible checkpoint. A fallback that cannot fit alongside the captured pools is not a viable recovery plan.

## Key Takeaways

1. A batch descriptor must express the semantic boundaries that the chosen execution path assumes.
2. Capturing a graph exchanges startup and memory for fewer host launches. Measure both sides at real shapes.
3. Disaggregation moves queueing and state ownership onto a transfer protocol. Include its failure path in capacity tests.

## References

Use the engine documentation to check dispatch behavior in the deployed revision. The quantization papers explain the numerical transformations.

- [vLLM 0.36.0, Architecture Overview](https://docs.vllm.ai/en/v0.36.0/design/arch_overview/)

- [vLLM, CUDA Graphs](https://docs.vllm.ai/en/latest/design/cuda_graphs/)

- [PyTorch, CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)

- [Zheng et al., SGLang](https://arxiv.org/abs/2312.07104)

- [NVIDIA, TensorRT-LLM Scheduler](https://nvidia.github.io/TensorRT-LLM/latest/torch/scheduler.html)

- [Zhong et al., DistServe](https://arxiv.org/abs/2401.09670)

- [NVIDIA Dynamo, Disaggregated Serving](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving)

- [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323)

- [Lin et al., AWQ](https://arxiv.org/abs/2306.00978)

- [Xiao et al., SmoothQuant](https://arxiv.org/abs/2211.10438)

---

## Related Chapters

- [Anatomy of an Inference Request](01-inference-request.md): which positions and outputs an iteration actually commits
- [KV Cache Internals](02-kv-cache.md): why a scheduler needs protected pages and growth credits
- [GPU Kernels for Attention](03-gpu-kernels.md): how a backend chooses a shape-specific attention kernel
- [LLM Inference Platforms](../08-case-studies/13-llm-inference-platforms.md): how published serving systems divide scheduling and placement
- [Quantization for Inference](07-model-quantization.md): how to separate packing bugs from low-precision accuracy loss
- [Distributed Inference and KV Transfer](08-distributed-inference.md): when the network and pending reservations outweigh phase isolation

# Distributed Inference and KV Transfer

## TL;DR

A team isolates long prompts on a prefill pool. Time to first token improves. Users still report a pause after the first word, and the decode pool rejects work while its GPUs look idle. The missing time is in the handoff. Memory reserved for state in transit is unavailable to generate tokens.

Choose a placement using the bytes that must cross each link, the deadlines of both phases and the state that must survive a failed transfer. A split is worthwhile when it improves completed service under load after charging for the network, reserved memory and recovery.

## Choose a Parallel Boundary

Start with the smallest replica that meets the single-request memory and latency targets. Add independent replicas for more arrival capacity when the model fits. Replicas make routing and cache locality part of the performance problem. A hot prefix may attract more traffic than one replica can handle while the others have no reusable state.

Tensor parallelism partitions a layer. In a common arrangement, a column-parallel projection feeds a row-parallel projection and ranks combine their partial outputs. For an ideal ring all-reduce over $p$ ranks on a tensor of size $S$, each rank sends $2(p-1)S/p$ bytes over $2(p-1)$ rounds. With per-round startup $\alpha$ and effective bandwidth $B$, a simple estimate is

$$
T_\mathrm{ring}\approx2(p-1)\alpha+\frac{2(p-1)S}{pB}.
$$

With eight ranks, 32 active rows, hidden width 4,096 and BF16, $S=256$ KiB. Each rank sends 448 KiB for one such collective. Two per layer across 32 layers give 28 MiB sent per rank per iteration and 64 collective launches. A decode step with one row sends far fewer bytes but still has those dependencies. Measure the actual algorithm, including any fused reduction, overlapping work or sequence partitioning.

Pipeline parallelism moves activations across stages. At a stage boundary the simple activation tensor above is 256 KiB for that batch. The next token of a sequence waits for the last stage to return a sample. Other microbatches can fill the gap, subject to their own deadlines. Expert parallelism adds token dispatch and return across selected experts. Trace the slowest destination and actual routing skew for each phase. A prefill batch can keep many experts busy while a small decode batch spends most of its time starting transfers.

## Budget the Handoff on the Critical Path

For a prompt of 8,192 positions with 128 KiB of KV per position, the full logical payload is 1 GiB. If the destination already owns a verified prefix of 2,048 positions in a compatible layout, exactly 768 MiB of new logical state remains. At 40 GiB/s sustained end-to-end the ideal payload times are 25 ms and 18.75 ms. Use bytes actually crossing the bottleneck, including replicated heads, scales and packing overhead.

Suppose colocation adds 18 ms of interference to the critical path. A split adds 3 ms of control, conversion and installation that cannot overlap. For a full transfer, 12 ms of the 25 ms payload can run while later layers are computing. In this illustrative schedule the exposed cost is

$$
3+\max(0,25-12)=16\ \text{ms}.
$$

The margin is only 2 ms. If contention reduces bandwidth to 32 GiB/s, the same transfer takes 31.25 ms and the exposed cost rises to 22.25 ms. Derive overlap from a trace of layer readiness, DMA start, remote visibility and the first dependent read. Do not subtract the whole prefill duration. The last layer cannot transfer before it exists.

```mermaid
flowchart TD
    A["Route and reserve"] --> B["Prefill early layers"]
    B --> C["Transfer ready KV"]
    B --> D["Compute later layers"]
    D --> E["Transfer final KV"]
    C --> F["Install complete state"]
    E --> F
    F --> G["Consume first sampled token"]
```

If prefill streams the first token immediately, most exposed cost can land between the first and second tokens. If decode samples the first token, it needs the appropriate logits, hidden state or a recomputation path. In that design more of the delay appears before the first output. Plot both clocks on the same client trace.

## Map the Shards Explicitly

Take eight KV heads and 32 layers with the full 1 GiB payload. Four prefill ranks each hold two heads, or 256 MiB. Eight decode ranks each expect one head, or 128 MiB. With contiguous head assignment, source rank $i$ sends half its data to destination $2i$ and half to $2i+1$. The logical total stays 1 GiB. If both halves leave each source through one interface, that interface carries 256 MiB regardless of how many destination links are idle.

With 16 decode ranks an implementation might replicate each of the eight KV heads twice. Sending two independent copies across the network costs 2 GiB. Sending one per head and replicating locally shifts work to the destination fabric. Confirm head ownership, layer ranges, rotation convention, page size, scale grouping, dtype, strides and padding. Physical page numbers belong to a local allocator. Translate logical ranges through the destination's page table.

For each link $e$, total the bytes $V_e$ routed across it. A useful lower bound on concurrent transfer time is $\max_e V_e/B_e$, with $B_e$ the measured available bandwidth. Add dependencies for relays and serialization. Compare direct transfer with a staging buffer using traces from simultaneous requests. A fast isolated copy can still lose when it competes with tensor-parallel collectives on the same path.

## Transfer Authority Once

A request identifier alone cannot distinguish a retry from an earlier attempt still writing memory. Give each attempt an epoch. Reserve destination capacity and issue a generation-bound handle for a specified byte range. Pin the source while any transfer may read it. Mark the destination readable only after the transport and the consuming device agree on visibility.

```text
ticket = reserve(request, epoch, logical_ranges, layout, expiry)
pin(source_pages, ticket)
copy_ready_ranges(ticket)
wait_for_destination_visibility(ticket)
validate_complete_ranges_and_layout(ticket)
publish_if_current(request, epoch, ticket, computed_length, next_token)
acknowledge_installation(ticket)
release_source_after_transfers_finish(ticket)
```

Treat every transition as retryable by request, epoch and range. An acknowledgement can be lost after publication. Query the authoritative record before starting another producer. A stale completion must be unable to publish. A stale write must also be unable to reach a recycled page. Version checks on metadata alone cannot stop an already submitted direct memory write. Fence or drain the old transfer before returning its storage to the allocator.

When prefill has consumed positions 0 through 8,191 and sampled $y_1$, publish a computed length of 8,192 and $y_1$ as the next input. Decode processes it at position 8,192 to obtain $y_2$. Preserve sampling configuration, the random stream position, any grammar state, stop matching and the sequence number already delivered to the client. A retry can recompute the prefix but must never deliver the first token twice.

## Control the Memory Queue

Suppose 24 requests per second each reserve 1 GiB of decode memory an average of 80 ms before becoming runnable. In steady state the mean unavailable capacity is $24\cdot0.080\cdot1=1.92$ GiB. If a burst pushes the average wait to 400 ms at the same admitted rate, it becomes 9.6 GiB. For variable sizes use $\lambda\mathbb E[\text{bytes}\cdot\text{wait}]$. Longer requests often hold larger reservations for longer, making the product of separate means optimistic.

Early physical reservation guarantees a destination but ties up capacity. Deferring every decision until prefill finishes risks a queue of completed prompts with no room to decode. A middle ground issues bounded admission credits, converts them to physical pages near readiness and caps pending source bytes. Include generated growth in the plan. Let ready work bypass a stalled transfer within an aging limit. Recent work on MemStretch examines backfilling, delayed allocation and asymmetric network layouts together.

Check the network's steady-state budget too. The full transfers above demand 24 GiB/s on a shared 40 GiB/s path before any retries. Two remote copies per head would demand 48 GiB/s and the queue cannot drain under sustained load. Extra prefill replicas would feed the overload faster. Route some prompts to a colocated path, exploit verified destination hits or change the topology.

## Failure Modes

| Symptom | Fault injection or measurement | Required property |
|---|---|---|
| A long gap follows token one | Delay the last layer transfer only | Expose the handoff in the first inter-token gap |
| Decode memory is full with idle compute | Sum reserved page time by readiness state | Bound pending bytes and reservation age |
| A cancellation corrupts the next request | Delay a write past cancellation while forcing page reuse | Drain old writes before reuse |
| Two continuations appear after a timeout | Drop the acknowledgement after installation | One epoch owns output and delivery sequence numbers |
| Results change only across pool sizes | Compare per-layer heads after a four-to-eight rank transfer | Preserve logical head order and numeric representation |

## Decision Framework

Replay the same arrivals against colocated continuous batching, bounded chunked prefill and a split pool with the same accelerator budget. Include cold prefixes, asymmetric routing, a congested link, a lost worker and cancellation during transfer. Measure deadline-qualified completions, first and subsequent gaps, wasted page-seconds, retry traffic and cost. Retain the simpler path when the split's margin disappears under routine contention. Use a split when independent scaling and isolation pay for the handoff across the expected workload.

## Key Takeaways

1. Count bytes on the busiest link and dependencies on the slowest path.
2. Transfer the computed length and the pending input token as distinct fields.
3. Reclaim memory only after both publication rights and outstanding writes have been resolved.

## References

Compare the split-pool studies with chunked prefill, then check the runtime documentation for which worker initiates each transfer.

- [Patel et al., Splitwise](https://arxiv.org/abs/2311.18677)

- [Zhong et al., DistServe](https://arxiv.org/abs/2401.09670)

- [Qin et al., Mooncake](https://arxiv.org/abs/2407.00079)

- [Agrawal et al., Sarathi-Serve](https://arxiv.org/abs/2403.02310)

- [NVIDIA Dynamo, Disaggregated Serving](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving)

- [Arun et al., Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving](https://arxiv.org/abs/2607.02043)

- [Yang et al., Who Moved My Decode Memory?](https://arxiv.org/abs/2612.41918)

---

## Related Chapters

- [Anatomy of an Inference Request](01-inference-request.md): where a prefill result becomes the first decode input
- [KV Cache Internals](02-kv-cache.md): which pages must remain pinned during a transfer
- [Inference Engine Architecture](04-inference-engines.md): how local schedulers coordinate shared execution plans
- [Inference Performance Engineering](06-inference-performance.md): how to compare pool layouts at the same service objective
- [Mixture of Experts](../23-llm-architecture/06-mixture-of-experts.md): why skewed expert traffic can dominate a collective

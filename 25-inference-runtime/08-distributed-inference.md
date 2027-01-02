# Distributed Inference and KV Transfer

## TL;DR

The first word of the answer appears sooner after a deployment. Then the stream stops. The worker that read the prompt has already sent that word. A second worker has to produce the next one, and it is still waiting for the first worker's memory of the conversation.

Moving prompt processing (**prefill**) and generation (**decode**) onto separate machines can protect short replies from long prompts. To decide whether the split helps, compare the waiting time it removes with the transfer time that the user actually feels. Then test a lost acknowledgement. Only one worker may continue the reply, even if both believe the transfer succeeded.

## Choose a Parallel Boundary

There are several ways to use a second machine. Follow what must cross the network to see which one addresses your problem.

| Placement | What moves | When the request waits |
|---|---|---|
| Another complete replica | A request and its response | When the chosen replica is busy or has a cold cache |
| Split a layer | Partial results from the same layer | At each required exchange within a forward pass |
| Split the stack of layers | The current batch's hidden states | When the next stage needs its input |
| Split prompt processing from generation | Saved keys and values, position and sampling state | When generation needs a piece of state that has yet to arrive |

Start with the smallest replica that meets the single-request memory and latency targets. Add independent replicas for more arrival capacity when the model fits. Replicas make routing and cache locality part of the performance problem. A hot prefix may attract more traffic than one replica can handle while the others have no reusable state.

Tensor parallelism partitions a layer. In a common arrangement, a column-parallel projection feeds a row-parallel projection and ranks combine their partial outputs. For an ideal ring all-reduce over $p$ ranks on a tensor of size $S$, each rank sends $2(p-1)S/p$ bytes over $2(p-1)$ rounds. With per-round startup $\alpha$ and effective bandwidth $B$, a simple estimate is

$$
T_\mathrm{ring}\approx2(p-1)\alpha+\frac{2(p-1)S}{pB}.
$$

With eight ranks, 32 active rows, hidden width 4,096 and BF16, $S=256$ KiB. Each rank sends 448 KiB for one such collective. Two per layer across 32 layers give 28 MiB sent per rank per iteration and 64 collective launches. A decode step with one row sends far fewer bytes but still has those dependencies. Measure the actual algorithm, including any fused reduction, overlapping work or sequence partitioning.

Pipeline parallelism moves activations across stages. At a stage boundary the simple activation tensor above is 256 KiB for that batch. The next token of a sequence waits for the last stage to return a sample. Other microbatches can fill the gap, subject to their own deadlines. Expert parallelism adds token dispatch and return across selected experts. Trace the slowest destination and actual routing skew for each phase. A prefill batch can keep many experts busy while a small decode batch spends most of its time starting transfers.

## Budget the Handoff on the Critical Path

Consider the last row. The prefill worker has read 8,192 positions. Each one left 128 KiB of keys and values across the layers. The decode worker needs access to $8{,}192\times128$ KiB, or 1 GiB. At a sustained 40 GiB/s the copy alone takes $1/40$ second, or 25 ms.

Before sending anything, ask which pages already exist at the destination. A verified match on 2,048 positions saves 256 MiB, leaving 768 MiB to transfer in an ideal 18.75 ms. Check that the layout is compatible and count the actual bytes crossing the busiest link, including any replication, scale metadata and padding.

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

Suppose the destination receives the final page and starts generating. Its acknowledgement disappears. A retry might now send the same request to a third machine. A request ID identifies the conversation, but we also need a number for each attempt, called an **epoch**. Only the current epoch can publish the result.

Reserve space at the destination and bind each write to a specific generation of the reserved range. Keep the source pages pinned while the transfer can still read them. Let the destination use a page only once the receiving device can see the completed write.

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

An idle decoder can still be full. Suppose each request reserves 1 GiB of destination memory while the transfer runs. At 24 arrivals per second with an average 80 ms wait, an average of $24\times0.080=1.92$ requests are holding reservations. That ties up 1.92 GiB before the GPU can use it.

If the system settles at a 400 ms average wait with the same admitted rate, the reservation grows to 9.6 GiB. With variable sizes use $\lambda\mathbb E[\text{bytes}\cdot\text{wait}]$, where $\lambda$ is the arrival rate. Large requests often take longer to copy, so multiplying separate averages can underestimate the pool you need.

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

## Would You Keep the Split on a Busy Link?

At peak load the link sustains 32 GiB/s. A prompt has 8,192 positions at 128 KiB each. The decode worker already has the first 2,048. A trace shows 12 ms of overlap and 3 ms of extra setup outside that overlap. Keeping both phases together would cost 18 ms of interference. Which path wins for this request? What if the destination restarts and loses the prefix?

::: details Check your reasoning

With the prefix, moving 0.75 GiB takes about 23.44 ms. The extra wait is $3+23.44-12=14.44$ ms. Splitting saves about 3.56 ms.

Without the prefix, moving 1 GiB takes 31.25 ms. If the same overlap holds, the wait is 22.25 ms. Keeping both phases together wins by 4.25 ms. Replay the cold period after a restart before relying on the warm result for capacity planning.

:::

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

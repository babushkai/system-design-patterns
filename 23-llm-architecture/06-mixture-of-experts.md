# Mixture of Experts

## TL;DR

A sparse model uses two experts per token. During a multilingual launch one host saturates its network while the median GPU is half idle. Adding replicas of the whole model increases the bill without explaining the bottleneck. Start with the matrix of assignments from source ranks to expert owners and the time each destination finishes.

A mixture of experts (MoE) trades conditional computation for routing, weight residency and synchronization. Capacity planning needs three quantities that a single parameter count hides. How many weights must be available, how many each token uses and how many distinct matrices the whole batch touches.

## The Routing Contract

Replace a dense feed-forward branch with a set of experts $F_e$. For one hidden state $x$ a router produces logits $z=W_rx$. In a simple top-$k$ implementation, select the largest $k$ logits, normalize over those indices $S$ and compute

$$
y=\sum_{e\in S}\frac{\exp(z_e)}{\sum_{j\in S}\exp(z_j)}F_e(x).
$$

For logits $(\log 6,\log 3,0)$ and $k=2$, the two weights are $2/3$ and $1/3$. Taking a full softmax and keeping the top two **without** renormalization yields 0.6 and 0.3. These rules have different output scales. With $k=1$ the first rule gives a constant weight of one and no gradient through that weight to the router. A Switch-style gate can retain the selected full-softmax probability. Preserve the checkpoint's activation, grouping, tie-breaking, scaling and normalization.

A shared expert runs for every token alongside routed experts. It can absorb common transformations while smaller routed experts specialize. Its weights and compute belong in every active-token budget. More, narrower experts can expose useful combinations and also shrink the matrix multiplies until they underutilize the device.

```mermaid
flowchart TD
    X["Token states"] --> R["Router and top k"]
    R --> D["Pack by destination"]
    D --> E["Exchange and run experts"]
    E --> C["Return and combine"]
    X --> S["Shared expert"]
    S --> Y["Add outputs"]
    C --> Y
```

## Count the Weights at Three Scales

Use a single layer with 64 independent gated experts of width 2,048 and model width 4,096. Exclude the router, shared branches and attention for this comparison. Each expert has $3\cdot4096\cdot2048=25{,}165{,}824$ parameters, or 48 MiB at BF16. The layer holds 3 GiB in expert weights. Top-two routing activates 96 MiB worth of parameters for one token. That number is neither the full resident size nor a fixed per-token HBM transfer.

Under independent uniform choices across tokens with two distinct experts per token, the probability a given expert is untouched after $N$ tokens is $(1-2/64)^N$. By linearity of expectation,

$$
\mathbb E[\text{distinct experts}]=64\left(1-(1-2/64)^N\right).
$$

At $N=32$ the expected count is about 40.8, or roughly 1.91 GiB of unique BF16 weights. At 256 tokens it is almost 64. Reuse across tokens and cache residency determine actual reads. A concentrated workload may touch fewer experts and finish later because one rank receives most assignments.

## The Dispatch Path

Expert parallelism puts different experts on different ranks. Tensor parallelism shards one expert's computation. They can coexist. First calculate the traffic across the slowest boundary, then decide which groups should fit inside a node.

```text
routes = topk_with_weights(router(x))
assignments = attach_origin_and_slot(routes)
send_counts = count_by_owner(assignments)
recv_counts = exchange_counts(send_counts)
require capacity_reserved(recv_counts)
packed, inverse = pack_by_owner_then_expert(x, assignments)
remote = all_to_all_variable(packed, send_counts, recv_counts)
values = grouped_expert_mlp(remote)
returned = reverse_exchange(values, recv_counts, send_counts)
y = weighted_scatter_add(returned, inverse, routes.weights)
```

The origin includes request or microbatch identity and token offset. The slot distinguishes the two routes of one token. With unequal split sizes, every participant must agree on counts and collective order, even a rank with no local tokens. A local allocation failure after peers enter the exchange can hang the group. Establish a coordinated failure path before launching the collective.

For 4,096 tokens across the group, two destinations per token, 4,096 BF16 components and no coalescing, the forward dispatch packs 64 MiB of activations. If 75% of assignments cross hosts, 48 MiB crosses the network. Returning equal-width results adds 48 MiB. This counts each payload once. Summing transmit and receive counters double-counts the same bytes. Routing metadata, padding, backward passes and protocol overhead add traffic. Combining multiple assignments to the same destination can reduce it.

A lower bound on exchange time is the largest of the bytes sent by one rank divided by its effective send bandwidth, the analogous receive term and bytes crossing a network cut divided by its usable capacity. An aggregate cluster bandwidth hides an overloaded destination. Compare histograms of senders and receivers with a timeline of the slowest rank. Only independent work can overlap that transfer.

## Training Under Skew

Let $N$ be tokens in the routing group and $E$ the number of experts. A capacity factor $c$ may allocate $\lceil cNk/E\rceil$ assignment slots per expert. With $N=4096$, $k=2$, $E=64$ and $c=1.25$, the mean is 128 and capacity is 160. An expert receiving 224 assignments overflows by 64 while others have space. Count assignments and affected **tokens** separately. One token can lose both routes.

A padded implementation pays for unused slots. A dropping implementation needs a defined fallback, such as a residual path, and must measure which tasks lose capacity. Dropless block-sparse execution can handle irregular sizes, paying for tile rounding and the longest destination. At inference, silently dropping assignments under unrelated batch load can change the answer to the same request. Prefer bounded admission or an explicitly qualified overflow path.

For illustrative top-one balancing let $f_e$ be the fraction of hard assignments to expert $e$ and $p_e$ the mean full-softmax probability. A common auxiliary term is $\alpha E\sum_e f_e p_e$. Uniform fractions and probabilities give $\alpha$. Hard counts are treated as constants for the gradient. Monitor router entropy, probability mass and actual assignments separately. A tiny consistent score lead can direct nearly every token to the same expert even when entropy is high.

A router z-loss penalizes squared log-sum-exp of logits to control their magnitude. It solves a different problem from balancing. Auxiliary-loss-free balancing can instead adjust a per-expert selection bias from recent load. In a design where the bias affects only selection, keep the original affinity for the mixture weight. Persist the bias and its update state with the checkpoint. An aggressive controller can oscillate between overloaded experts. Examine several update periods and per-domain demand before increasing gain.

## Serving a Hot Expert

Replay a fixed request trace and record the expert histogram per layer and rank for prefill and decode separately. Prefill has many rows per matrix. Decode may spend more time on launches, dispatch and waiting than arithmetic. A global average over both phases often recommends the wrong placement.

Assume two experts each receive 15% of assignments and share a destination. Moving one helps if the destination compute is saturated. If both are fed from one remote source, the source link can remain saturated. Replication helps only when the dispatcher spreads work across copies with identical versions. Budget extra memory, invalidate stale replicas on adapter or weight updates, and compare the output against a single-owner reference.

## Failure Modes

| Observation | Evidence | Response |
|---|---|---|
| Router entropy stable, one rank slow | Per-expert hard counts and rank mapping | Reassign or replicate hot experts and check the new traffic matrix |
| Loss jumps after resume | Saved router bias, optimizer state and capacity policy | Restore the routing state with the model |
| Correct local outputs, wrong batch results | Tagged token and slot round trip through uneven splits | Repair inverse permutation and weighted reduction |
| Only large groups hang | Last collective reached by each rank, including empty ranks | Coordinate count exchange and abort the whole failed group |

## Decision Framework

Compare with a dense branch at equal task quality and arrival distribution. Break down latency into route, pack, exchange, expert computation, return and combine. Vary batch size, placement and routing skew independently. Prefer a sparse design when the quality gain or useful computation saved survives the measured cost of residency and the slowest exchange. Preserve a deterministic small-batch implementation as the correctness oracle for every layout change.

## Key Takeaways

1. Active parameters predict one token's selected computation. Batch coverage sets a different pressure on memory.
2. Balance the actual communication paths as well as expert counts.
3. Routing policy, overflow behavior and the inverse permutation all affect model correctness.

## References

Switch and ST-MoE describe routing objectives. MegaBlocks and DeepEP address the execution costs that remain after routing.

- [Fedus et al., Switch Transformers](https://arxiv.org/abs/2101.03961)

- [Zoph et al., ST-MoE](https://arxiv.org/abs/2202.08906)

- [Dai et al., DeepSeekMoE](https://arxiv.org/abs/2401.06066)

- [Wang et al., Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2408.15664)

- [Gale et al., MegaBlocks](https://arxiv.org/abs/2211.15841)

- [DeepSeek-AI, DeepEP](https://github.com/deepseek-ai/DeepEP)

---

## Related Chapters

- [Distributed Training Internals](../16-ml-systems/15-distributed-training-internals.md): where expert exchanges fit into a distributed training step
- [Training Efficiency and Numerical Stability](../24-llm-training/04-training-efficiency.md): how to expose communication hidden behind useful work
- [Inference Engine Architecture](../25-inference-runtime/04-inference-engines.md): why workers need a consistent collective schedule
- [Inference Performance Engineering](../25-inference-runtime/06-inference-performance.md): how to measure latency under skewed arrivals

# GPU Kernels for Attention

## TL;DR

A long prompt runs out of GPU memory while computing attention. You split the text into two pieces and average their answers. The memory problem goes away. The answer quietly changes. What must pass between the pieces to preserve the result?

Attention computes a weighted average. For each group of positions keep **how much weight it carries** and **what it contributes**, along with the largest score so far to keep the arithmetic stable. FlashAttention uses this idea to process small blocks of data, called tiles, without saving the full table of scores in device memory.

## Follow the Bytes

A **kernel** is a program the GPU runs across many threads. For attention, start by asking what that program writes out. Imagine making a table with a row per query and a column per key. Twice as many tokens means twice as many rows *and* twice as many columns. The final output still needs just one vector per row.

For one batch element, 32 query heads and 8,192 positions, a full BF16 score tensor alone occupies $32\cdot8192^2\cdot2=4$ GiB. Storing a separate probability tensor at the same precision doubles that footprint. Writing and then rereading just one of these tensors moves 8 GiB. A causal mask removes nearly half the useful pairs. A dense rectangular allocation still occupies the whole rectangle.

A GPU thread block can keep a query tile and output accumulators on chip while streaming key/value tiles. Device memory holds the input and final output. Shared memory stages data reused across threads. Registers hold per-thread fragments and reduction state. Matrix multiply-accumulate instructions use specialized hardware, while row reductions, masking, rescaling and address generation have different execution limits. A peak tensor-core rate covers only part of the kernel.

```mermaid
flowchart TD
    Q["Query tile"] --> S["Scores and mask"]
    K["Key tile"] --> S
    S --> M["Row maximum and rescaling"]
    M --> A["Update sum and numerator"]
    V["Value tile"] --> A
    A -->|More tiles| S
    A --> O["Normalize and store"]
```

## Derive the Online Softmax

Try one row with values 2, 5 and 9. Suppose their weights before normalization are 1, 2 and 4. Read the first two together and the last one separately.

| Tile | Sum of weights | Weighted sum | Local average |
|---|---:|---:|---:|
| First two values | $1+2=3$ | $1\times2+2\times5=12$ | 4 |
| Last value | 4 | $4\times9=36$ | 9 |

Averaging 4 and 9 gives 6.5. The correct answer is $(12+36)/(3+4)=48/7$, about 6.86. We can discard each tile after we record the two sums. We divide only once, at the end.

Softmax produces these weights by exponentiating scores. Large exponents can overflow. Subtracting the same maximum score from every score rescales both sums equally, leaving the quotient unchanged. The catch is that we discover the maximum as we go.

For one query, define $s_j=q^\top k_j/\sqrt d$ on allowed positions. For a nonempty tile $A$, keep a maximum, a scalar denominator and a vector numerator,

$$
m_A=\max_{j\in A}s_j,\qquad
\ell_A=\sum_{j\in A}e^{s_j-m_A},\qquad
u_A=\sum_{j\in A}e^{s_j-m_A}v_j.
$$

When a new tile raises the maximum, earlier weights are now on the wrong scale. Set $m=\max(m_A,m_B)$ for disjoint tiles $A$ and $B$. Multiplying by $e^{m_A-m}$ puts the old sums on the new scale. Do the same for the other tile.

$$
\ell=e^{m_A-m}\ell_A+e^{m_B-m}\ell_B,\qquad
u=e^{m_A-m}u_A+e^{m_B-m}u_B.
$$

Each term now contains $e^{s_j-m}$, so $u/\ell$ is exactly the softmax-weighted output of the union. The merge is associative in real arithmetic. Floating-point reduction order changes low bits. Do not average the two normalized outputs directly because their probability masses differ.

Return to the table. Scores $(0,\log 2)$ give the first tile $(m,\ell,u)=(\log 2,1.5,6)$. The last score $\log 4$ gives the second tile $(\log 4,1,9)$. The new maximum halves the first tile's sums, so the answer is $(3+9)/(0.75+1)=48/7$. We recovered the same result without ever writing all three weights together.

```text
m, mass, numerator = -infinity, 0, zeros(d_value)
for tile in visible_kv_tiles(query_position):
    scores = scaled_dot(query, tile.keys)
    allowed = valid_mask(tile, query_position)
    if none(allowed): continue
    scores = where(allowed, scores, -infinity)
    next_m = max(m, max(scores))
    correction = exp(m - next_m)
    p = exp(scores - next_m)
    numerator = correction * numerator + p @ tile.values
    mass = correction * mass + sum(p)
    m = next_m
require mass > 0
return numerator / mass, m + log(mass)
```

The sketch assumes finite allowed scores and valid, initialized value lanes. Zero masked loads before arithmetic. Multiplying zero by a NaN in an unused value lane can still contaminate the output. Handle a fully masked tile before subtracting two negative infinities. For a fully masked **row**, specify a result or skip it entirely. A block-wide early return is unsafe if other threads still need a barrier.

### Test the reduction before tiling a GPU kernel

This Python reference uses scalar values so every intermediate fits on paper. The extra 1,000 in each score would overflow a naive exponential. Try every split point and compare with a single stable pass.

```python
from math import exp, isclose, log

def reduce_tiles(tiles):
    m, mass, total = -float("inf"), 0.0, 0.0
    for tile in tiles:
        if not tile:
            continue
        new_m = max(m, max(s for s, _ in tile))
        factor = exp(m - new_m)
        mass *= factor
        total *= factor
        for score, value in tile:
            weight = exp(score - new_m)
            mass += weight
            total += weight * value
        m = new_m
    if mass == 0:
        raise ValueError("no visible keys")
    return total / mass

row = [(1000, 2), (1000 + log(2), 5), (1000 + log(4), 9)]
for split in range(len(row) + 1):
    y = reduce_tiles([row[:split], [], row[split:]])
    assert isclose(y, 48/7, rel_tol=1e-12)
print(y)
```

The empty tile stands for an all-masked range. Remove the rescaling of just the numerator and the split after the second key fails. This isolates an error that a single-tile test cannot exercise.

## Mapping the Reduction to CUDA and Triton

There are two kinds of boundaries to keep straight when implementing this calculation. A tile boundary divides the work. A causal boundary determines what the model is allowed to see. If a tile starts halfway through a document, its first query can still read all earlier keys in that document.

A CUDA block or Triton program can own a tile of query rows for one batch-head pair. Index the query tile from a program ID. Load contiguous head dimensions with aligned vector accesses when possible. Compute the physical page once per contiguous KV run, and apply causal and padding tests using **logical** coordinates. A chunk that starts at position 1,536 needs the lower triangle shifted by 1,536. Using a square mask starting at zero can leave a one-token decode attending only to the first key.

For 128 query rows, 128 key rows and width 128, each BF16 Q, K or V tile is 32 KiB. Staging one Q plus two K/V buffer pairs uses 160 KiB before padding and metadata. A 128 by 128 FP32 output accumulator represents another 64 KiB distributed across threads if kept in registers. These estimates describe the storage needed by this particular layout. Actual code may stream Q, use tensor memory or subdivide rows. Check the compiler's register report and dynamic shared memory against the target architecture.

| Change | Potential benefit | Counter-signal |
|---|---|---|
| More query rows per program | Reuse a K/V load across more rows | Registers spill to local memory or too few blocks remain |
| More pipeline stages | Hide transfer behind matrix work | Shared memory prevents concurrent blocks |
| Fuse bias, mask or cast | Avoid a temporary and a launch | Longer live ranges and barrier stalls |
| Split the key range | Expose work for a small decode batch | Partial-state traffic and a second reduction dominate |

In Triton, benchmark a small set of tile dimensions, warp counts and pipeline stages keyed by head width, causal mode, dtype and shape regime. Mask out-of-bounds lanes on both loads and stores. Tune on representative lengths, including odd tails. Compilation and autotuning must finish before the latency measurement unless cold start is the experiment. Keep a conservative fallback for shapes that fail resource checks.

## Why Prefill and Decode Need Different Schedules

Prefill has many query rows. Assigning separate rows to different warps reduces cross-warp reductions. With a single decode token and a small batch there may be too few query tiles to occupy the machine. Divide the history into partitions and merge their $(m,\ell,u)$ statistics. A partition boundary need not be a semantic attention boundary.

For one query, eight partitions and width 128, storing each partial numerator plus two scalars in FP32 costs $8(128+2)4=4160$ bytes per head before alignment. The next kernel must read those partials. At short lengths the launch and extra traffic may dominate. At long lengths additional parallelism can outweigh that price. Test the switch point per batch size and KV layout.

Grouped-query attention exposes another reuse opportunity. If four query heads share one KV head, a kernel can stage a KV tile once for several queries. Each query still has its own maximum and denominator. Grouping more work increases register pressure. Measure HBM bytes per accepted token and spills together. Reusing an L2-resident tile can already hide some global traffic.

## What Changes Across FlashAttention Generations

- [FlashAttention](https://arxiv.org/abs/2205.14135) tiles the exact computation around memory movement and recomputes probabilities during backward.
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) improves work partitioning across thread blocks and warps and reduces non-matrix work. More query-side parallelism helps when batch and head count alone underfill the GPU.
- [FlashAttention-3](https://arxiv.org/abs/2407.08608) targets Hopper with asynchronous movement, warp specialization and overlap of matrix and softmax work. Lower-precision paths introduce separate accuracy questions.
- [FlashAttention-4](https://arxiv.org/abs/2603.05451) addresses asymmetric hardware scaling on Blackwell. Faster matrix operations make exponential throughput and shared-memory traffic more visible. The paper explores conditional rescaling, software exponential computation, tensor memory and two-block matrix operations.

A generation number does not establish support for your exact page layout, head width, dtype, mask or backward pass. Record the dispatched kernel name and inspect the trace for fallbacks. A framework can expose one attention API and choose different backends for adjacent batches.

## Reconstruct the Backward Pass

Save the output $O$ and per-row log normalizer $L=m+\log\ell$. Recompute a score tile and recover $P_{ij}=\exp(S_{ij}-L_i)$ for valid entries. For upstream gradient $dO$, the softmax derivative gives

$$
dV=P^\top dO,\quad dP=dO\,V^\top,\quad
dS_{ij}=P_{ij}\left(dP_{ij}-dO_i^\top O_i\right).
$$

The row correction follows because $\sum_j P_{ij}dP_{ij}=dO_i^\top O_i$. Then $dQ=dS K/\sqrt d$ and $dK=dS^\top Q/\sqrt d$. These equations assume no dropout. With dropout reproduce its mask and scale in the correct places. With shared KV heads sum contributions from all query heads in the group. A correct forward kernel can hide a missing gradient reduction.

## Failure Modes

| Pattern | Smallest useful test | Action |
|---|---|---|
| NaNs on ragged batches | A row with an entirely masked first tile | Skip empty contributions and sanitize masked loads |
| Wrong output only with a prefix | Compare one query at a nonzero offset to the dense reference | Repair the absolute mask coordinates |
| Slower after fusion | Inspect spills, barrier waits and active blocks | Reduce live state or split the fused path |
| Backward mismatch only under GQA | Accumulate two query-head gradients into one shared key | Correct grouped reduction ownership |

## Decision Framework

Start with a straightforward FP32 implementation for tiny tensors. Test forward and backward across lengths one below, equal to and one above every tile and page boundary. Include extreme finite scores, noncontiguous pages and mixed lengths. Compare output and gradient error distributions under each supported precision. Profile with device events after warm-up, then verify the speedup survives a mixed service trace. Never infer user latency directly from isolated kernel throughput.

## What Could a Plausible Average Hide?

Two tiles each contain one value. The scores are 0 and $\log 3$, and the values are 2 and 10. The GPU returns 6. Which shortcut would give that result? What second check could expose a masking bug?

::: details Check your reasoning

With weights 1 and 3 the result should be $(2+30)/4=8$. Averaging the two local answers equally gives 6. This is a hypothesis. Compare the running maxima, weights and numerators against the scalar reference to verify it.

Now mask the second key. The output should be 2. Repeat with the second key just across a tile boundary. A failure only at that split directs attention to how the kernel maps its local offsets to sequence positions.

:::

## Key Takeaways

1. Merge maxima, unnormalized mass and weighted values before dividing.
2. Prefill has query parallelism. Decode often needs a split over history and a second reduction.
3. Hardware changes the expensive part of softmax attention. Profile the actual dispatched path.

## References

Trace the reduction from the first FlashAttention paper through the hardware-specific changes, then inspect the Triton example.

- [Dao et al., FlashAttention](https://arxiv.org/abs/2205.14135)

- [Dao, FlashAttention-2](https://arxiv.org/abs/2307.08691)

- [Shah et al., FlashAttention-3](https://arxiv.org/abs/2407.08608)

- [Zadouri et al., FlashAttention-4](https://arxiv.org/abs/2603.05451)

- [Ye et al., FlashInfer](https://arxiv.org/abs/2501.01005)

- [Triton, Fused Attention Tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)

- [NVIDIA, CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)

---

## Related Chapters

- [Modern Attention Mechanisms](../23-llm-architecture/04-modern-attention.md): which queries can share a tile of keys and values
- [Training Efficiency and Numerical Stability](../24-llm-training/04-training-efficiency.md): when saving a statistic is cheaper than keeping activations
- [Inference Engine Architecture](04-inference-engines.md): how engines dispatch kernels and reuse captured execution
- [GPU Inference Internals](../17-llm-systems/11-gpu-inference-internals.md): where measured bytes and operations enter a roofline model

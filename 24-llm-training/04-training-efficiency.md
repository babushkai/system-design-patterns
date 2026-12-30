# Training Efficiency and Numerical Stability

## TL;DR

A job fits during the first forward pass and runs out of memory on the first optimizer step. Another fits until the first long document reaches a particular pipeline stage. They need different fixes. Capture the allocation timeline through initialization, backward, state creation, a full checkpoint and recovery before choosing a precision or sharding strategy.

Measure the wall time to a fixed validation result. Faster matrix multiplies can leave the step unchanged when reductions, quantization or recomputation dominate. A small persistent numerical bias can erase a throughput gain by increasing the number of updates required.

## Count the Peak on the Busiest Rank

Consider the example decoder with 5,939,400,704 parameters. Assume BF16 model weights and gradients, an FP32 master copy and two FP32 Adam moments. The policy is explicit because some implementations accumulate gradients in FP32 or update BF16 weights directly.

| Persistent state | Bytes per parameter | GiB before sharding |
|---|---:|---:|
| BF16 weights | 2 | 11.06 |
| BF16 gradients | 2 | 11.06 |
| FP32 master weights | 4 | 22.13 |
| FP32 moments | 8 | 44.25 |
| Total | 16 | 88.50 |

With eight data-parallel workers, sharding only master weights and moments gives $4+12/8=5.5$ bytes per parameter per rank, about 30.42 GiB. Sharding everything in the table gives an ideal persistent 11.06 GiB per rank. A layer must still become available where its computation runs. Gathered weights, prefetched layers, reduction buckets, duplicated embeddings and allocator slack occupy memory at overlapping times.

For each rank record $M(t)$ by category. Plan for $\max_{r,t}\sum_j M_{r,j}(t)$, adding a measured safety margin. Adding the maximum of every category overstates the peak if the peaks never coincide. Counting just persistent shards understates it. An apparently idle rank can own a large output projection and fail when validation requests logits for every position.

## Place the Same Update on 64 Devices

Consider eight nodes with eight devices each. Choose tensor parallelism of four, pipeline parallelism of two, and eight data replicas. In a simple mapping, each node holds one replica with two pipeline stages of four devices. A device participates in a four-rank tensor group, communicates with its corresponding rank on the neighboring stage and synchronizes gradients with the seven peers holding the same shard on other nodes. Draw these groups explicitly. A collective over the wrong eight ranks can sum gradients of different weights with identical shapes.

With two 4,096-position sequences per microbatch and 16 microbatches per replica, one update covers $8\cdot2\cdot4096\cdot16=1{,}048{,}576$ nominal positions. For equal stages and a simple non-interleaved flush schedule, the fraction of pipeline slots lost to fill and drain is approximately $(p-1)/(m+p-1)$ for $p$ stages and $m$ microbatches. Here it is $1/17$, about 5.9%. Changing to four stages with eight microbatches gives $3/11$, about 27.3%. Recompute the replica and batch counts as well if total hardware is fixed. [Megatron-LM](https://arxiv.org/abs/2104.04473) describes how interleaving trades additional communication for fewer idle slots.

Now consider [fully sharded data parallelism](https://arxiv.org/abs/2304.11277) across the eight replicas for one 4,096-square BF16 projection. After the four-way tensor split, one logical shard is 8 MiB. A full shard policy stores 1 MiB per replica at rest. A forward all-gather receives 7 MiB per participant. Resharding after forward can require another 7 MiB before backward, followed by a gradient reduce-scatter. With BF16 gradients, a ring reduce-scatter sends and receives another 7 MiB per participant. Count the three operations at their actual frequencies. Deferring a gradient synchronization does not automatically defer every parameter gather.

The model ties its input and output weights. If they live on different stages, decide whether to transfer the table or replicate it and reconcile gradients. Check one update against an unpartitioned tied table. Two identical copies at startup can silently become two different learned parameters.

## Activation Memory and Recomputation

A BF16 residual with batch two, length 8,192 and width 4,096 occupies 128 MiB. Saving one per layer across 32 layers uses 4 GiB. A single intermediate of width 11,008 occupies 344 MiB for that batch. Gate and up projections, dropout state, residuals and attention intermediates have different lifetimes. Avoid estimating activation memory from parameter count alone.

Activation checkpointing saves inputs at selected boundaries and reconstructs intermediates during backward. For a rough sequential model with $L$ uniform layers and segments of $k$ layers, storing $L/k$ boundaries and recomputing up to $k$ layers at once gives a peak proportional to $L/k+k$. The minimum near $\sqrt L$ assumes equal sizes, one live microbatch and comparable recomputation costs. An actual schedule often benefits from retaining expensive matrix outputs and recomputing cheap pointwise values.

```mermaid
flowchart TD
    X["Saved input and RNG"] --> F["Forward segment"]
    F --> O["Keep boundary output"]
    O --> D["Receive output gradient"]
    D --> R["Recompute segment"]
    X --> R
    R --> B["Backward and release"]
```

Recomputation must reproduce the original stochastic choices, routing and position metadata. A dropout mask drawn from the wrong random stream changes the gradient. Updating a running quantization statistic a second time during recomputation can change later steps even if the current step passes a loose comparison. Check forward loss, input gradients, parameter gradients and persistent state against a non-checkpointed run.

## Precision Is a Per-Operation Choice

A scaled representation stores $q=\operatorname{round}_{F}(x/s)$ and reconstructs $\widehat x=sq$. Choose positive $s$ so typical values use the representable range without clipping important outliers. For an E4M3 variant with maximum magnitude 448 and a tensor maximum 112, a simple current scale is $112/448=0.25$. A later maximum of 224 with that stale scale would require 896. Detect saturation before a loss spike. Zero tensors and nonfinite inputs need explicit handling.

| Format or recipe | Relevant property | Failure to test |
|---|---|---|
| FP16 | Narrower exponent range than BF16 | Gradient underflow and overflow before reduction |
| BF16 | FP32-like exponent range with fewer significant bits | Small updates lost when added directly to large weights |
| FP8 E4M3 and E5M2 | Trade mantissa precision for exponent range | Clipping versus quantization noise by tensor role |
| MXFP8 | Local scales for blocks of 32 using E8M0 | Different groupings after transpose |
| NVFP4 | E2M1 values with fine-grained scales | Scale overhead, outliers and backward bias |

Current scaling can require a reduction over a tensor before quantization. Delayed scaling predicts from a history of maxima and can pipeline that work, at the risk of missing a sudden distribution change. Synchronize scales only across the ranks that must interpret the same representation. Store the history and its step index for deterministic recovery.

The [Transformer Engine primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) documents an NVFP4 representation with a block of 16 four-bit values, an E4M3 block scale and an additional tensor scale. The block alone uses nine bytes, or 4.5 bits per value before padding and tensor metadata. A training recipe may share a scale across a 16 by 16 weight tile instead. Use the actual layout for memory calculations. Quantizing rows and then transposing them need not match quantizing the transpose because scale groups change.

For a linear layer $Y=XW$ the three matrix products are $XW$, $dY W^\top$ and $X^\top dY$. They depend on different orientations and value distributions. Producing both orientations from a higher-precision source avoids quantizing a previously rounded approximation again. A paired orthogonal transform $H$ along the reduction dimension preserves a product in exact arithmetic since $(AH)(H^\top B)=AB$. Randomized Hadamard transforms can spread outliers before rounding. Their cost and the remaining rounding error need separate measurement.

The [2026 NVFP4 comparison](https://arxiv.org/abs/2610.24343) reports different sensitivity across backward tensors and benefits from selective high precision in the studied recipes. Start with one class of projections. Compare against BF16 on a shared data order, then enable other paths independently. Retain higher precision for reductions and sensitive layers when that is what the experiment supports. Report what actually ran in four bits.

## One Safe Update Boundary

Loss scaling multiplies the loss before backward to keep small gradients representable, especially in FP16. Unscale before evaluating the real gradient norm. A distributed update must agree on overflow and count each logical gradient once. A sum of squared norms across replicas containing identical full gradients overestimates the norm.

```text
backward(loss * loss_scale)
finish_gradient_communication()
unscale_gradients(loss_scale)
bad = any_rank_nonfinite()
if bad:
    clear_gradients_everywhere()
    lower_loss_scale_together()
    retry_or_skip_by_recorded_policy()
else:
    norm = sqrt(sum_over_unique_shards(local_sum_of_squares()))
    require finite(norm)
    multiply_gradients(min(1, clip_limit / max(norm, epsilon)))
    update_all_parameter_groups()
    commit_successful_step_and_scale_state()
```

Check for nonfinite values in the reduction itself. FP32 accumulation or a scaled norm algorithm may be required. Clipping a gradient containing infinity cannot restore the lost direction. On repeated failure save a restricted diagnostic with layer, tensor role, maximum, zero fraction, clipped fraction and data batch identity. Replay in higher precision from a clean checkpoint.

## Overlap Without Changing Semantics

Hold the global batch fixed in the 64-device layout above. Splitting each two-sequence microbatch into two single-sequence microbatches raises the count from 16 to 32. The ideal two-stage bubble falls from $1/17$ to $1/33$. Both runs still process 1,048,576 positions per update. Smaller matrix operations can lower utilization, and repeated gathers may cost more than the saved bubble. Measure end-to-end step time and retained activations on each stage.

Backward computes both the input gradient needed by the previous stage and a local weight gradient. [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241) exploits that distinction to defer weight-gradient work into otherwise idle slots. Deferred work holds activations longer. Every required gradient must still reach the appropriate optimizer step. Use a trace of dependency edges, memory peaks and waiting time to evaluate overlap. A zero-bubble schedule on paper can stall on a shared collective link.

## Failure Modes

| Symptom | First comparison | Response |
|---|---|---|
| First update OOM | Allocation timeline before and after lazy state creation | Shard moments or reduce simultaneous buffers |
| Loss changes with checkpointing | RNG, routing and scale updates on replay | Make the recomputed region free of repeated side effects |
| NaNs on one rank only | Local maxima before and after communication | Coordinate skip and replay the first bad tensor in higher precision |
| Kernel speedup disappears at scale | Quantization, all-gather and exposed pipeline gaps | Move the bottleneck before lowering more precision |

## Decision Framework

Baseline a full update in BF16 with conservative reductions. Change one memory lifetime or arithmetic path, replay a fixed batch and check gradients. Then compare a training interval including long examples, a checkpoint and restart. Gate the rollout on held-out loss, task quality, worst-rank headroom, overflow frequency and committed targets per device-hour. Retain a known-good recipe and matching optimizer checkpoint for rollback.

## Key Takeaways

1. The memory limit is a simultaneous peak on one rank. Persistent bytes are its lower bound.
2. Storage precision, operand precision, accumulator precision and update precision are separate decisions.
3. Recompute and overlap move work in time. Preserve randomness, state transitions and gradient ownership when moving it.

## References

The format papers define representation. Compare the training studies with the engine guide for the actual scale layout and exceptions.

- [Micikevicius et al., Mixed Precision Training](https://arxiv.org/abs/1710.03740)

- [Micikevicius et al., FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)

- [Chen et al., Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)

- [Rajbhandari et al., ZeRO](https://arxiv.org/abs/1910.02054)

- [Qi et al., Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241)

- [NVIDIA, Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)

- [Agrusa et al., What Matters for NVFP4 Training?](https://arxiv.org/abs/2610.24343)

- [NVIDIA, Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)

---

## Related Chapters

- [Distributed Training Internals](../16-ml-systems/15-distributed-training-internals.md): how parameter and gradient sharding affect communication
- [Optimizers for Language Models](03-optimizers.md): what state a mixed-precision optimizer must recover
- [GPU Kernels for Attention](../25-inference-runtime/03-gpu-kernels.md): why tiling changes the intermediates saved for backward
- [Mixture of Experts](../23-llm-architecture/06-mixture-of-experts.md): where sparse routing adds variable-size temporary buffers
- [Diagnosing Training Instability](08-training-stability.md): where a precision change can erase a meaningful logit margin

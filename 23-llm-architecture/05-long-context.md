# Long-Context Models

## TL;DR

A service accepts 128K positions and passes a single-key lookup at the end of the prompt. A user asks it to reconcile an amended invoice with the original terms in the middle of a file and receives the obsolete amount. The limit that matters here is the longest input at which the task still succeeds within its deadline.

Establish four separate limits. The tokenizer and engine must accept the request, the position transform must match training, the model must use the required evidence, and the fleet must meet its service objective. A larger configuration value establishes only part of the first condition.

## Why Relative Phase Matters

Rotary position embeddings (RoPE) rotate pairs of query and key coordinates. In a common convention the angular frequency of pair $i$ is $\omega_i=\theta^{-2i/d_r}$ for rotary dimension $d_r$ and base $\theta$. Let $R(p)$ contain the two-dimensional blocks

$$
R_i(p)=\begin{bmatrix}
\cos(p\omega_i)&-\sin(p\omega_i)\\
\sin(p\omega_i)&\cos(p\omega_i)
\end{bmatrix}.
$$

Apply the rotation to both sides of a dot product. Since rotation preserves lengths and rotations within each plane compose by addition,

$$
(R(p)q)^\top(R(s)k)=q^\top R(s-p)k.
$$

A common shift cancels under these fixed frequencies. That identity explains why attention can depend on relative position. It does not imply reliable behavior at every unseen distance. A head can learn a useful combination of phases only over the range it saw during training. An isolated frequency repeats every $2\pi/\omega_i$ units in continuous position space. Several frequencies jointly represent distance.

A practical unit test takes $q=k=(1,0)^\top$, $\omega=1$ and positions 2 and 5. The dot product is $\cos 3$, about $-0.990$. Move both positions forward by 100. The result should agree within tolerance. Now rotate only the query again. The test should fail. Include multiple planes and different vectors to expose swapped adjacent-pair and split-half layouts.

## Extending the Range

Suppose a model trained at 8,192 positions needs 65,536. With position interpolation by a factor of eight, evaluate rotations at $p/8$. The largest new index maps to 8,191.875, near the old range. The phase increment between neighbors in the fastest plane also drops from one radian to 0.125. The previous example now gives $\cos(3/8)\approx0.931$. A formerly distinct local relationship has changed substantially.

| Method | What changes | Regression to isolate |
|---|---|---|
| Direct extrapolation | Keep frequencies and evaluate longer distances | Unseen combinations of phases |
| Linear interpolation | Compress all distances uniformly | Nearby tokens become harder to distinguish |
| Frequency-dependent scaling | Change slow and fast planes differently | Sensitivity to local order and distant evidence |
| Continued long-context training | Adapt weights to new lengths and tasks | Short-input quality and training cost |

YaRN uses frequency-dependent interpolation with a transition region and an attention magnitude adjustment. Treat the interpolation settings, original length, rotary fraction, attention scale and any dynamic policy as part of the model revision. Changing a base in one kernel while another uses a cached trigonometric table from the old setting can pass all shape checks.

### The cache boundary

A common implementation stores already rotated keys. With a length-dependent frequency schedule, a prefix computed below a threshold may differ from the same prefix computed as part of a longer request. Even if the first layer's keys could be re-rotated, later-layer hidden states can reflect different earlier attention. Decide the schedule before prefill and preserve it, or rebuild the affected state under the new schedule. Include the effective policy in cache identity.

```mermaid
flowchart TD
    P["Prefix under schedule A"] --> D{"Same position policy?"}
    D -->|Yes| R["Reuse verified prefix"]
    D -->|No| F["Recompute under B"]
    F --> C["Continue at logical offset"]
    R --> C
```

Use integer logical positions and form phases at sufficient precision before casting. BF16 has only eight significant binary digits including the leading bit. At 65,536 the next larger representable value is 66,048. Casting position IDs to BF16 before multiplying can give hundreds of adjacent tokens the same index. Inspect the phase inputs directly when quality falls in steps.

## Paying for the Window

For the example GQA model, 65,536 positions consume 8 GiB of logical KV. At 131,072 positions they consume 16 GiB. Going from 8,192 to 65,536 increases linear projection work by eight and dense causal attention pairs by almost 64. Tiled attention avoids the full matrix in high-bandwidth memory but retains those pairs. Chunking the prompt changes scheduling opportunities. It leaves the dependency on earlier chunks intact.

An implementation that shards the sequence across $P$ workers can keep queries local and circulate KV blocks as in Ring Attention. Each worker combines partial softmax statistics over received blocks. In a simple full ring with equally sized shards it receives $(P-1)/P$ of the layer's complete KV payload. For 65,536 positions at 4 KiB per layer per position, four workers receive 192 MiB each per layer before protocol overhead. This is a forward-pass example. Causal skipping, backward gradients, replication and overlap change the transfer.

Contiguous causal shards also create imbalance. With four equal chunks, the first evaluates one diagonal triangle and the last evaluates three rectangles plus a triangle. Ignoring edges, their pair counts differ by a factor of seven. Pairing early and late ranges can balance work, provided masks and positions still refer to the original sequence. Trace the last rank to finish before increasing the parallel degree.

### When to exchange heads instead of circulating blocks

[DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509) uses an all-to-all exchange to turn a sequence partition into a head partition. A worker begins with all heads for a quarter of the sequence, receives its assigned heads for the full sequence, runs attention, then reverses the exchange for the output. With 32 query heads and eight KV heads on four workers, assign eight query heads and their two matching KV heads to each worker. No KV replication is needed under that layout.

For one 65,536-position BF16 sequence, each worker initially holds 128 MiB of queries and 64 MiB of keys and values per layer. Its output is 128 MiB. If each exchange keeps a quarter local, the two forward exchanges send $0.75(128+64+128)=240$ MiB per worker. The full ring described above sends 192 MiB per worker. This comparison excludes backward, packing and link contention. The exchange may still win if a single long attention call uses the device better than several smaller block calls.

At 16 workers there are fewer KV heads than workers. Check whether the implementation replicates heads, reduces the head-parallel degree or combines a smaller exchange group with a ring across groups. Measure peak staging buffers and per-link traffic before choosing. A layout that balances FLOPs can still saturate one network rail.

## Test for Use of Evidence

Create synthetic records where the correct answer changes if and only if a particular amendment applies. Move the relevant evidence while keeping token count and distractor distribution stable. Use held-out natural tasks as a second gate. A synthetic pass can prove the model followed a controlled dependency without establishing production accuracy.

```text
for length in [4096, 8192, 16384, 32768, 65536]:
    for position in [early, middle, late]:
        for case in independent_cases:
            x, y = place_amendment(case, length, position)
            a, b = change_only_effective_amount(x, y)
            require same_token_budget(x, a)
            record(correct(x, y) and correct(a, b), latency, truncation)
```

The two members of a pair share evidence and should count as one trial. Ask for the source span as well as the amount, and include missing-evidence cases where abstaining is correct. Add competing dates, conflicting revisions and multi-hop joins. Test both a fresh prompt and a cached continuation crossing each scale boundary.

Suppose a release requires at least 95% paired success per critical cohort. A middle-position sample passing 97 of 100 trials has a two-sided 95% Wilson lower bound around 91.5% under independent sampling. The point estimate clears the line. The uncertainty does not. Predeclare sample sizes, how multiple cohorts affect the decision and the treatment of timeouts. Cluster by source document if several variants reuse the same material.

## Failure Modes

| Pattern | Distinguishing experiment | Action |
|---|---|---|
| Failure at an exact power of two | Inspect position dtype, rotary table length and clipping | Correct indexing and reprocess affected prefixes |
| Same prompt differs after a cached continuation | Compare schedule and first divergent layer to a full run | Pin policy or rebuild state |
| Only middle evidence fails | Move the same fact without moving the question | Retrieve or reorder evidence and retest conflicts |
| All lengths regress during rollout | Route short prompts to an isolated pool | Separate queue interference from changes in model quality |

## Decision Framework

Publish a tested envelope per task and language. Name the longest length for which every required position cohort clears its quality bound and the latency objective under representative load. Reserve output space and tool results before accepting input. If evidence exceeds that envelope, try retrieval with provenance or staged extraction and a final reconciliation step. Measure evidence recall again after compression. Reject or ask for narrower input when the system cannot preserve the required material.

## Key Takeaways

1. Relative phase is an algebraic property. Reliable distant reasoning needs evidence at the intended distances.
2. Position scaling can alter short-range behavior and invalidate cached state.
3. A supported window is a joint statement about retained evidence, correctness, capacity and deadlines.

## References

The position papers motivate the transform. Lost in the Middle and RULER provide complementary ways to test its useful range.

- [Su et al., RoFormer](https://arxiv.org/abs/2104.09864)

- [Chen et al., Position Interpolation](https://arxiv.org/abs/2306.15595)

- [Peng et al., YaRN](https://arxiv.org/abs/2309.00071)

- [Liu et al., Ring Attention](https://arxiv.org/abs/2310.01889)

- [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172)

- [Hsieh et al., RULER](https://arxiv.org/abs/2404.06654)

---

## Related Chapters

- [Modern Attention Mechanisms](04-modern-attention.md): what local and recurrent layers retain at long distances
- [Context Management](../17-llm-systems/08-context-management.md): which evidence an application can safely remove
- [Pretraining at Scale](../24-llm-training/01-pretraining.md): how long sequences affect a training compute budget
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): why position policy belongs in cache identity
- [State Space and Diffusion Language Models](08-alternative-architectures.md): what a recurrence retains after individual keys are gone

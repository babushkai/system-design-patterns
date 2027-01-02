# Long-Context Models

## TL;DR

The invoice says 800 euros. A later amendment on page 43 reduces it to 650. The assistant accepts the whole file and still tells the customer to pay 800. How long a document can you honestly promise to handle?

Set the limit at the longest length where the service **uses the right evidence and meets its deadline**. To find it, change one amount, move one paragraph and time the answer. The resulting failures tell you whether to investigate the input, the model's position calculation or the serving system.

## Change One Fact Before Adding More Text

Make a second copy of the file with an amendment for 620 euros. Keep the original 800 and the question in both copies. Verify the final token IDs still include both amounts after the chat template and any truncation. Ask for the amount due and the passage that determines it.

| Result for the two copies | What to check next |
|---|---|
| 800 and 800 | Move the amendment beside the question. Does the answer start following it? |
| 650 and 650 | Check which document revision reached the model and repeat from an empty cache. |
| 650 and 620, both late | Trace queue time, prompt processing and generation separately. |

If moving the paragraph helps, hold the text fixed and vary its distance from the question. To understand what that tests, look at how attention represents distance.

## Why Relative Phase Matters

Picture two arrows pointing right. Turn the first through two radians and the second through five. Their angle differs by three radians. Turn both by another hundred radians and the difference stays three. A dot product between unit arrows reads out the cosine of this difference. The model can use this trick in many coordinate pairs, each turning at a different speed.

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

The invoice fits at 65,536 positions. What happens if we double that limit? At 128 KiB of saved keys and values per position, a single full request grows from 8 GiB to 16 GiB. The number of comparisons in full causal attention grows from $T(T+1)/2$ to $2T(2T+1)/2$, almost four times as many. A team that doubles only its memory budget can still miss the deadline.

Processing attention in tiles avoids storing the full score matrix. Chunking the prompt lets the scheduler interleave other requests. Both still have to account for the earlier tokens. To split the work over machines, choose which data should travel.

An implementation that shards the sequence across $P$ workers can keep queries local and circulate KV blocks as in Ring Attention. Each worker combines partial softmax statistics over received blocks. In a simple full ring with equally sized shards it receives $(P-1)/P$ of the layer's complete KV payload. For 65,536 positions at 4 KiB per layer per position, four workers receive 192 MiB each per layer before protocol overhead. This is a forward-pass example. Causal skipping, backward gradients, replication and overlap change the transfer.

Contiguous causal shards also create imbalance. With four equal chunks, the first evaluates one diagonal triangle and the last evaluates three rectangles plus a triangle. Ignoring edges, their pair counts differ by a factor of seven. Pairing early and late ranges can balance work, provided masks and positions still refer to the original sequence. Trace the last rank to finish before increasing the parallel degree.

### When to exchange heads instead of circulating blocks

[DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509) uses an all-to-all exchange to turn a sequence partition into a head partition. A worker begins with all heads for a quarter of the sequence, receives its assigned heads for the full sequence, runs attention, then reverses the exchange for the output. With 32 query heads and eight KV heads on four workers, assign eight query heads and their two matching KV heads to each worker. No KV replication is needed under that layout.

For one 65,536-position BF16 sequence, each worker initially holds 128 MiB of queries and 64 MiB of keys and values per layer. Its output is 128 MiB. If each exchange keeps a quarter local, the two forward exchanges send $0.75(128+64+128)=240$ MiB per worker. The full ring described above sends 192 MiB per worker. This comparison excludes backward, packing and link contention. The exchange may still win if a single long attention call uses the device better than several smaller block calls.

At 16 workers there are fewer KV heads than workers. Check whether the implementation replicates heads, reduces the head-parallel degree or combines a smaller exchange group with a ring across groups. Measure peak staging buffers and per-link traffic before choosing. A layout that balances FLOPs can still saturate one network rail.

## Test for Use of Evidence

Turn the invoice pair into a test suite. Use amounts whose replacements preserve token count, hold the distractor distribution stable and vary the position of the amendment. Include edits to an unrelated amount where the correct answer should stay fixed. Then repeat with held-out customer-like tasks. A controlled pair can establish a dependency while missing the variety of real documents.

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

## Which Window Can You Advertise?

At 32K every required group has cleared the release tests. At 64K, 98 of 100 middle-position files pass with the original amendment and 97 pass with its replacement. The release rule requires at least 96 correct **pairs** and every request meets its deadline. Are you ready to advertise 64K?

::: details Check your reasoning

Keep 32K for now. At worst the two failures on the originals and three on the replacements affect different pairs. That leaves 95 complete successes. At best the two failures overlap with two of the three, leaving 97.

Join the results by file ID. The two totals cannot settle the decision. This exercise uses a fixed count gate. If a confidence bound is also required, apply it to the paired results.

:::

## Key Takeaways

1. Verify that both versions of a changed fact reach the model. Score the pair and the cited passage.
2. A shared rotation preserves relative angles. Changing the frequency schedule can invalidate a prefix computed under the old schedule.
3. Publish the limit for the task that passed. If correct answers arrive late, [time the first output and each pause](../25-inference-runtime/06-inference-performance.md).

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

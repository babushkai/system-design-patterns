# Modern Attention Mechanisms

## TL;DR

A support assistant needs to quote a clause from the first page of a long contract. The server can spare 4 GiB for the model's memory of this request. One design fits by keeping fewer copies of every position. Another fits by forgetting older positions. Which can still look up the clause directly?

Trace **what a future question can read** before comparing memory use. We will price three choices separately. Heads can share information about each token, a layer can store that information in compressed form, or the model can restrict the positions it reads.

## Sharing Across Query Heads

Think of a head as one way to ask a question about the text so far. For each earlier token a **key** helps decide how much attention it gets and a **value** supplies the information to mix into the answer. Saving these pairs for later questions gives us the key–value (KV) cache.

Take 32 questions. If every question has its own set of keys and values, each layer saves 32 pairs per token. If four questions consult the same set, it saves eight pairs. The questions can still differ. A head looking for an amount and a head looking for a date can put their highest weights on different words.

With $L$ uniform layers, $H_{kv}$ key/value heads of dimension $d_h$ and $b$ bytes per element, an unsharded dense cache for one sequence of $T$ positions needs

$$
M_{\mathrm{KV}}=2LT H_{kv}d_h b.
$$

The factor two counts keys and values of equal width. Use separate terms for unequal widths. This is logical payload before alignment, allocator overhead, replicas and temporary buffers. Keep 32 query heads, 32 layers and width 128 per head in BF16. Change only the number of KV heads.

| Design | KV heads | Queries per group | Bytes per position | Payload at 32,768 positions |
|---|---:|---:|---:|---:|
| Multi-head attention (MHA) | 32 | 1 | 524,288 | 16 GiB |
| Grouped-query attention (GQA) | 8 | 4 | 131,072 | 4 GiB |
| Multi-query attention (MQA) | 1 | 32 | 16,384 | 512 MiB |

Grouped-query attention fits the contract's 32,768 positions in the 4 GiB payload budget and keeps the first page addressable. That leaves no space in this allowance for overhead. A kernel that expands the eight KV heads back to 32 in memory can also lose much of the bandwidth benefit. Measure actual reads and peak allocations between kernels.

With eight tensor-parallel ranks, eight KV heads can be assigned one per rank. With one KV head, a runtime may replicate that head on all eight ranks to avoid communication. Then both GQA and MQA store one local head per rank. Check allocation on the most constrained rank before budgeting an eightfold increase in concurrency.

The GQA paper describes initializing shared heads by pooling corresponding K/V weights and continuing training. The softmax of averaged scores generally differs from the average of separate attention outputs. Pooling is an initialization strategy. An existing checkpoint that was trained with separate heads needs a measured conversion and recovery budget.

## Latent State and Weight Absorption

Sharing reduced the number of KV pairs. Now suppose we save one shorter description of a token and reconstruct what each head needs from it. This saves bytes only if the runtime can use the description without writing every expanded pair back to memory. The next two identities show how to do the work on the query and the final output instead.

Multi-head latent attention (MLA) stores a compressed vector $c_j$ for token $j$. Consider just the content component. With column-vector notation for this derivation, let $k_{j,h}=U_h^K c_j$ and $v_{j,h}=U_h^V c_j$. Then

$$
q_h^\top k_{j,h}=((U_h^K)^\top q_h)^\top c_j,\qquad
\sum_j p_{hj}v_{j,h}=U_h^V\left(\sum_j p_{hj}c_j\right).
$$

Project the query once, score the latents, accumulate a weighted latent per head, then expand the result. The algebra moves work across the sequence reduction. A naive implementation that expands all cached keys and values at every step can produce correct logits and terrible latency.

```mermaid
flowchart TD
    C["Cached latent"] --> S["Content score"]
    Q["Projected query"] --> S
    P["Rotary score"] --> A["Add and normalize"]
    S --> A
    A --> R["Weighted latent sum"]
    C --> R
    R --> V["Expand per head"]
```

A position-dependent rotation on the expanded key would insert $R_j$ between the query and the projection. Its dependence on $j$ prevents a single query transform from absorbing it for all keys. DeepSeek-V2 separates a rotary component. Store that position-sensitive key alongside the latent and add its score **before** the common softmax. Two separately normalized contributions implement a different rule.

For an illustrative 512-element latent and a shared 64-element rotary key per layer, the payload across 32 layers at two bytes is $32(512+64)2=36{,}864$ bytes per position, or 1.125 GiB at 32,768 positions. The latent occurs once even though it supplies both K and V. This calculation assumes a compressed decode path. Prefill may expand tensors for a fast dense kernel. Measure the transition peak and the extra dot-product width separately.

## Choosing Which Positions Survive

Suppose a layer keeps just the latest 4,096 positions. At the end of the contract, a question cannot directly score a key on page one in that layer. An earlier layer may already have passed information about that page forward. With a window of $w$ including the current token, each additional layer reaches at most $w-1$ positions farther back. With stride one and no global paths, $L$ layers can therefore reach at most $1+L(w-1)$ positions. Test verbatim quotes separately from questions a summary can answer.

A sparse selector can score compressed blocks, retrieve a subset of full-resolution blocks and also retain a local window. The [Native Sparse Attention design](https://arxiv.org/abs/2502.11089) trains several such paths together. Account for the selector, index reads and partially occupied tiles. If eight heads independently select eight disjoint blocks, a shared loader may have to fetch 64 blocks. Report the union per group alongside the per-head selection limit.

```text
for group in kv_groups:
    candidates = causal_blocks(positions, group)
    selected = select_blocks(query[group], summaries[candidates], k)
    ids = unique(selected + local_window_blocks)
    tiles = fetch(ids)
    scores = mask_future_and_padding(query[group] @ tiles.keys.T)
    output[group] = softmax(scores * scale) @ tiles.values
```

This is a single sparse path, with a nonempty local window and positive scale. The block summary used for selection must itself be causal. A summary containing later tokens can leak future information during training even if the final score mask looks correct. Change only the suffix and verify that earlier outputs and routing decisions remain invariant.

## Recurrence and Hybrid Layers

For a feature map $\phi$ with a positive denominator, kernelized linear attention admits an incremental form. Using column vectors,

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top,\quad z_t=z_{t-1}+\phi(k_t),\quad
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)}.
$$

The state size depends on feature and value dimensions. It stays fixed with sequence length. This factorization uses a chosen kernel and generally changes exact softmax attention. Superposed writes can interfere. A delta-rule memory instead updates with a residual such as $v_t-S_{t-1}^\top k_t$ so an already correct association needs little change. Gating controls decay. Details such as normalization, convolution buffers and update order belong to the checkpoint.

This has a runtime consequence. A KV sequence can often roll back by shortening its logical length. An overwritten recurrent state needs a snapshot or replay. To share prefixes or verify several draft tokens, budget state at branch points and test rejection at every intermediate offset. Include per-layer convolution history in the snapshot.

For eight global layers and 24 local layers of width 4,096 positions, a 65,536-position sequence at 4 KiB per layer per position costs $8\cdot65536\cdot4096+24\cdot4096\cdot4096$ bytes, or 2.375 GiB. A fully global model would need 8 GiB. A hybrid with recurrent layers instead pays their actual state bytes plus the global term. Illustrate the **slope** of memory against length as well as the intercept when comparing designs.

## What Recent Results Change

The [DeepSeek-V4.1-Flash report](https://arxiv.org/abs/2609.19969) combines cross-layer reuse in compressed sparse attention with FP4 KV storage. Its reported 890 bytes per token describes the **global HBM component**. The report treats persistent host or SSD state and bounded replay separately. Multiplying the global figure by the context limit omits local working state and restore work. A capacity review should request all three numbers and the latency distribution after eviction.

The [Ark preprint](https://arxiv.org/abs/2612.06276) studies routing individual tokens to retained softmax memory or recurrent state, with queries reading both. This makes the memory slope workload-dependent. Its experiments at 400M to 2B parameters motivate a replay test on the target workload. They do not establish an allocation bound for a different model. Measure high-percentile retention per layer on repetitive code, tables and multilingual text, and reserve room for the worst permitted route.

## Failure Modes

| Symptom | Evidence to collect | Corrective action |
|---|---|---|
| Fewer KV heads, unchanged local memory | Per-rank head ownership and expanded buffers | Change sharding or use a kernel that reads shared heads directly |
| Excellent short prompts, missing distant fields | Selector recall against known evidence blocks | Increase local or global coverage and retest competing evidence |
| Fast steady decode, large first-step peak | Trace expanded K/V lifetime across phase transition | Release or stream conversion buffers before admitting more prompts |
| Divergence only after a rejected draft | Recurrent snapshots and convolution offsets | Restore all state or replay from a verified boundary |

## Decision Framework

Hold the tokenizer, tasks and latency budget fixed. First measure exact retrieval, compositional questions and short-context regressions. Then compare persistent bytes, peak scratch, measured reads, replay after interruption and cost per correct answer. For an existing checkpoint, begin with a mathematically equivalent execution path. A change to which information survives requires a model evaluation and often training.

## Will One KV Head Free Memory on Every GPU?

The eight KV heads together need 4 GiB for 32,768 positions. Each of eight GPUs holds one head. A proposed single-head model copies that one head onto all eight GPUs. For the same 32,768 positions, how much KV memory does each GPU save? Would you promise eight times as many conversations?

::: details Check your reasoning

Each GPU currently holds $4\,\text{GiB}/8=512$ MiB. With replication each GPU still holds the entire 512 MiB single head. The saving on the limiting device is zero.

Ask for the per-device allocation trace. Partitioning that last head could save memory, but then price the communication on each decode step and test the contract lookup again.

:::

## Key Takeaways

1. Count distinct KV pairs, bytes per pair and retained positions separately. Each changes a different part of the design.
2. Check the busiest GPU after replication and temporary expansion. That device can still limit admissions.
3. Keeping the first page addressable gives the model a chance to use it. [Test whether the answer changes when the evidence changes](05-long-context.md).

## References

The first three papers change the state stored for a position. The later designs also change which history is directly accessible.

- [Shazeer, Fast Transformer Decoding](https://arxiv.org/abs/1911.02150)

- [Ainslie et al., GQA](https://arxiv.org/abs/2305.13245)

- [DeepSeek-AI, DeepSeek-V2](https://arxiv.org/abs/2405.04434)

- [Yuan et al., Native Sparse Attention](https://arxiv.org/abs/2502.11089)

- [Katharopoulos et al., Transformers are RNNs](https://arxiv.org/abs/2006.16236)

- [Yang et al., Gated Delta Networks](https://arxiv.org/abs/2412.06464)

- [DeepSeek-AI, DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)

- [Bick et al., Not Every Token Deserves Softmax](https://arxiv.org/abs/2612.06276)

---

## Related Chapters

- [Long-Context Models](05-long-context.md): how to verify what a longer window actually preserves
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): how logical state becomes physical pages and shared prefixes
- [GPU Kernels for Attention](../25-inference-runtime/03-gpu-kernels.md): how a kernel can reuse a tile without duplicating heads
- [Advanced Decoding](../25-inference-runtime/05-advanced-decoding.md): why a draft rejection requires reversible state
- [State Space and Diffusion Language Models](08-alternative-architectures.md): when fixed-size state and blockwise generation can work together

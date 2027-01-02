# KV Cache Internals

## TL;DR

Eight people ask different questions about the same document. Each conversation needs 544 MiB at its promised length. You have 4 GiB available. Can the server accept all eight? Eight private copies need 4,352 MiB. Sharing the first 256 MiB across the group brings that down to 2,560 MiB.

That saving depends on **where the conversations first differ**. Work out which pages can be shared, how much private space each reply can still consume and when a cancelled request actually gives its pages back. Those three decisions determine whether the next request fits.

## From Model Shape to a Page Table

Each time the model writes a new token, attention looks back at earlier tokens. The **key** for an earlier position helps determine how strongly to attend to it. The **value** supplies information to the new token. A key–value (KV) cache keeps those vectors so the model can read them again without recomputing the document.

Price one position first. Our example model stores eight pairs of vectors at each of 32 layers. Each vector has 128 numbers, each taking two bytes. Counting both the key and the value gives

$$
b_{\mathrm{KV}}=2\cdot32\cdot8\cdot128\cdot2=131{,}072\ \text{bytes}.
$$

That is 128 KiB. The document's first 2,048 positions therefore cost 256 MiB. A server can allocate space in fixed-size **pages**. With 16 positions per page we allocate 2 MiB at a time. The document occupies 128 complete pages.

Assume a single unsharded 4 GiB pool after the model weights, workspace, graph buffers and a safety margin have been set aside. This gives 2,048 page slots. We use a common page index across layers. Actual allocators may maintain separate layer pools or pack heads differently.

For logical position $t$ and page size $B$, the sequence table maps $\lfloor t/B\rfloor$ to a physical page, and $t\bmod B$ gives the offset. If a sequence maps to pages $[17,4,91]$, position 35 is in page 91 at offset three. Position IDs and causal masks still use 35. A kernel consumes the mapping and length together. Stale length can expose unwritten values even if the table itself is correct.

```mermaid
flowchart TD
    A["Sequence A"] --> P["Shared full page 17"]
    B["Sequence B"] --> P
    P --> Q["Shared full page 4"]
    Q --> X["Private tail 91"]
    Q --> Y["Private tail 23"]
```

A page table removes the need to reserve one contiguous maximum-length region for every request. It leaves tail waste and metadata. With lengths uniformly distributed modulo $B$, expected unused positions in a private last page are $(B-1)/2$. Real templates often align lengths, so measure the histogram. Smaller pages reduce rounding and improve prefix granularity. Larger pages reduce indirection and can fit kernel tiles better.

## Admission Under Shared Prefixes

Each conversation has 4,101 computed positions. We promise room for 251 more. At the limit, $4{,}101+251=4{,}352$ positions fill 272 pages. Each request can point to the same 128 immutable pages for the document, then use 144 private pages. The server needs $128+8\times144=1{,}280$ physical pages, or 2,560 MiB. This assumes all eight requests may share data and have identical state for those positions.

Generalize the calculation to $N$ equal-length requests with $T$ computed positions, $R$ reserved positions and a common prefix of length $C$. Divide by the page size $B$. Round the shared prefix **down** to $S=\lfloor C/B\rfloor$ complete pages. Round each conversation's total **up** to cover its last partial page. Charge the shared pages once.

$$
P_{\mathrm{reserved}}=S+N\left(\left\lceil\frac{T+R}{B}\right\rceil-S\right).
$$

Compare the physical allocation now with the promise at the end of generation. The pool has 4,096 MiB available.

| Eight requests | Current allocation | Including growth reserve | Fits 4 GiB at the limit? |
|---|---:|---:|---|
| No sharing | 4,112 MiB | 4,352 MiB | No |
| Shared prefix | 2,320 MiB | 2,560 MiB | Yes |

At the current length each private tail has 11 unused positions. Across eight requests that is 11 MiB of rounding. Some future tokens occupy this slack, so reserved bytes increase by only 240 MiB under sharing. With the full reserve, $\lfloor(2048-128)/144\rfloor=13$ such sequences fit. Without sharing only seven fit. These are memory ceilings. Compute, link bandwidth or an inter-token deadline can impose a lower concurrency limit.

A reservation is a promise of future slots. An engine can grant credits now and allocate pages on demand. Count reserved but unmaterialized slots once, and convert credits atomically to allocations as the sequence grows. An optimistic scheduler can overcommit by policy, but it must name the victim, replay cost and maximum stall when several sequences grow together.

## Can One More Shared Token Admit Another Request?

A 4 GiB pool holds pages of 16 positions costing 2 MiB per page. Each of eight requests has 4,101 computed positions and another 251 reserved for growth. The common prefix is now 303 positions long. Predict whether all eight fit. Then move the first difference one position later, to make 304 positions common. Why should one token matter?

<KvBudget />

::: details Check your reasoning

With 303 common positions we share 18 full pages. Each shared page replaces eight private copies with one, saving $7\times2=14$ MiB. Starting from 4,352 MiB, the server needs $4{,}352-18\times14=4{,}100$ MiB. That is 4 MiB too much.

At 304 positions the nineteenth page becomes shareable. Memory drops to 4,086 MiB, leaving 10 MiB. The eighth request fits the memory budget. We still have to check whether the engine can serve all eight on time.

:::

## Find a Reusable Prefix

Why insist on the **beginning** of the conversation? Suppose the first customer message names contract A and the second customer's names contract B. The same paragraph follows both. In later layers a token in that paragraph may already carry information from the contract name. Equal text at the end does not establish equal state.

Match ordered token IDs from the start under the same computation. A radix tree can split a stored token sequence at the first difference. A block directory can identify each page by its predecessor and its own IDs. Both preserve the history that influenced the page.

Include the effective model revision, adapters, position settings, attention policy and actual input embeddings where token IDs alone are insufficient. Two images represented by identical placeholder IDs still need distinct identities. Include tenant or authorized sharing scope before lookup. Avoid exposing a cross-tenant timing signal through a globally reusable private prompt. The [vLLM prefix design](https://docs.vllm.ai/en/v0.31.0/design/prefix_caching/) describes per-request salting. Authorization and namespace assignment remain service responsibilities.

Physical compatibility is a second test. KV dtype, quantization scales, layer order, page layout and tensor-parallel partition can differ between workers running the same model. Perform an explicit validated conversion or take a miss. For a fixed prefix, changing sampling temperature normally leaves the computed KV unchanged. A response cache has a different identity contract because it stores that draw.

## Share Immutable Pages and Fence Reclamation

When two continuations branch from a partially filled page, copying the populated prefix into separate private pages is one correct strategy. Another is to share only complete pages and recompute the incomplete tail. In either case only a unique writer can append. Publishing a page before all participating layers finish allows a reader to see a mixture of generations.

```text
lease = directory.lookup_and_pin(prefix, scope, layout)
require lease.generation == page_table.generation
tail = allocate_private_tail_or_copy(lease)
event = submit_attention(lease.pages, tail)
register_last_use(lease, tail, event)
on_request_exit:
    stop_new_submissions()
    detach_request_mapping()
    release_request_pins_after_registered_uses()
on_recycle(page):
    require no_live_pins(page) and all_uses_complete(page)
    remove_old_directory_entry_atomically(page)
    advance_generation_and_return_to_pool(page)
```

The lookup and pin must be atomic with respect to eviction. Otherwise an allocator can recycle page 17 between lookup and reference acquisition. A generation counter detects reuse of the same numeric ID. It cannot stop a launched kernel from reading memory already reassigned. Lifetime protection must cover device streams, network transfers, speculative branches and background write-back. Seal registration against cancellation while submitting work.

A page with no active readers can remain cached **and** count as reclaimable. Never add those bytes twice when computing free capacity. For a radix tree, dropping a shared ancestor can make many descendants unusable. Prefer reclaiming low-value leaves, and account for descendants before evicting an expensive common prefix.

## Restore, Recompute or Quantize

A 2,048-position prefix here is 256 MiB. At an illustrative sustained 20 GiB/s, transfer alone takes 12.5 ms. Add 4 ms of lookup and queueing plus 3 ms to install the pages. A serial restore costs 19.5 ms. If prefill on the destination would take 15 ms, a hit makes the request slower. If the alternative costs 80 ms, it may save 60.5 ms. Compare critical paths when transfer overlaps execution. Include the cost a congested link imposes on other requests.

[SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design) documents local matching, prefetch and write-back across tiers. A [2026 remote-cache study](https://arxiv.org/abs/2610.21500) examines what happens when context-parallel compute outpaces the backing tier. Measure bytes restored per second, queue delay, useful restored positions and transfers abandoned because compute won the race. A high token hit rate can coexist with poor tail latency.

KV quantization changes both capacity and logits. [KIVI](https://arxiv.org/abs/2402.02750) investigates per-channel key quantization and per-token value quantization. Key errors change scores before normalization. Value errors change the weighted sum. A 2-bit payload is one eighth of BF16 before scales, zero points, packing, residual high-precision tokens and scratch. Test long-range retrieval, rare values, decode latency and the actual bytes allocated. Include the representation revision in transfer metadata.

## Failure Modes

| Symptom | Reproduction | Fix |
|---|---|---|
| One branch changes another | Fork one position before a page boundary and append different tokens | Enforce private tails and immutable publication |
| Corruption only after cancellations | Delay a device event, cancel and apply allocation pressure | Keep the pin through completion and check generations |
| High hit rate, slower first output | Compare restore wait against matched cold prefill | Cap prefetch waits or bypass the slow tier |
| OOM despite a positive free counter | Reconcile active, reclaimable, reserved and pending-free pages | Use disjoint accounting and atomic conversion of credits |

## Decision Framework

Test a cold run, exact reuse, an adapter change, a tenant change, a fork, a cancelled transfer and a worker restart. Compare logits to full recomputation within the declared precision tolerance. Capacity-test aligned and misaligned prefixes at the output limit. Enable a sharing or offload policy only when it increases requests meeting the deadline and does not cross a data boundary.

## Key Takeaways

1. Share only pages whose inputs, model state and access permissions match. Round private tails up and account for future growth.
2. Cancellation stops new work. The last reader determines when memory can be reused.
3. A remote hit can cost more than recomputing the prompt. [Compare correct answers delivered on time](06-inference-performance.md) before choosing the faster path.

## References

PagedAttention covers allocation. The prefix and tiering documents explain when a stored page can actually be reused.

- [Kwon et al., PagedAttention](https://arxiv.org/abs/2309.06180)

- [Zheng et al., SGLang](https://arxiv.org/abs/2312.07104)

- [Liu et al., KIVI](https://arxiv.org/abs/2402.02750)

- [vLLM 0.31.0, Automatic Prefix Caching](https://docs.vllm.ai/en/v0.31.0/design/prefix_caching/)

- [SGLang, HiCache System Design](https://docs.sglang.io/docs/advanced_features/hicache_design)

- [When the KV Cache Is Slower Than the GPU](https://arxiv.org/abs/2610.21500)

---

## Related Chapters

- [Modern Attention Mechanisms](../23-llm-architecture/04-modern-attention.md): which head and latent dimensions belong in a payload estimate
- [Anatomy of an Inference Request](01-inference-request.md): why a fully matching prompt can still require prefill
- [Inference Engine Architecture](04-inference-engines.md): where page reservations meet the runtime scheduler
- [Agent Inference](../17-llm-systems/12-agent-inference.md): how reuse competes with queue time across agent turns
- [Quantization for Inference](07-model-quantization.md): how scale groups and residual regions change the page budget
- [Distributed Inference and KV Transfer](08-distributed-inference.md): how to prevent a delayed transfer from writing to a recycled page

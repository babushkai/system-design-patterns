# Anatomy of an Inference Request

## TL;DR

The team halves the time the model spends reading your prompt. You press Send and the first word arrives **six milliseconds later** than before. Where did the improvement go?

Separate two waits. Before the first word, your request may sit in a queue while the server collects a batch. It then processes the prompt, a step called **prefill**, and picks the first output token. After that, **decode** feeds generated tokens back into the model to predict the next ones. A change that speeds up one stage can lengthen either wait.

**Reading Part 25.** Trace one request here, [size the KV cache](02-kv-cache.md), then [decide whether to ship a faster engine](06-inference-performance.md).

**Go deeper.** Follow time on the GPU into [attention kernels](03-gpu-kernels.md) and [quantization](07-model-quantization.md), queue time into [scheduling](04-inference-engines.md), and pauses between tokens into [speculation](05-advanced-decoding.md) or [worker handoffs](08-distributed-inference.md).

## A Request Has Several Clocks

The model works in **tokens**, pieces of text that can be as short as part of a word. In this illustrative trace the first token is also the first text the user can see. Every interval finishes before the next begins. The new server waits longer for a larger batch and then processes it more efficiently.

| Stage | Original | New |
|---|---:|---:|
| Send, validate and tokenize | 12 ms | 12 ms |
| Wait for a batch | 32 ms | 62 ms |
| Process the prompt | 48 ms | 24 ms |
| Select the token and deliver visible text | 8 ms | 8 ms |
| **Time to first visible output** | **100 ms** | **106 ms** |

Saving 24 ms cost 30 ms in the queue. With a 500 ms deadline, the new version has 394 ms left to finish the response. The queue already spent part of the customer's budget.

Pass that original deadline through the gateway and engine. The gateway checks the policy, resolves the model and adapter, renders messages and counts tokens. The engine decides whether cache space, remaining time and the requested output length allow the request to start. Resetting the timeout at each hop could keep a GPU busy after the client leaves.

```mermaid
flowchart TD
    G["Render and tokenize"] --> Q["Queue and reserve"]
    Q --> P["Prefill uncached positions"]
    P --> S["Sample next token"]
    S --> T{"Stop or cancel?"}
    T -->|Continue| D["Feed sampled token"]
    D --> S
    T -->|Finish| F["Flush and release"]
```

Instrument submission, admission, first scheduled work, last prompt position ready, first sampled token, first nonempty output at the client and final delivery. A role-only frame or HTTP headers can arrive before useful output. A token can be invisible because its bytes complete a character only after the next token. Expose both engine and user-visible first-output metrics.

The first row above combines 7 ms of request transport and 5 ms of validation and tokenization. The last stage combines 2 ms of sampling and 6 ms of delivery. In a real trace, add only nonoverlapping intervals on the path the client waited for. Use monotonic clocks for local intervals and account for clock uncertainty across hosts.

## Prefill Computes a Causal Prefix

Suppose the prompt contains three tokens A, B and C. The model has all three up front, but it must predict what follows each position using only the text so far. A can read only A. B can read A and B. C can read all three. A **causal mask** enforces these rules even when the GPU processes all three rows together.

An **attention head** compares a question about the current position (a query) with a key at each allowed position. The scores determine how much of each position's value to mix into the result. For A, B and C that takes $1+2+3=6$ comparisons per head. For $P$ tokens it takes $P(P+1)/2$ in a dense layer. Rows within one layer can run in parallel. The next layer must wait for the results it needs.

The **key–value (KV) cache** saves those keys and values for future queries. In our example model each prompt position adds 128 KiB across layers. Processing 2,048 tokens from scratch writes 256 MiB to the cache.

The last row of the final layer gives us enough information to choose the first output token. The output projection turns that row into one score, or **logit**, for each possible next token. A client that also asks how likely each prompt token was may need this projection at many more positions. Budget for that work separately.

### A prefix hit still leaves work

Suppose 1,536 positions in the prompt are available in a compatible cache. The engine projects 512 new positions. Each new query must still attend to the prefix. For full causal attention with $C$ cached positions and $U$ new positions, the number of allowed query-key pairs per head in this step is

$$
N_{\mathrm{pairs}}=UC+\frac{U(U+1)}2.
$$

Here the result is 917,760 pairs, versus 2,098,176 for a cold prompt. A 75% position hit eliminates about 56% of the attention pairs. The position-wise projection saving is closer to 75%. Neither ratio predicts the latency without a kernel and memory model.

If **all** tokens hit, KV alone may lack the final logits. A runtime can retain compatible final hidden state, recompute the last position, or recompute a larger suffix to honor block alignment. In a full-block-only design with 16-token pages and a 2,048-token exact hit, limiting reusable positions to at most 2,047 and rounding down yields 2,032. A request can report a perfect text match and still run 16 positions. Measure reused **computed positions** separately from matched text.

## Chunking Changes Who Waits

Divide a 2,048-token cold prompt into four chunks of 512. The allowed pairs per head in successive chunks are 131,328, 393,472, 655,616 and 917,760. Their sum recovers the full triangle. Equal token counts give increasingly expensive chunks as the visible prefix grows. A scheduler calibrated on the first chunk alone can violate decode deadlines near the end.

Assume a scheduler permits 512 input positions per iteration and reserves one for each of 64 active decode sequences. At most 448 positions remain for new prefill, enough to finish the prompt in five iterations if no reservations change. Decode-first protects streaming gaps but can starve new prompts at saturation. Reserve an explicit share or increase priority with waiting time, and reject work that cannot meet the deadline even with that share.

```text
remaining_input = prompt_ids[reused_positions:]
while remaining_input:
    require lease_is_live(request)
    chunk = reserve_chunk(remaining_input, scheduler_budget)
    logits = forward(chunk, start=computed_positions, pages=page_table)
    computed_positions += length(chunk)
    remaining_input = remaining_input[length(chunk):]
while output_budget > 0 and lease_is_live(request):
    token = sample(logits.last, sampler_state)
    output_budget -= 1
    if terminal(token): break
    append_to_bounded_stream(token)
    if output_budget == 0: break
    logits = forward([token], start=computed_positions, pages=page_table)
    computed_positions += 1
```

This sketch assumes a nonempty prompt, at least one uncached position, positive granted chunks and capacity reserved before writes. An engine must yield when no work fits and release state on every exit. Stop strings that span tokens require a buffered detokenizer. The loop omits that buffer to expose the position arithmetic.

## Can a Cache Hit Miss the First Deadline?

The engine has 512 positions per iteration. A prompt matches 1,536 of its 2,048 positions in reusable pages. The first iteration must also serve 64 ongoing replies, each needing one position. The new request has time for only one iteration. Can you promise its first token without delaying an existing reply?

<PrefillExample />

::: details Check your reasoning

It needs 512 new positions but only $512-64=448$ are free. Another 64 remain after the first iteration. The request needs a second turn, even though 75% of its prompt was cached.

An idle worker with the same prefix could fit all 512 positions. Check that it has the same state and can deliver on time before routing there. Sending the request to a cold worker would bring back the full 2,048 positions.

:::

## Decode Advances One Dependency at a Time

A 2,048-token prompt produces four visible tokens and stops at its output limit. Cover the last column of the table and predict how many times the model has to process a generated token. Assume ordinary one-token sampling, with no speculative work.

| Operation | Positions already computed after the operation | Token newly sampled |
|---|---:|---|
| Prefill prompt and sample | 2,048 | $y_1$ |
| Process $y_1$ and sample | 2,049 | $y_2$ |
| Process $y_2$ and sample | 2,050 | $y_3$ |
| Process $y_3$ and sample | 2,051 | $y_4$ |

A later conversation turn that reuses this state must still process $y_4$ and any template delimiters. Assuming that all delivered tokens already have KV produces a missing-token bug. Conversely, a worker can compute a token whose output remains buffered when a client disconnects. The serialized conversation accepted by the application is authoritative.

Within a decode step, many independent requests can share a weight read. Each brings its own historical KV. Short requests can be limited by launch and weight traffic, while long requests spend more bandwidth reading prior positions. Replacing a finished request with a new one at an iteration boundary is continuous batching. Preserve each sequence's logical positions, random stream and stop state through compaction.

## Streaming, Cancellation and Retry

Give each generation attempt an ID and tag output chunks with a monotonic sequence. A reconnect may resume from retained, acknowledged progress if that protocol exists. Re-running generation can choose a different continuation after a change in batching, model revision or randomness. Avoid concatenating a newly sampled suffix onto an earlier partial answer without validating the prefix.

Separate stopping dispatch from reclaiming storage. Mark the request cancelled, prevent further iteration admission and suppress later output. Wait for in-flight device work, transfers and shared references before recycling pages. Bound the delivery buffer. A slow reader that retains a GPU sequence indefinitely can exhaust capacity even when compute is idle. Instrument cancellation-to-reclamation time and live bytes held by disconnected clients.

## Failure Modes

| Symptom | Compare | Action |
|---|---|---|
| Engine first token fast, client output late | Frame content, byte buffering and proxy flush times | Flush useful frames and fix buffering policy |
| Warm prompts diverge only at joins | Exact token IDs and count of computed positions | Reprocess the last uncomputed token and delimiters |
| Long gaps during large prompts | Chunk history length and iteration duration | Bound work by predicted time and reserve decode capacity |
| Free pages fall after disconnects | Live reservations versus outstanding device events | Finish cancellation through the allocator and transport |

## Decision Framework

Trace one cold request, its warm repeat, a cancellation at each stage and a mixed batch. Reconcile computed positions, sampled outputs, emitted bytes and released pages before tuning. If the time is in queueing, revisit admission and placement. If it is in prefill, inspect actual reused positions and attention pairs. If it is between outputs, separate scheduler waits from model execution and client backpressure.

## Key Takeaways

1. Time the first visible output from submission. Add only work that kept the client waiting.
2. Four sampled tokens can require just three decode passes. Record what the engine computed separately from what it sent.
3. Compare uncached positions with the space left in the next iteration. Then [check whether the KV cache can hold every promised reply](02-kv-cache.md).

## References

Compare the scheduling papers with the cache manager’s treatment of the final prompt token.

- [Agrawal et al., Sarathi-Serve](https://arxiv.org/abs/2403.02310)

- [Kwon et al., PagedAttention](https://arxiv.org/abs/2309.06180)

- [vLLM 0.33.0, KV Cache Manager](https://docs.vllm.ai/en/v0.33.0/api/vllm/v1/core/kv_cache_manager/)

- [vLLM 0.36.0, Architecture Overview](https://docs.vllm.ai/en/v0.36.0/design/arch_overview/)

---

## Related Chapters

- [Transformer Internals](../23-llm-architecture/02-transformer-internals.md): how the last position becomes a distribution over the vocabulary
- [KV Cache Internals](02-kv-cache.md): when a computed position is safe to reuse or free
- [Inference Engine Architecture](04-inference-engines.md): how an engine schedules competing prompts and outputs
- [Inference Performance Engineering](06-inference-performance.md): how to attribute an observed gap to the correct stage
- [Distributed Inference and KV Transfer](08-distributed-inference.md): how a handoff moves delay into the gap after the first token

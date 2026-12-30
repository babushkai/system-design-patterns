# Anatomy of an Inference Request

## TL;DR

A 2,048-token prompt returns four tokens. How many times does the server process a generated token? In ordinary autoregressive decoding with no speculation, three times. The final prompt position produces the distribution for the first output. The last sampled token may be delivered without ever entering the model.

Keep separate counts of tokens accepted as input, positions whose state has been computed, outputs sampled and bytes acknowledged by the client. A cancellation, cache hit or delayed flush can place these counters at different points. A single tokens-per-second metric cannot reconstruct the request.

## A Request Has Several Clocks

Suppose a client lease expires 500 ms after submission. A regional gateway validates the model and policy, resolves an adapter, renders messages and tokenizes. The engine admits work based on actual positions, cache availability, deadline and a bound on output growth. Queue time uses the same deadline as computation. Starting a fresh timeout at each hop can keep a worker busy after the client has gone.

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

For a serial illustrative path, allow 7 ms for request transport, 5 for validation and tokenization, 32 in the queue, 48 for prefill, 2 for sampling and 6 for first-byte delivery. Client time to first useful output is 100 ms. Halving prefill saves 24 ms if nothing else moves. If waiting for a larger batch adds 30 ms, the faster kernel makes the client wait six milliseconds longer. In a real trace add only nonoverlapping spans along the critical path. Use monotonic clocks for local intervals and account for clock uncertainty across hosts.

## Prefill Computes a Causal Prefix

For prompt IDs $x_0,\ldots,x_{P-1}$, the server knows all input IDs before scheduling. Projections within a layer can therefore process many rows together. The causal mask still limits each query to its past and itself. Layer $l+1$ depends on layer $l$. A prompt processed in parallel does not grant earlier positions access to future text.

At each layer store the keys and values needed for future queries. In the example model each prompt position adds 128 KiB across layers. A cold 2,048-token prompt writes 256 MiB of logical state. The final prompt hidden state passes through the vocabulary head to give logits for $x_P$. A request for prompt log probabilities may require the head at many more positions and can invalidate a capacity estimate based on last-position scoring.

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

<PrefillExample />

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

## Decode Advances One Dependency at a Time

For four visible nonterminal outputs with a four-token cap, follow a single request.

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

1. The first sampled token ordinarily comes from the last prompt position. The final output need not be cached.
2. A prefix hit saves projections and part of attention. New queries still read the prefix.
3. Client progress, device progress and reclamation have different completion events.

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

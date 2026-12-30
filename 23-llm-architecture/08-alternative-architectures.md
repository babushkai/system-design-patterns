# State Space and Diffusion Language Models

## TL;DR

Two independent choices shape a language model's runtime. How does a layer carry information across a sequence? In what order does generation commit new tokens? A recurrent layer can predict one next token at a time. A diffusion model can use attention. A hybrid can summarize finalized blocks with a recurrence while revising several positions in the next block.

Before building a cache, identify the earliest input change that invalidates each stored tensor. Before promising streaming, identify the earliest point at which the model will never revise what the user sees.

## Carry a Summary Through Time

In a simplified selective state space layer, token $x_t$ determines coefficients for a transition on a state $h_t$. Using a diagonal transition written as a vector,

$$
h_t=a_t\odot h_{t-1}+b_t,\qquad
y_t=C_t h_t+D x_t.
$$

Here $b_t$ already includes the projected input. A channel with $a_t$ near one can retain a previous value. A small coefficient can erase it quickly. With no further writes and constant $a=0.99$, a unit signal falls to about 0.366 after 100 steps and 0.000043 after 1,000. Content-dependent coefficients allow different retention along different paths. The number of representable state entries still stays finite.

In Mamba, input-dependent selection, a local convolution and gating participate in the block. The transition can come from discretizing continuous dynamics with an input-dependent step. For a stable scalar rate $A<0$ and positive interval $\Delta_t$, the multiplier is $\exp(\Delta_t A)$. The sign constraint controls this multiplier. Other paths, residuals and finite precision still affect stability.

Attention can revisit an individual stored key. A recurrent readout accesses a summary in which many writes may interfere. Test exact copying, repeated entities with revisions and several simultaneous constraints at the same context length. A model that remembers the topic of an hour-long meeting may still confuse the initial and final dates.

## Parallelize a Recurrence Without Reordering It

Represent a transition as an affine pair $f=(a,b)$ acting on an incoming state. Applying $f_1$ first and $f_2$ second gives

$$
f_2\circ f_1=(a_2\odot a_1,\ a_2\odot b_1+b_2).
$$

Composition is associative. A parallel prefix scan can therefore combine neighboring intervals in a tree while preserving their order. With scalar pairs $(0.5,2)$ and $(0.25,1)$, the combined pair is $(0.125,1.5)$. Reversing them gives $(0.125,2.5)$. Equality of the multiplier conceals an error in the accumulated input.

```mermaid
flowchart TD
    A["Tokens 1 and 2"] --> C["Left transition"]
    B["Tokens 3 and 4"] --> D["Right transition"]
    C --> E["Compose in sequence order"]
    D --> E
    E --> F["State after token 4"]
```

Training sees a complete input and can compute coefficients for a layer before the scan. Autoregressive generation still waits for the next sampled input. Mamba-2's state space duality provides a way to express structured sequence mixing with operations that use dense matrix hardware within chunks and carry state between chunks. Benchmark chunk size against temporary storage, kernel occupancy and numerical differences from a sequential reference. Associativity in real arithmetic does not guarantee bitwise identity.

## Account for the State You Actually Keep

Suppose a layer stores 4,096 channels with 64 state values per channel in FP32, plus three past BF16 inputs per channel for a local convolution. Each live sequence needs

$$
4{,}096(64\cdot4+3\cdot2)=1{,}073{,}152\ \text{bytes per layer}.
$$

That is 1 MiB plus 24 KiB. A grouped-query attention layer with eight KV heads of width 128 in BF16 uses 4 KiB per position. The payloads tie at 262 positions. The recurrent layer is larger for shorter histories in this example. Real layouts may include additional channels, grouping, rounding and distinct state types.

A hybrid with 24 such recurrent layers and eight full attention layers at 8,192 positions needs about 24.56 MiB of recurrent state and 256 MiB of attention history per sequence. Doubling length doubles the second term. A single full attention layer can change the asymptotic memory bound of a whole model.

A fixed live state also complicates branching. If two candidate completions diverge at position 6,000, a snapshot at 8,192 cannot generally be inverted to reconstruct the earlier state. Keep a snapshot at a shared boundary or replay from an earlier one. At a 512-position checkpoint interval, 16 full recurrent snapshots of the example hybrid cost 393 MiB. Count shared and private snapshots separately. Test rejection of a speculative suffix against a clean replay through the accepted token.

## Learn to Recover Masked Tokens

In a simple absorbing-mask diffusion process, sample a noise level $t$ uniformly in $(0,1]$ and independently replace each clean token with a mask with probability $t$. Write $z_t$ for the result. One form of the masked objective with a linear schedule, up to normalization, is

$$
\mathbb E_{x,t,z_t}\left[
-\frac{1}{t}\sum_{i:z_{t,i}=\mathrm{MASK}}
\log p_\theta(x_i\mid z_t)
\right].
$$

For a fixed $t$, the expected number of masked positions in a length-$n$ sequence is $nt$. Weighting by $1/t$ compensates for that count. At very low noise most short examples have no masked positions and the occasional masked example has a large weight. Track the loss estimator and the number of predictions by noise bucket. Replacing the sum by a per-example masked mean without deriving the resulting weights changes the training signal.

At inference, begin with a prompt and a masked response span. A denoiser predicts distributions at several positions in one pass. A schedule decides which proposals to retain or revisit. Low-confidence remasking is one heuristic. Two independently likely fragments can be inconsistent together, such as a function name and a later call. Test joint constraints and vary the number of rounds at fixed output length. The resulting quality and sampling distribution depend on the schedule.

## Find the Cache Boundary

With unrestricted bidirectional mixing, a change to the last position can change the first position's hidden state, and therefore its keys and values in later layers. Sharing the same prompt tokens across requests is insufficient to justify reuse. A block-causal model can prevent earlier blocks from reading later ones while allowing bidirectional updates inside a block. This provides a natural boundary when the training mask, inference mask and state update agree.

```text
history = encode_finalized_prefix(prompt)
for block in requested_blocks:
    work = initial_masks(block)
    for noise_level in schedule:
        proposals = denoise(history, work, noise_level)
        work = update_candidates(work, proposals, noise_level)
    require(complete(work))
    history = advance_from_final_tokens(history, work)
    emit_committed_block(work)
```

The last denoiser pass may have read masks at positions just filled. Its intermediate state can differ from a pass over the finalized block. Include the required finalization pass in timing and compare every reusable tensor with a reference. Recent work on block diffusion with recurrent summaries explores exact reuse under a matching objective. Approximations that freeze bidirectional prefix features need a separate quality test.

## Compare Work and Visible Latency

For 128 output tokens, consider four blocks of 32 with eight dense denoising rounds each. That is 32 serial denoiser calls processing 1,024 block positions, before finalization. At a hypothetical 2 ms per round plus 1 ms to finalize each block, the first committed block arrives at 17 ms and the last at 68 ms after prompt preparation. A causal decoder delivering one token per millisecond starts earlier and finishes at 128 ms under the same simplified clock.

The comparison reverses if rounds cost 5 ms, or if the response ends after a few tokens. Measure actual end-of-sequence handling, padding, minimum output allocation, revisions and synchronization. A progress display may show tentative text. A tool executor must consume a complete validated action only after commitment.

## Failure Modes

| Symptom | Probe | Remedy |
|---|---|---|
| A packed example inherits the previous answer | Compare a fresh start with a boundary inside a scan chunk | Reset both the convolution history and the recurrent state |
| A rejected branch changes the next logit | Recompute from the last shared boundary | Restore a snapshot including every layer type |
| Cached diffusion differs only after round one | Change a late mask and inspect early hidden states | Restrict exact reuse to invariant regions |
| Completion improves while streaming feels slower | Measure first irreversible output and gaps between blocks | Tune block size or keep a causal path for short replies |

## Decision Framework

Select the sequence mixer using the history the task must preserve, the branching pattern and the maximum live state. Select the generation order using the user's tolerance for revision and the hardware's measured cost per round. Compare with a causal baseline on identical prompts and scoring rules, including failed completions. A bounded cache and fewer serial passes are separate hypotheses to test.

## Key Takeaways

1. A recurrent state has a fixed shape but can be expensive to snapshot or branch.
2. A mask determines which previous computations remain valid when a token changes.
3. Count finalized output, all denoising rounds and the first irreversible response.

## References

The state space papers explain the scan. The diffusion studies specify which positions may change and when a cache becomes valid.

- [Gu and Dao, Mamba](https://arxiv.org/abs/2312.00752)

- [Dao and Gu, Transformers Are SSMs](https://arxiv.org/abs/2405.21060)

- [Sahoo et al., Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524)

- [Nie et al., Large Language Diffusion Models](https://arxiv.org/abs/2502.09992)

- [Arriola et al., Block Diffusion](https://arxiv.org/abs/2503.09573)

- [Singh et al., Fixed State, Long Reach](https://arxiv.org/abs/2609.11998)

- [Go et al., Enabling KV Caching of Shared Prefix for Diffusion Language Models](https://arxiv.org/abs/2606.07571)

---

## Related Chapters

- [Modern Attention Mechanisms](04-modern-attention.md): how a linear attention layer carries matrix state
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): why a reusable prefix depends on the computational graph
- [Advanced Decoding](../25-inference-runtime/05-advanced-decoding.md): how a causal verifier can commit several tokens at once
- [Inference Performance Engineering](../25-inference-runtime/06-inference-performance.md): how to time the first stable output and completion independently

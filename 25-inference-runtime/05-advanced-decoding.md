# Advanced Decoding

## TL;DR

A small model guesses the next four tokens while a larger model prepares to check them. In one round the first two guesses pass, the third fails and the fourth looks plausible. Can the service send the fourth? No. It was guessed after a word the user will never see.

This is **speculative decoding**. A cheap draft can save expensive model passes, provided the engine knows which guesses to keep and how to replace a rejected token. First test whether the probabilities match those of the original service. Then measure how much time the service spends per token it actually delivers.

## Define the Target After All Transforms

For a service that always picks the highest-scoring token, compare the draft with that choice at each step. For a service that samples, different replies to the same question are expected. The test is whether each possible continuation appears with the right probability after the same accepted text.

That probability includes the rules the service applies to the model's scores. A grammar may forbid a word, a temperature setting may concentrate probability on a few words, and a cutoff may remove rare choices. Write down their order before implementing the checker.

Start from target logits $z$. A sampling policy may apply repetition penalties, restrictions from a grammar, temperature, top-$k$ and nucleus filtering. At positive temperature $\tau$ and on a final allowed set $A$, a simple rule is

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_{j\in A}\exp(z_j/\tau)},\qquad i\in A,
$$

with zero elsewhere. Here $z$ already includes any additive changes. Top-$p$ selects a minimal high-probability prefix of the sorted distribution reaching a cumulative mass. Specify when it is computed. With probabilities $(0.6,0.3,0.1)$, a threshold of 0.8 keeps the first two. If a grammar forbids the first token, filtering before the grammar leaves only the second. Masking and renormalizing first gives $(0.75,0.25)$ and keeps both. The policies differ.

A temperature of zero needs an explicit greedy path. Beam search maintains multiple cumulative sequence scores and prunes alternatives, often with a length rule. It solves a search problem and does not provide independent samples. Keep it separate from a sampler when reporting pass rates or diversity.

## Why the Rejection Distribution Matters

Imagine 100 independent draws after the same prefix. The target calls for 50 A's, 30 B's and 20 C's on average. The draft tends to supply 70 A's, 20 B's and 10 C's. We can keep all the B's and C's and about 50 of the A's. We still owe the output ten B's and ten C's. The 20 rejected guesses give us exactly that opportunity.

This accounting explains both halves of the rule. Keep a proposal in proportion to how much of it we need. On rejection, draw only from the **shortfall**. The counts describe averages over many draws. Each individual choice still uses randomness.

For the same committed prefix let $q$ be the distribution that **actually proposed** token $x$, and $p$ the desired target. Accept a sampled proposal with probability $\min(1,p_x/q_x)$. A sampled token has $q_x>0$. On rejection, sample a replacement from the normalized positive residual

$$
r_i=\frac{(p_i-q_i)_+}{\sum_j(p_j-q_j)_+}.
$$

The probability mass accepted at $i$ is $q_i\min(1,p_i/q_i)=\min(p_i,q_i)$ for supported proposals, and zero otherwise. The total rejection probability is $1-\sum_i\min(p_i,q_i)$, equal to $\sum_i(p_i-q_i)_+$ because both distributions sum to one. The replacement therefore adds exactly the missing mass. If the two distributions are identical, rejection never occurs and no residual is needed.

| Token | Target $p$ | Draft $q$ | Accepted mass | Missing mass |
|---|---:|---:|---:|---:|
| A | 0.5 | 0.7 | 0.5 | 0 |
| B | 0.3 | 0.2 | 0.2 | 0.1 |
| C | 0.2 | 0.1 | 0.1 | 0.1 |

The rejection probability is 0.2. The replacement is equally likely to be B or C. Resampling directly from $p$ on rejection would give $(0.60,0.26,0.14)$ overall. Greedy equality tests would miss this bias. This derivation assumes a common token space. A drafter with different tokenization needs an alignment and proposal-probability scheme with its own correctness argument.

### Exhaust a tiny vocabulary

Use exact rational arithmetic to test the marginal distribution without sampling noise. The second fixture includes tokens with zero probability under one of the policies. A token outside the proposal support can still appear in the correction.

```python
from fractions import Fraction

def law(target, draft, correct=True):
    assert len(target) == len(draft)
    p = [Fraction(x, sum(target)) for x in target]
    q = [Fraction(x, sum(draft)) for x in draft]
    kept = [min(x, y) for x, y in zip(p, q)]
    rejected = 1 - sum(kept)
    if rejected == 0:
        return kept
    missing = [max(x-y, 0) for x, y in zip(p, q)]
    residual = [x / rejected for x in missing] if correct else p
    return [x + rejected*r for x, r in zip(kept, residual)]

for p, q in [([5, 3, 2], [7, 2, 1]),
             ([0, 3, 7], [5, 5, 0]),
             ([5, 5, 0], [5, 5, 0])]:
    assert law(p, q) == [Fraction(x, sum(p)) for x in p]

wrong = law([5, 3, 2], [7, 2, 1], correct=False)
print([float(x) for x in wrong])
```

The last line deliberately runs the biased rule and prints `[0.6, 0.26, 0.14]`. For an implementation test, collect raw outcomes conditioned on a fixed prefix, including all rejections. Compare frequencies against the target distribution, then extend the fixture to two steps with different conditional probabilities after each first token.

## Verify a Chain in One Target Pass

The draft predicts $k$ tokens one at a time. Once they are available, the target can check them in parallel using the same causal mask as prompt processing. The score for the first guess comes from the **preceding** position. Include the pending last committed token in the input or reuse its logits.

In the opening example, keep the first two guesses and emit a replacement for the third. Discard the fourth and its temporary state. If all four had passed, the scores after the fourth would let us sample a fifth, or **bonus**, token without another target pass, provided the output budget allows it.

```mermaid
flowchart TD
    D["Propose a chain"] --> V["Score with target"]
    V --> A{"Accept next proposal?"}
    A -->|No| R["Sample residual and trim"]
    A -->|Yes| C{"End of chain?"}
    C -->|No| A
    C -->|Yes| B["Sample bonus token"]
    R --> P["Publish committed prefix"]
    B --> P
```

```text
draft_ids, q = draft_chain(prefix, k)
p, tentative = target_conditionals(prefix, draft_ids)
for i, token in enumerate(draft_ids):
    if uniform() > min(1, p[i][token] / q[i][token]):
        replacement = sample(normalize(positive_part(p[i] - q[i])))
        trim_tentative_state_to_accepted_prefix(tentative, i)
        return draft_ids[:i] + [replacement]
    if ends_generation(token) or reaches_limit(i + 1):
        trim_tentative_state_to_accepted_prefix(tentative, i + 1)
        return draft_ids[:i + 1]
commit_tentative_state(tentative)
return draft_ids + [sample(p[k])]
```

Assume $k$ is no larger than the remaining output allowance and terminate the round if no budget remains. Use a uniform variate strictly inside the unit interval. In floating point, compute residuals and normalization in adequate precision. Instrument near-zero residual mass on a rejection, which can indicate mismatched probabilities or cancellation error. A replacement or bonus may be committed to the text before its own KV exists.

For greedy decoding compare each draft token with the target argmax at the same prefix. Emit the target argmax on the first mismatch. For stochastic decoding, each accepted token establishes the next prefix for the proof above. The first rejection invalidates the target distributions for every deeper token on that branch. Only verified tokens may enter the public stream or a reusable prefix.

## Different Ways to Propose Work

| Proposal | Where it saves work | What can erase the gain |
|---|---|---|
| Prompt lookup or n-gram continuation | Repeated code and copied passages need no neural draft pass | Novel text, index cost and frequent mismatches |
| Smaller autoregressive model | Cheaper serial token prediction | Separate weights, KV pool and synchronization |
| Medusa or multi-token prediction heads | Several future positions from shared features | Dependent errors, head training and verification width |
| EAGLE family | Reuse target features to condition a trained drafter | Feature transfer, extra activations and tree overhead |
| Block diffusion drafts | Propose several positions in parallel | Joint proposal semantics and weak later positions |

Multi-token prediction (MTP) can be a training objective that supervises several future offsets. It does not by itself make those tokens safe to emit. [EAGLE-2](https://arxiv.org/abs/2406.16858) explores a dynamic draft tree. [EAGLE-3](https://arxiv.org/abs/2503.01840) moves to direct token prediction with features from multiple levels. [DDTree](https://arxiv.org/abs/2604.12989) builds a tree from a block diffusion drafter. [DraftBridge](https://arxiv.org/abs/2612.23924) combines neural candidates with context reuse under a verification budget.

A tree mask must let a node see its ancestors and committed prefix, excluding siblings. Two siblings can share a logical position while occupying different scratch slots. Commit one path and release the others after device completion. The single-chain rejection proof does not automatically cover a tree assembled by top-score selection. For exact sampling, verify the method's joint proposal and correction semantics. For exact greedy output, follow only the target's deterministic path. Record approximate acceptance rules as a different generation policy.

## Structured Output Is Part of the State

A grammar engine maintains a parser state and maps it to allowed token IDs. A token can span several characters and grammar transitions. A prefix of a UTF-8 character may need to wait for another token. A mask over first characters alone can admit invalid suffixes or reject valid completions. [XGrammar](https://arxiv.org/abs/2411.15100) separates decisions that can be precomputed from those requiring parser state at runtime.

Branch the parser with each speculative path. On rejection restore the parser, repetition counters, logical positions and any recurrent state to the accepted prefix, then consume the replacement once. Do not rewind acceptance randomness in a way that repeats a rejected draw. Give each sequence independent random streams or a documented counter allocation. A seeded speculative run can consume a different sequence of random draws from ordinary sampling while preserving its distribution.

Test an empty allowed set, a stop string spanning two tokens, a required closing delimiter near the length limit and a cancellation during parser rollback. A syntactically valid object can still contain an unauthorized operation or a nonexistent account. Validate semantics and authorization before any tool executes.

## Decide How Far to Draft

A round always produces at least one token under the assumptions below. The first guess has to pass to earn a second output. The first *two* have to pass to earn a third. If each succeeds with conditional probability 0.8, the chance of reaching that third output is $0.8^2=0.64$. Adding the chances of reaching each output position gives the expected length.

For a chain of $k$ proposals, let $a_i$ be the probability that proposal $i$ is accepted conditional on all earlier ones being accepted. With no early stop and room for the bonus,

$$
\mathbb E[\text{emitted per round}]=1+\sum_{i=1}^{k}\prod_{j=1}^{i}a_j.
$$

With four proposals and constant conditional acceptance 0.8, the expected output is 3.3616 tokens. Suppose drafting costs 2 ms, target verification 8 ms and scheduling plus rollback 1 ms. The illustrative rate is 3.27 ms per emitted token versus 6 ms ordinary decode, about 1.83 times faster for this isolated request. At 0.3 acceptance the same round yields 1.4251 tokens and costs 7.72 ms each. Disable or shorten the draft there.

Increasing depth from $k$ to $k+1$ buys an expected $\prod_{j=1}^{k+1}a_j$ extra tokens under this model. Compare the extra time to their value at the current rate. Include proposal memory, unused verification rows, bursty streaming and other requests delayed by the larger batch. Optimize by workload and load level, with a fallback under queue pressure.

## Failure Modes

| Observation | Test | Action |
|---|---|---|
| Correct greedy output, shifted sampled frequencies | Compare exact probabilities on tiny vocabularies and many independent draws | Repair transforms, proposal probabilities or residual sampling |
| Invalid structure after rollback | Reject at every grammar transition and compare parser stacks | Restore the entire accepted state before replacement |
| High acceptance, worse fleet latency | Measure emitted tokens per target row and queue delay | Reduce depth or disable speculation for saturated batches |
| Output after the terminal token | Place a stop at each candidate and bonus position | Enforce the budget and stop rule before publishing each token |

## Decision Framework

Require greedy prefix equivalence, distribution checks for sampled output and reference-state comparisons after every rejection depth. Benchmark by prompt family, concurrency, completion length and grammar complexity. Promote only where cost per successful response and the user-visible timing distribution both meet the service contract. Training a better drafter is worthwhile when verification has spare capacity and the avoided target passes pay for it.

## Should the Draft Grow From Two Tokens to Three?

There is room for a bonus and no early stop. Two proposals, each accepted with conditional probability 0.8, take 8 ms for a full round. A third would add 1 ms and has a conditional acceptance probability of 0.2. Should you add it?

::: details Check your reasoning

Two proposals yield $1+0.8+0.64=2.44$ tokens on average, or about 3.28 ms per token. The third adds only $0.8\times0.8\times0.2=0.128$ expected tokens. The longer round costs $9/2.568\approx3.50$ ms per token.

Keep two for this workload. Recheck on other prompt families and under load. A longer verification pass can delay unrelated requests even if it wins on an isolated one.

:::

## Key Takeaways

1. Correct stochastic speculation restores missing probability mass on rejection.
2. A verified path owns parser, cache and sampler state. Unverified branches own only temporary resources.
3. Conditional acceptance by depth and total round duration predict value better than a headline acceptance rate.

## References

The two speculative sampling papers establish the correction rule. Compare each later proposal method against its assumptions.

- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)

- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)

- [Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)

- [Cai et al., Medusa](https://arxiv.org/abs/2401.10774)

- [Gloeckle et al., Better and Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737)

- [Li et al., EAGLE](https://arxiv.org/abs/2401.15077)

- [Li et al., EAGLE-2](https://arxiv.org/abs/2406.16858)

- [Li et al., EAGLE-3](https://arxiv.org/abs/2503.01840)

- [Ringel et al., DDTree](https://arxiv.org/abs/2604.12989)

- [Lee et al., DraftBridge](https://arxiv.org/abs/2612.23924)

- [Dong et al., XGrammar](https://arxiv.org/abs/2411.15100)

---

## Related Chapters

- [Preference Optimization and Reinforcement Learning](../24-llm-training/05-preference-optimization-rl.md): which transformed behavior probabilities must accompany training data
- [Anatomy of an Inference Request](01-inference-request.md): why sampled and computed positions can differ by one
- [KV Cache Internals](02-kv-cache.md): how speculative branches pin and release private pages
- [Inference Performance Engineering](06-inference-performance.md): how to detect when local acceleration hurts fleet goodput
- [State Space and Diffusion Language Models](../23-llm-architecture/08-alternative-architectures.md): what changes when a model revises an entire output block

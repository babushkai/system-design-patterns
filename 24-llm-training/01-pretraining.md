# Pretraining at Scale

## TL;DR

Before booking a training cluster, specify the model you can afford to serve, the quality threshold it must cross and the data you have permission to use. Two runs can consume the same training compute and leave very different recurring inference costs. A smaller model trained longer can be a rational choice for a high-volume service.

The deliverable of pretraining is a reproducible sequence of model states and measured learning curves. A final checkpoint without the data order, optimizer state and evaluation history gives the next team little basis for deciding whether another trillion tokens will help.

## What the Run Optimizes

A causal language model factorizes the probability of a sequence into next-token conditionals. Given a valid-target mask $m_t$ and model parameters $\theta$, a minibatch estimates

$$
\mathcal L(\theta)=-\frac{\sum_t m_t\log p_\theta(x_{t+1}\mid x_{\le t})}{\sum_t m_t}.
$$

The objective weights **tokens**. If one source contributes longer documents, a uniform draw over documents need not produce a uniform mixture of training targets. If a conversation masks the prompt, its compute cost and its statistical weight differ. Keep counters for input positions, nonpadding positions, supervised targets and unique source material. Label every curve with its denominator.

A model that predicts common boilerplate better can lower loss without improving a rare language or reasoning task. Track per-source held-out loss, byte-normalized loss when comparing tokenizers and a small set of stable downstream probes. Freeze splits before running the scale sweep. Repeatedly choosing mixtures on a public benchmark makes it a development set.

## From Parameters to Accelerator Days

For a dense matrix applied to many tokens, each parameter contributes approximately one multiply-add in the forward pass. Backpropagation computes a gradient for the input and another for the weight. At two operations per multiply-add, a useful first estimate for $P$ dense parameters and $D$ tokens is

$$
C_{\mathrm{train}}\approx6PD.
$$

This omits the sequence-dependent attention products, some elementwise work, recomputation and communication. A lookup is cheaper than applying every embedding entry. A tied output projection may still touch the full table. For a sparse model count the selected expert computation, shared experts, routing and dense backbone separately. Charging every stored expert for every token overstates compute and understates placement risk.

Use the 5,939,400,704-parameter decoder and a hypothetical 120 billion processed tokens. The estimate is $4.276\times10^{21}$ operations. Suppose 64 devices each sustain 260 TFLOP/s **of useful work under the same counting convention** during steady training. That yields 2.97 days. If only 85% of wall time advances durable progress, plan for 3.50 days or about 5,375 device-hours. These are illustrative inputs. Measuring end-to-end committed tokens per second already includes downtime, so applying the 85% again would double-count it.

```mermaid
flowchart TD
    B["Compute and serving budgets"] --> S["Small runs at equal compute"]
    S --> F["Fit held-out loss"]
    F --> V["Validate on a larger run"]
    V --> D{"Prediction holds?"}
    D -->|Yes| P["Scale in stages"]
    D -->|No| R["Revisit data or cost model"]
```

For long contexts estimate the missing term. In a dense causal layer at length $T$ and width $d$, the forward dot products and weighted sums cost roughly $2dT(T+1)$ per sequence. At fixed total token count, moving from 4K to 32K multiplies this term by about eight. The $6PD$ term remains unchanged. Rebenchmark the actual length mix before using a short-sequence throughput sample to reserve a long-context phase.

## Fit a Scaling Curve You Can Reject

A common empirical model for held-out loss is

$$
L(P,D)=L_\infty+A P^{-\alpha}+B D^{-\beta}.
$$

For positive coefficients and exponents, substitute $D=C/(6P)$. Differentiating with respect to $\log P$ equates $\alpha A P^{-\alpha}$ with $\beta B D^{-\beta}$. It follows that $P$ grows as $C^{\beta/(\alpha+\beta)}$ and $D$ as $C^{\alpha/(\alpha+\beta)}$ under this model. Similar exponents lead to roughly proportional growth. A constant tokens-per-parameter rule is a local planning heuristic, sensitive to the data, architecture and cost model.

Run several parameter sizes at each of multiple fixed compute budgets. Keep tokenizer, data eligibility, evaluation and comparable schedule endpoints fixed. Record failed trials. Fit on the smaller budgets and predict the optimum and loss at a held-out larger budget. Plot residuals against context length and data repetition. If the ordering of two plausible candidates reverses across seeds, fund a discriminating experiment before extrapolating.

The Chinchilla study documents a training-compute tradeoff. Deployment adds another objective. Suppose the smaller model needs 300,000 extra device-hours during training and saves 0.06 device-seconds per request at equal quality and SLO. At the same device price the break-even point is $300000\cdot3600/0.06=18{,}000{,}000{,}000$ requests. If the model will be replaced after two billion, the serving saving alone cannot justify the run. Use measured fleet occupancy and account for different device prices and revisions.

## Stage the Curriculum

**Base pretraining** learns from the broad approved mixture. Start with a short run that exercises the real sharding, checkpoint and loader paths. Test for tiny-batch overfitting, finite gradients, expected initial loss and recovery at a shard boundary. Uniform predictions over 65,536 tokens yield $\ln 65536\approx11.09$ nats. Initialization need not be exactly uniform. An implausibly low loss on random inputs suggests target leakage.

**Mid-training** is an explicit change in mixture, context distribution or objective before task-specific alignment. A code-heavy phase might improve execution tasks and degrade general writing. Branch from one checkpoint and compare the candidate against an equal-compute continuation of the old mixture. Keep a general replay slice and a long-context slice with independently measured effects. Do not compare a longer run only against its starting point.

**Long-context continuation** pays for both more expensive tokens and potentially more tokens. A [2026 scaling study](https://arxiv.org/abs/2610.29352) models short- and long-context budgets separately and tests extrapolation on held-out scales. Use that distinction to design local sweeps. Measure retrieval, distributed evidence, short-input retention and cost after several continuation lengths. A single early flat evaluation gives little information about the remaining curve.

**Annealing** lowers the learning rate toward the end. Cosine schedules tie the rate to a chosen horizon. A warmup, stable phase and branched cooldown can give comparable endpoints at multiple budgets. Compare cooled checkpoints to cooled checkpoints. Extending an already cooled model with an abrupt restart changes the optimization experiment.

## One Update Across Many Workers

If 32 data-parallel workers each process two sequences of 4,096 positions per microbatch and accumulate eight microbatches, the nominal update covers 2,097,152 positions. Tensor-parallel participants processing the same sequences do not multiply that count. At full occupancy 120 billion positions give 57,220 full updates and 962,560 positions left. Decide whether to shorten, drop or carry the remainder and how to normalize it.

```text
plan = reserve_next_global_batch(cursor, mixture_version)
local_count = sum(valid_targets(m) for m in plan.local_batches)
global_count = sum_across_data_replicas(local_count)
require global_count > 0
zero_grad()
for m in plan.local_batches:
    backward(sum_masked_losses(m) / global_count)
sum_gradients_across_data_replicas()
check_finite_and_clip_global_norm()
step_optimizer_and_schedule()
advance_cursor_and_counters(plan)
```

This sketch uses a **sum** gradient reduction. A framework averaging across replicas needs the corresponding factor restored. If two ranks have 1 and 9 targets with mean losses 4 and 1, the global mean is 1.3. Averaging rank means gives 2.5. Test uneven masks and a rank with no local targets. All ranks must participate in the same reduction protocol.

An update in memory is distinct from a durable checkpoint. Publish a manifest only after every shard, optimizer tensor, random stream, scheduler position and sampler cursor for that step is recoverable. If a worker dies before publication, resume the last complete generation and replay the missing work. Count committed progress once. A skipped nonfinite update needs a coordinated policy for replay, loss scaling and cursor advancement.

## Failure Modes

| Symptom | Evidence that separates causes | Response |
|---|---|---|
| Loss drops at a corpus boundary | Re-evaluate the same checkpoint on fixed source slices | Correct mixture accounting before crediting the optimizer |
| Stable device throughput, falling useful progress | Compare committed targets with padding, retries and checkpoint stalls | Repair the largest source of non-progress |
| Resume diverges immediately | Compare next document IDs, RNG, rate and optimizer moments | Restore a consistent generation and replay a short prefix |
| Scaling prediction misses at long lengths | Separate attention cost from repeated data and schedule changes | Refit with the missing variable or restrict the supported range |

## Decision Framework

Set a maximum spend and an abort criterion at each stage. Scale only when a held-out pilot predicts useful progress, a restart drill reproduces it and the resulting model fits the serving budget. At a plateau, buy the experiment that separates exhausted data, inadequate model capacity and a broken pipeline. More devices accelerate all three.

## Key Takeaways

1. Estimate compute with a named convention and validate it against committed tokens per wall-clock second.
2. Fit the parameter and token tradeoff on your mixture, then include the expected lifetime of the deployed model.
3. Treat each curriculum change and restart as a testable intervention with a control.

## References

Compare the assumptions behind the early scaling laws with the later experiments on repetition, cooldown and long sequences.

- [Kaplan et al., Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)

- [Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

- [Muennighoff et al., Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)

- [Hägele et al., Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392)

- [Grattafiori et al., The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)

- [Qiao et al., Don't Stop Long-Context Continual Pre-Training Too Early](https://arxiv.org/abs/2610.29352)

---

## Related Chapters

- [Transformer Internals](../23-llm-architecture/02-transformer-internals.md): how layer dimensions determine the model in the budget
- [LLM Training Data Engineering](02-training-data.md): why a token budget is different from a count of unique documents
- [Optimizers for Language Models](03-optimizers.md): what the optimizer must preserve across schedule changes
- [Distributed Training Internals](../16-ml-systems/15-distributed-training-internals.md): how sharding and checkpoint publication affect useful progress
- [Inference Performance Engineering](../25-inference-runtime/06-inference-performance.md): how to measure the serving side of the break-even calculation
- [Diagnosing Training Instability](08-training-stability.md): how a change in packing can masquerade as a training failure

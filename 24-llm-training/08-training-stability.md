# Diagnosing Training Instability

## TL;DR

At update 48,012 a dashboard shows loss jumping from 2.0 to 5.0. All gradients are finite. A new packing policy went live ten minutes earlier. Should the team discard the checkpoint, lower the learning rate or let the run continue?

Keep the last known good checkpoint. Before rolling back, answer two questions. **Did the chart count the examples correctly? Did the optimizer use the same calculation?** The first tells you whether the alarm is accurate. The second tells you whether the model changed in a way you need to undo.

## Reconstruct the Denominator

The new packing policy changes how many tokens each worker has to predict. Here is the entire batch behind the alert. Loss is the average penalty for the probabilities the model assigned to the correct tokens. A larger loss means it gave those answers less probability on average in log space.

| Workers | Targets on each | Mean loss on each | Total loss contributed |
|---|---:|---:|---:|
| 1, 2 and 3 | 4,096 | 2 | 24,576 |
| 4 | 128 | 14 | 1,792 |

Imagine asking a worker with 128 examples and one with 4,096 for a single vote each. The chart does exactly that. It reports $(2+2+2+14)/4=5$. But the training objective gives each token a vote. Sum the rightmost column and divide by the number of targets.

$$
\frac{3\cdot4{,}096\cdot2+128\cdot14}{3\cdot4{,}096+128}
=\frac{26{,}368}{12{,}416}\approx2.124.
$$

We can explain the chart, but we have yet to explain the update. If the backward pass also averages the four local means, one token on the short worker has $4{,}096/128=32$ times the influence of one on a full worker. Fixing the chart leaves that error in the model. If only the chart was wrong, a rollback would throw away useful work.

Rebuild the loss from sums and valid counts over the entire accumulation window. With a reducer that averages $R$ workers, backpropagate $R$ times each local loss sum divided by the global count. Accumulate local contributions without another division by the number of microbatches. A worker with zero targets may still need a connected zero loss to participate in collectives. A globally empty window needs an agreed skip policy. Check the code path for auxiliary losses separately.

For the incident, compare one update on the four partitions with one update on the concatenated labels using the same masks and stochastic choices. Compare gradients before clipping. If they agree and only the chart diverges, fix the aggregation and still investigate why the short example is difficult. If they disagree, identify when the partitioning policy changed and bound the affected checkpoints.

## Locate the First Bad Value

If the gradients disagree, follow one batch in execution order. The operation that first *reports* a bad value may be a reduction that received it from another worker. To identify the source you need a record of the inputs to that reduction, including the workers whose own charts looked healthy.

Capture a small ring of per-step summaries while the run is healthy. Index each record by attempted step, committed step, microbatch, logical rank, physical device, layer, operation and tensor role. Preserve input and checkpoint identifiers under the same access controls as the data. A graph of average gradient norms cannot reconstruct which rank first supplied an invalid value to an all-reduce.

```mermaid
flowchart TD
    A["Batch and mask"] --> B["Forward activations"]
    B --> C["Loss and local gradients"]
    C --> D["Collective and clipping"]
    D --> E["Moments and update"]
    E --> F["Next forward pass"]
```

At each boundary sample the count of nonfinite values, absolute maximum, root mean square, zero fraction and any saturation counter. Separate true zeros from masked positions. In a reference replay, compare outputs immediately before and after the first divergent operation. A nonfinite value first observed in a collective output may have originated in one member, or finite inputs may have overflowed during accumulation.

For a parameter group with weights $W$ and applied update $\Delta W$, track

$$
\rho=\frac{\lVert\Delta W\rVert_F}{\max(\lVert W\rVert_F,\epsilon)}.
$$

Record the gradient norm before clipping and the actual change after momentum, adaptive scaling and decay. An ordinary gradient can yield an unusual update after an optimizer-state restore. For zero-initialized branches, inspect the absolute change until the denominator is meaningful. Compare with that layer's recent distribution at the same schedule phase. An embedding table and a normalization scale should not share a universal alarm threshold.

## Distinguish Two Kinds of Logit Growth

Two different scores are often called logits. Inside attention, a score determines **which earlier position to read**. At the output, a score determines **which token to predict**. Large numbers at those two points lead to different tests. For attention, first check whether a head has started concentrating almost all its weight on one key.

For attention over $m$ allowed keys with probabilities $p_j$, a useful diagnostic is normalized entropy

$$
H_\mathrm{rel}=-\frac{\sum_{j=1}^m p_j\log p_j}{\log m},\qquad m>1.
$$

Take $0\log0=0$. Exclude single-key rows. Match by layer, head and visible length. A head attending to a delimiter can legitimately concentrate on one position. A broad drop across previously diffuse heads, rising query and key norms and a change in residual growth together justify inspecting attention scaling and normalization. Sample rows during a diagnostic replay if the production kernel never materializes its probability matrix.

Vocabulary logits present a different hazard. In exact arithmetic subtracting a common constant leaves softmax unchanged. Consider two logits 256 and 256.75. Near 256, BF16 spacing is 2. Rounding them to BF16 first can make both 256. The higher logit's probability in a two-class softmax changes from about 0.679 to 0.5. Subtracting the maximum in FP32 afterwards cannot recover the lost difference.

Replay the final projection with the same hidden states, once using the production path and once with a higher-precision reference. Compare logit margins, target log probability and output gradients. If inputs or weights were already rounded, widening just the accumulator tests only part of the hypothesis. A recent study of delayed spikes reports growing output-head quantization error in its experiments. Check the same signal locally before attributing a spike to that mechanism.

## Run a Controlled Replay

Restore a checkpoint from before the earliest suspect transition. Keep optimizer moments, learning-rate position, random streams, data cursor, packing, routing, precision history and world layout fixed for the initial replay. Reproduce ordinary neighboring steps as a control. If they already disagree, establish a numerical tolerance or a deterministic reference before interpreting the suspect step.

| Replay | Hold fixed | Change | What a repeat suggests |
|---|---|---|---|
| A | Full saved state | Nothing intentional | A reproducible path exists |
| B | Inputs and state | Precision of one suspect operation | If the problem disappears, inspect rounding and saturation there |
| C | Token IDs, packing and logical rank | Device assignment | A fault that follows a physical device warrants hardware tests |
| D | Starting state and valid token count | Replace the suspect example with a matched control | A difference localizes sensitivity to data or its interaction with the model |

A data-dependent failure can still be a kernel bug triggered by shape or alignment. Move the example to a different position in an otherwise matched packed batch. Restore its original shape with padding, test it alone and vary only the mask. Retain the original sample in a restricted reproducer. Silently skipping it changes the training distribution and can erase the best evidence.

A transient failure that disappears on replay is harder. Run a small known-answer computation on the same device, inspect corrected hardware events and compare repeated reductions with the suspect device moved. A successful retry alone neither proves hardware failure nor establishes that an earlier checkpoint is clean.

## Decide Which State Can Commit

Suppose worker three reports an invalid gradient after workers one and two have already updated their moments. Skipping the next step cannot repair the mixed history. Treat the optimizer, scheduler, precision state and consumed data as a single logical transition. Use a coordinated decision before mutating durable state, or restore all participants from the last consistent checkpoint if an operation fails mid-update.

```text
candidate = compute_gradients(window)
ok = all_workers_agree(local_checks(candidate))
if ok:
    reduced = reduce_and_normalize(candidate)
    ok = all_workers_agree(reduced_checks(reduced))
if not ok:
    preserve_diagnostics(window)
    follow_shared_retry_or_skip_policy()
else:
    apply_update_on_all_ranks(reduced)
    verify_state_or_restore_every_rank()
    record_committed_step_and_data_progress()
```

This sketch assumes healthy communication. A lost rank may never reach the vote. The job controller needs a timeout and a restart path that fences an abandoned attempt from publishing a checkpoint. Distinguish a skipped numerical update from a retry that will consume the same examples. A loss scaler may intentionally change on overflow even when the optimizer counter stays fixed.

## Make the Recovery Falsifiable

For the opening case, suppose the concatenated reference matches the distributed gradients, update ratios stay in range and the new logger averages per-rank means. Recompute the affected charts from sums and counts. Keep the checkpoint. Add a regression test with unequal target counts and a rank with no targets. Investigate the 128 high-loss targets as a separate data-quality finding.

If the gradients instead exhibit the 32-fold per-token imbalance, compare a corrected continuation from before the change with the affected trajectory on a fixed validation mix. Estimate replay cost explicitly. Losing 800 updates at 3 seconds each across 256 accelerators costs about 171 accelerator-hours before restart overhead. A rollback decision should include the measured quality impact, the uncertainty in downstream effects and the cost of building on contaminated state.

## Failure Modes

| Observation | Wrong shortcut | Next check |
|---|---|---|
| Loss rises only on short batches | Lower every learning rate | Compare counts in the reporter and gradient reducer |
| Global gradient norm looks normal | Clear the optimizer | Inspect layer-level applied updates and moment versions |
| Only long sequences collapse | Remove all long examples | Compare masks, attention entropy and maximum scores by visible length |
| Restart fixes a spike once | Mark the cause resolved | Replay neighboring steps and move logical ranks across devices |

## Decision Framework

Hold checkpoint promotion when the first bad transition is unknown. Continue after a telemetry-only error once gradient equivalence and validation hold. Retry an isolated pre-update failure under a bounded shared policy. Restore the last consistent state after partial mutation. Change the recipe only after a controlled continuation shows that the intervention protects quality across the affected slice and the ordinary workload.

## Is Correcting the Dashboard Enough?

The corrected chart reads 2.124. On replay, the distributed gradients match the combined reference. But worker 4 lost contact after two peers had advanced Adam's running averages, and the surviving workers disagree about the last committed step. Can the run continue from the in-memory weights?

::: details Check your reasoning

No. The comparison clears the gradient calculation for this batch. It tells you nothing about whether every worker applied the same update. Mixing a new optimizer history with old weights can change the very next step.

Restore the latest complete checkpoint shared by all workers, including the data cursor and schedule. Replay the next batch and verify its IDs, update and validation loss. Keep the chart fix and inspect the unusually difficult 128 targets separately.

:::

## Key Takeaways

1. Rebuild the alert from loss sums and target counts. A mean over workers can overweight a short example.
2. Replay one update against the combined batch. If a worker changed only part of the state, recover the whole step together.
3. Once you trust the update, ask whether the score represents the behavior you want. [Choose a feedback signal for post-training](05-preference-optimization-rl.md).

## References

The studies isolate different failure mechanisms under specific conditions. Use each to design a replay that could disprove the proposed cause.

- [Wortsman et al., Small-Scale Proxies for Large-Scale Transformer Training Instabilities](https://arxiv.org/abs/2309.14322)

- [Zhai et al., Stabilizing Transformer Training by Preventing Attention Entropy Collapse](https://arxiv.org/abs/2303.06296)

- [Chen et al., The Role of Quantization in Loss Spikes](https://arxiv.org/abs/2610.38277)

- [Zhang et al., An Empirical Study on Noisy Data and LLM Pretraining Loss Divergence](https://arxiv.org/abs/2602.02400)

- [Altenbernd et al., Exploring Silent Data Corruption as a Reliability Challenge in LLM Training](https://arxiv.org/abs/2604.00726)

- [Grattafiori et al., The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)

---

## Related Chapters

- [Pretraining at Scale](01-pretraining.md): how to normalize accumulated gradients by the intended population
- [Optimizers for Language Models](03-optimizers.md): which optimizer statistics must survive a restart
- [Training Efficiency and Numerical Stability](04-training-efficiency.md): where reduced precision and recomputation introduce hidden state
- [Distributed Training Internals](../16-ml-systems/15-distributed-training-internals.md): how a distributed checkpoint becomes visible as one consistent version

# LLM Training Data Engineering

## TL;DR

You asked for a training mix with 20% code. The data team delivered exactly 20 code files in every hundred documents. The trainer reports 37.5% code. Which team made a mistake?

They counted different things. Start from the tokens the model was asked to predict and trace each one back to a source. That trail lets you adjust the mix, keep copies of evaluation answers out of training and resume a stopped job without skipping data.

## Define the Units Before Filtering

Consider one hundred documents after filtering. Count only positions where the trainer scores a prediction. A prompt may occupy memory and still contribute no targets.

| Source | Documents | Scored tokens per document | Total targets |
|---|---:|---:|---:|
| Code | 20 | 2,400 | 48,000 |
| Other text | 80 | 1,000 | 80,000 |

The code share is $48{,}000/128{,}000=37.5\%$. If you want code to supply a fifth of the targets, you will have to sample fewer code files. Before changing the sampler, find out whether those files represent independent examples.

A repository can produce thousands of documents. A single packed sequence can contain fragments of many documents. Splitting after packing could place one version of a function in training and another in evaluation. Keep the repository, extracted document, duplicate family, token sequence and final example connected through the pipeline.

```mermaid
flowchart TD
    O["Approved source snapshot"] --> X["Extract and label"]
    X --> F["Group related documents"]
    F --> S["Assign family splits"]
    S --> T["Tokenize and pack"]
    T --> M["Versioned training mixture"]
    F --> H["Protected evaluation families"]
    H --> A["Audit overlap"]
    T --> A
```

For each version record source and collection date, permitted uses, parent IDs, extraction and normalization versions, language confidence, exclusion reasons, family ID, split, tokenizer, token spans and mask policy. Store sensitive text behind separate access controls. Give training operators aggregate counters and a restricted lookup. Keep raw samples out of job logs.

Reject or quarantine inputs whose eligibility is unresolved before paying to process them at scale. Apply content-specific policies. A filter that removes repeated punctuation can discard code and mathematical notation. A language classifier trained on long prose can mistake a short bilingual support conversation for noise. Measure retention by source, language, length and format after **each** stage.

## Deduplication Is a Sampling Decision

Exact equality on canonical text catches mirrors. Aggressive normalization can also merge distinct code indentation or numerical values. Preserve the original and the comparison transform separately. For near duplicates, tokenize or shingle the comparison view into overlapping spans. Candidate generation can use MinHash bands, followed by verification on actual shingles.

Comparing every pair of documents quickly gets expensive. One shortcut represents each document as a set of short overlapping sequences of words. If two documents share eight sequences out of ten distinct sequences between them, their Jaccard similarity $J=|A\cap B|/|A\cup B|$ is 0.8.

MinHash gives a compact way to propose pairs for closer inspection. Under ideal independent sampling, each row of the two signatures matches with probability $J$. Group $r$ rows into a band and require all $r$ to match. A band succeeds with probability $J^r$. With $b$ independent bands the chance of proposing the pair at least once is

$$
P(\mathrm{candidate})=1-(1-J^r)^b.
$$

With 16 bands of eight rows, $J=0.8$ gives about 94.7% and $J=0.5$ about 6.1%. A pair above a chosen similarity threshold can still miss every band. A billion comparisons turn even a small false-candidate rate into real work. Calibrate on labeled pairs, including common templates and short documents. For a short answer embedded in a long tutorial, containment $|A\cap B|/|A|$ can be high while Jaccard is small. Run a second span-level check against protected answers.

A connected component can chain A to C through B even if A and C share little. Use conservative grouping to keep related examples on one side of the split. Choose survivors with a separate rule based on actual similarity, quality and rights. Treating every connected component as one interchangeable document can erase entire collections linked by a footer.

## A Contamination Test That Survives Rewriting

Reserve evaluation families before fitting filters or generating synthetic training examples. Include prompts, answers, variants, repository forks, translations and source templates. Check normalized exact matches, distinctive long spans and semantic candidates. Have a reviewer adjudicate a stratified sample of matches and misses. A near match to generic instructions is weak evidence. A rare incorrect intermediate value shared with a reference solution is much stronger.

```text
families = group_related(approved_documents, evaluation_sources)
for family in families:
    if intersects_protected_lineage(family):
        quarantine_training_members(family)
    else:
        assign_once(family, split_registry)
for pack in training_packs:
    require every_parent_is_eligible(pack)
    require all_parents_are_training_only(pack)
    audit_protected_spans(pack)
    persist_offsets_masks_and_parent_ids(pack)
```

When a benchmark leaks after a run, flag exposed tasks, measure performance on an independently sourced set and publish the affected scope. Removing rows from the next dataset leaves the existing checkpoint unchanged. If a source must be withdrawn, trace descendants through processed shards, synthetic examples, checkpoints and distilled releases. Block further use and involve the responsible data owner in the disposition of existing artifacts.

## Control the Mixture in the Same Unit as the Loss

Return to the 20% request. Suppose we want 48,000 code targets. Then we need 192,000 other targets. At the observed lengths this takes 20 code files and 192 other documents. Code should therefore account for $20/212$ of document draws.

In general, divide each desired token fraction $w_i$ by the expected number of valid targets per document $\ell_i$. Normalize the resulting document counts to get a sampling probability.

$$
q_i=\frac{w_i/\ell_i}{\sum_j w_j/\ell_j}.
$$

For 20% code targets this gives about 9.43% code documents. Recalculate after truncation, packing and masking. A sampler that skips oversize examples introduces another selection step. Measure actual tokens committed per source over a full training window and compare them to the intended mixture.

An alternative is to sample sources by token budgets and draw document slices until each budget is met. This improves control but may truncate long-range dependencies. If a minority corpus has 2 billion eligible tokens and a 100-billion-token run assigns it 12%, expected exposure is six passes through the corpus. Report the distribution of document counts as well as that average. Uniform sampling with replacement can miss some items and repeat others disproportionately.

[DoReMi](https://arxiv.org/abs/2305.10429) uses a proxy model and domain losses relative to a reference to guide mixture selection. A proxy can identify neglected domains cheaply. Its priorities can change with model size, tokenizer and source repetition. A [2026 mixture study](https://arxiv.org/abs/2605.12715) varies target scarcity and generic data together. Use a sweep over exposure and mixture fraction at fixed compute. Avoid importing a repetition limit from a single-domain run.

## Build a Synthetic Branch With Its Own Control

A generator can produce examples for rare error cases, code repairs or alternative explanations. It can also reproduce evaluation material, collapse stylistic diversity and pass a weak grader by copying its shortcuts. Record teacher revision, prompt family, seed source, decoding settings, verifier version, rejection reasons and acceptance rates. Keep related generations in one split even when only the surface language changes.

Consider 10,000 attempts in each of two domains. A verifier accepts 90% in one and 10% in the other. The accepted pool is 90% from the easier domain despite an even generation budget. A filter that improves measured precision can therefore reduce coverage. Audit both rejected and accepted items. Sample by task family and difficulty after verification, and track the cost per retained **independent** example.

Compare three equal-compute continuations from the same checkpoint. Keep the existing mixture, replace a slice with synthetic data, or add equivalent exposure to fresh approved material. Evaluate on new human-authored tasks, especially examples outside the generator's common patterns. Retain the real-data baseline across generations so a gradual loss of rare behavior is observable.

## Packing and Replay

Pack documents with explicit boundaries. For independent documents, use segmented causal attention, consistent position IDs and no next-token loss crossing a segment. Counting an end-of-document token as a valid target can be intentional. Specify whether the following document's first token is predicted from a fresh start marker. A delimiter by itself does not prevent attention across examples.

Persist the ordered shard list, within-shard offset, shuffle state, buffered unfinished packs and selection counters. Assign global example IDs before distributing work. When world size changes, repartition the remaining global stream and verify exactly which examples form the next update. Prefetch workers can read ahead of committed progress. Recovery from the last read offset can silently skip examples.

## Failure Modes

| Observation | Check | Intervention |
|---|---|---|
| A language disappears after a filter change | Retention by length and language before and after the changed stage | Restore the previous rule and audit a stratified sample |
| Evaluation jumps only on public tasks | Shared lineages and distinctive solution spans | Isolate affected results and build a clean comparison |
| Token shares drift while document shares hold | Target counts after packing and rejection | Update sampling weights and version the transition |
| Repeated data after elastic recovery | Compare ordered global IDs around the checkpoint | Restore the committed cursor and buffered packs together |

## Decision Framework

Require a reproducible manifest, an eligibility review, measured overlap with protected material, a source-by-source retention report and a matched-compute pilot. Define the maximum acceptable regression for small cohorts before selecting a filter. A candidate that wins on average by deleting hard cases needs another evaluation on the original task distribution.

## Do You Need a New Sampler?

A new template masks half of the 2,400 targets in each code file. Other documents still contribute 1,000 each. Keep the 20 code files and 192 other documents. What is the new code share? Should you immediately change sampling weights?

::: details Check your reasoning

Only 24,000 code targets remain out of 216,000, so the share drops to about 11.1%. Inspect the first changed mask against the original text. A misaligned template may have hidden the very function bodies you wanted to teach. Raising their sampling rate would repeat the error.

If the mask is intentional, 20 code files now need 96 other documents to reach 20% of targets. Test that ratio after packing and verify that the evaluation families remain isolated.

:::

## Key Takeaways

1. Translate a token budget into document draws using observed target counts, then measure what survived packing.
2. Group related documents before splitting. Decide separately which copies are worth keeping.
3. Save the exact data order, masks and committed cursor. They are the first things you need to [reconstruct an apparent loss spike](08-training-stability.md).

## References

Read the deduplication experiments alongside the mixture studies to distinguish removing copies from controlling exposure.

- [Lee et al., Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)

- [Penedo et al., The FineWeb Datasets](https://arxiv.org/abs/2406.17557)

- [Li et al., DataComp-LM](https://arxiv.org/abs/2406.11794)

- [Xie et al., DoReMi](https://arxiv.org/abs/2305.10429)

- [Sedova et al., Scaling Laws for Mixture Pretraining Under Data Constraints](https://arxiv.org/abs/2605.12715)

- [Gerstgrasser et al., Is Model Collapse Inevitable?](https://arxiv.org/abs/2404.01413)

- [Broder, On the Resemblance and Containment of Documents](https://doi.org/10.1109/SEQUEN.1997.666900)

---

## Related Chapters

- [Dataset Management and Versioning](../16-ml-systems/11-dataset-management-versioning.md): where snapshot lineage and dataset versions become durable
- [Tokenization and Embeddings](../23-llm-architecture/03-tokenization-embeddings.md): why segmentation changes source weights and offsets
- [Pretraining at Scale](01-pretraining.md): how exposure and repetition enter a compute budget
- [Training Reasoning Models](06-reasoning-models.md): how to track teacher-generated reasoning traces

# Tokenization and Embeddings

## TL;DR

A tool expects the three characters `abc`. Two versions of a service display exactly that text, yet their answers start to differ after a tokenizer update. Before loading a GPU trace, print the token IDs. One version may have sent `a` and `bc`, the other `ab` and `c`.

A **token** is a piece of the model's vocabulary. Its ID selects a row of numbers called an **embedding**. Trace one message from bytes to rows and you can decide when it is safe to reuse a cached prompt. Then estimate whether a new vocabulary will actually let more of a customer's document fit.

## From Messages to Rows

Give our toy vocabulary four entries. Let `a` have ID 1, `bc` ID 2, `ab` ID 3 and `c` ID 4. The two versions send `[1, 2]` and `[3, 4]`. They agree on the bytes and on the number of tokens. They disagree on the very first embedding lookup. Reusing the first run's saved state for the second would feed the model the wrong history.

In a chat service the text to encode includes the template around the user's words. Start with the ordered messages, tool definitions, generation marker and image placeholders. Render them once. If both the template and tokenizer add a start marker, every later position shifts by one.

```mermaid
flowchart TD
    M["Messages and tools"] --> T["Render chat template"]
    T --> N["Normalize and segment"]
    N --> I["Token IDs and spans"]
    I --> E["Embedding rows"]
    I --> L["Target mask"]
```

A typical tokenizer applies normalization, optional pre-segmentation, a subword model and post-processing. The order and defaults depend on the artifact. Unicode normalization can collapse full-width and ASCII characters, which may be appropriate for search and destructive for an exact transcription task. Byte offsets, Unicode code points and user-perceived characters count different units. Preserve a mapping through normalization if a system must attach labels to original spans.

Take `é` encoded as one code point or as `e` followed by a combining accent. The two forms use two and three UTF-8 bytes respectively. A normalizer may map them to the same sequence. A byte-preserving encoder can keep them distinct. A token boundary can even divide a multi-byte character. An incremental decoder needs a buffer for incomplete bytes. Replacing an incomplete suffix on every streamed chunk corrupts text that a final decode would recover.

## How Segmentation Is Chosen

**Byte-pair encoding (BPE)** explains how the split at the start can happen. It learns which adjacent pieces to join and in what order. Suppose the rule joining `b` and `c` ranks above the rule joining `a` and `b`, with no further merges. Encoding `abc` at once gives `a` and `bc`. Encode the fixed template suffix `ab` separately and append the user's `c`. The preferred merge across the boundary never gets a chance to run. Check the complete rendered prompt before reusing any fragment.

**Unigram segmentation** starts with candidate pieces and assigns probabilities. For a fixed vocabulary, maximize the sum of log probabilities along a path covering the input. With probabilities $P(a)=0.3$, $P(b)=0.2$ and $P(ab)=0.05$, the split scores $0.06$ in probability space and beats the single piece. A deterministic dynamic program finds the best path. Sampling alternative paths during training is a deliberate augmentation that should be disabled for reproducible serving unless it is part of the contract.

```text
best[0] = 0
best[1..N] = -infinity
for end in 1..N:
    for piece, start in vocabulary_matches_ending_at(end):
        score = best[start] + log(probability[piece])
        if score > best[end]:
            best[end] = score
            previous[end] = (start, piece)
require finite(best[N])
return backtrack(previous, N)
```

This sketch assumes complete coverage and a fixed tie-breaking order. Specify unknown-token or byte fallback behavior explicitly. SentencePiece supports multiple segmentation algorithms. Its name alone does not determine the normalization rules, fallback or merge order. A byte-level alphabet can represent arbitrary bytes after preprocessing, but preprocessing may already have removed distinctions.

## What an Embedding Represents

If a vocabulary has $V$ entries and each row holds $d$ numbers, the embedding table $E$ has shape $V\times d$. Multiplying by a row of zeros with a single 1 at index $i$ selects $E_i$. An implementation can just look up the row. Two occurrences of the same token start with the same vector and both contribute gradients to that row in training. After attention, the two occurrences may carry very different context. A static embedding of “bank” cannot tell you which occurrence refers to a river.

A tied output head assigns logit $z_i=h^\top E_i$. Equal angles can give different logits because row norms differ. Normalizing the rows for nearest-neighbor inspection changes the ranking rule. Inspect norms against frequency and language, then measure changes in conditional probabilities for matched contexts. A vocabulary permutation must move embedding rows, output rows, associated optimizer state and special IDs together.

Adding a piece changes predictions even for prompts that never use it. If the old softmax normalizer is $Z$ and the new logit is $u$, each old probability is multiplied by $Z/(Z+e^u)$. A new row with mass equal to one tenth of the old normalizer reduces every old probability to about 90.9% of its former value. Initialization, continued training and generation-time masking of reserved rows are consequential release decisions.

## Spending Parameters to Save Positions

Increasing the example vocabulary from 65,536 to 98,304 at width 4,096 adds 134,217,728 entries. At BF16 that is 256 MiB with tying or 512 MiB with two separate matrices. Each fully scored position adds approximately 268 million floating-point operations for the larger head. Check the packed dataset too. An unsigned 16-bit field fits IDs 0 through 65,535 and cannot hold the enlarged vocabulary.

Suppose two configurations encode the same documents in 8,000 and 6,000 positions. Dense projection work on the prompt falls by 25%. Causal attention pairs fall from 32,004,000 to 18,003,000, about 44%. At 128 KiB of KV per token the difference is 250 MiB per live sequence. These are component estimates. The output head, padding, cache hits, generation length and CPU tokenization determine the actual latency change.

Compare language cohorts on matched tasks with the same completeness requirements. For a 4,096-position window reserving 1,024 positions for output and 512 for the template, the content budget is 2,560 tokens. A document requiring 2,400 fits. The same information in 3,600 tokens loses 1,040 positions if blindly truncated. Track the fraction that retains all required evidence and the cost per completed task. Averaging over the dominant language can hide a systematic access gap.

### Comparing loss across vocabularies

Token-level perplexities change units when segmentation changes. On a shared byte stream, report the negative log likelihood of the canonical tokenization in bits per original byte,

$$
\mathrm{BPB}=\frac{-\sum_t \log p(x_t\mid x_{<t})}{N_{\mathrm{bytes}}\log 2}.
$$

Use natural logs, document the boundary tokens and score identical text spans with comparable context. This is a coding cost for the selected segmentation. Multiple token sequences can decode to the same text, so it need not equal a marginal probability over all encodings. Lossy normalization breaks the comparison unless the lost information is accounted for.

## Failure Modes

| Symptom | Reproduction | Containment |
|---|---|---|
| First assistant token is another role marker | Dump a synthetic conversation with and without automatic special tokens | Pin the previous renderer and invalidate affected prefixes |
| Labels shift into the user message | Compare original byte spans, transformed offsets and token boundaries | Rebuild targets from the same serialization used for training |
| Corrupt characters only during streaming | Split every byte boundary of a multilingual fixture | Maintain decoder state through flush and cancellation |
| Loss spikes after vocabulary growth | Round-trip the highest ID through packing and reload | Stop consuming truncated shards and regenerate them |

## Decision Framework

Publish a fixture suite containing whitespace, emoji, combining marks, Japanese text, code indentation, tool schemas, empty turns and reserved strings. For each, save rendered bytes, token IDs, offsets, masks, positions and expected decoded output under the documented normalization. Run the same suite in the training loader, gateway and engine. Never store real customer prompts as fixtures.

For a compatible implementation swap, require exact IDs and masks. For a new vocabulary, issue a new checkpoint lineage, re-tokenize affected data, separate cache namespaces and compare held-out task outcomes under both byte and token budgets. Roll back model, tokenizer and template as a unit.

## Can the New Tokenizer Keep the Whole Contract?

A service has 4,096 positions. Its template uses 512 and it promises 1,024 for the reply. A contract needs 2,700 tokens today and 2,500 with a new, compatible model and tokenizer pair. An engineer wants to keep the old prompt cache. Which change would you approve?

::: details Check your reasoning

The document budget is $4{,}096-512-1{,}024=2{,}560$. The first configuration loses 140 tokens if truncated. The new one has room for 60 more. Check that the saved space preserves the contract's last clause, whitespace and tool arguments, then test the answer in each supported language.

Start the new pair with a separate cache. Even an unchanged token ID could refer to a different row in the new model. Measure cold-start latency as part of the rollout.

:::

## Key Takeaways

1. Log the exact input to the embedding lookup on a safe test fixture. Displayed text and token counts can both agree while IDs differ.
2. Price a larger vocabulary against the input positions it saves for each language and the extra work of scoring the output.
3. Once the input rows agree, follow [how a Transformer turns them into next-token scores](02-transformer-internals.md).

## References

Compare the BPE and unigram objectives before checking how a chat template supplies their input.

- [Sennrich et al., Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)

- [Kudo, Subword Regularization](https://arxiv.org/abs/1804.10959)

- [Kudo and Richardson, SentencePiece](https://arxiv.org/abs/1808.06226)

- [Press and Wolf, Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)

- [Petrov et al., Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)

- [Hugging Face, Chat Templates](https://huggingface.co/docs/transformers/chat_templating)

---

## Related Chapters

- [Linear Algebra for LLMs](01-linear-algebra.md): how row norms change the meaning of a similarity score
- [Transformer Internals](02-transformer-internals.md): where a tied embedding contributes to the loss
- [LLM Training Data Engineering](../24-llm-training/02-training-data.md): which corpus statistics survive a tokenizer migration
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): why a cache must identify the actual prefix sent to the model
- [Multimodal Language Models](07-multimodal-models.md): how many decoder positions an image placeholder can represent

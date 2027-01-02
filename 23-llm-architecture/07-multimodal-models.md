# Multimodal Language Models

## TL;DR

A customer photographs an invoice. The assistant reads the subtotal of 600 euros and misses the total of 650 below it. A clean scan works. Before paying for a larger language model, look at the exact pixels that reached the vision model. Can you still read the 5?

Run the page and a sharp crop of the total through the same pipeline. This comparison helps locate where the evidence disappears. It also gives you a way to price a targeted fix against the cost of enlarging every page in the queue.

## Locate the Information Bottleneck

The language model needs numbers it can use alongside text. A vision encoder divides the resized page into small squares called **patches**, converts each square to a vector and mixes information across the page. Position matters. The same digits next to “subtotal” and “total” mean different things. A **connector** turns the encoder's output into features the language model can read.

If the resized image has already lost the 5, start with the camera or resize policy. If the crop works but the page fails, try a crop that includes both labels. Correct digits with the wrong label point to a layout problem. A successful tight crop alone leaves both explanations open.

A LLaVA-style connector projects visual features to the decoder width and inserts them into the embedding sequence at designated positions. Causal text after the image can attend to them in every ordinary self-attention layer. A text token preceding the image cannot. Within the visual span, an upstream bidirectional encoder may already have mixed information from the entire image. Inspect both masks before drawing conclusions about causality.

BLIP-2 uses learned queries in a Q-Former to extract a bounded set of representations from a frozen image encoder. Flamingo uses a resampler and gated cross-attention in the language model. Cross-attention can keep visual features outside the text sequence and introduce its own projected keys and values. The amount of text self-attention state can stay unchanged while the cost of each generated token still grows with the media bank.

```mermaid
flowchart TD
    A["Pixels and coordinates"] --> B["Contextual patch features"]
    B --> C["Project and insert"]
    B --> D["Resample to a media bank"]
    C --> E["Self-attention positions"]
    D --> F["Cross-attention reads"]
    E --> G["Grounded answer"]
    F --> G
```

Compare these designs on the smallest feature the user needs to distinguish. Captioning a page can tolerate loss of a character. Extracting a currency code or identifying which checkbox was selected cannot. Retain the resize, crop, orientation and padding transforms so a reported bounding box maps back to the original page.

## Price an Image in Three Units

A request pays for the number of patches the encoder sees, the positions the decoder receives, and the text or audio it generates. A connector can change the second count without changing the first.

For example, a 56 by 56 pixel crop contains four rows of four 14-pixel patches. Merge each two-by-two group after encoding and only four positions enter the decoder. For height $H$ and width $W$ in pixels, pad to multiples of 28 and assume no extra tiles or boundary tokens. The same counting rule gives

$$
N_v=\left\lceil H/28\right\rceil\left\lceil W/28\right\rceil.
$$

At 896 by 672 pixels the encoder sees 3,072 patches and the decoder sees 768 positions. At 448 by 336 those counts become 768 and 192. Halving both dimensions cuts a dense encoder's pair count by sixteen when attention covers the entire image. Windowed attention changes that estimate. Merging after the encoder leaves the encoder bill intact.

Take four images, 640 text positions including delimiters and 512 additional positions reserved for generation. Charge 128 KiB per cached position for the 32-layer grouped-query decoder used in this part.

| Resource | Larger images | Smaller images |
|---|---:|---:|
| Patches across the four encoder inputs | 12,288 | 3,072 |
| Decoder prompt positions | 3,712 | 1,408 |
| Causal prompt pairs per head per layer | 6,891,328 | 991,936 |
| Decoder KV payload with growth | 528 MiB | 240 MiB |

Pair counts assume triangular attention over the combined sequence. A bidirectional image region changes the mask. Neither cache number includes temporary feature buffers, encoder weights or cross-attention. A gateway counting four placeholders and 640 text positions will over-admit the first workload even if the request fits the model's context limit.

A practical compromise uses a small full page for layout and higher resolution crops for uncertain fields. Charge both views. Measure the false-negative rate of the crop selector on rotated, folded and multilingual pages. Once it discards a field, downstream confidence cannot restore the missing observation.

## Train Alignment and Test Grounding

One training schedule freezes the image encoder and decoder while fitting the connector on paired images and text. Gradients still pass through the frozen decoder to the connector. Instruction tuning then exposes conversational examples and may unfreeze selected blocks. Record which parameters moved, the preprocessing revision and the ratio of images, text and valid target tokens in each batch. Equal example counts can hide a large change in supervised weight.

Imagine the input has hundreds of image positions and the answer is the short text “650 EUR”. We want to teach the model to produce that answer given the page. Mark the answer tokens as targets and let the rest supply context. The mask below records that choice.

For an answer-only causal objective, use $m_t=1$ at supervised target tokens and zero at ignored positions. With media $v$ and a text sequence $x$,

$$
\mathcal L=-\frac{\sum_t m_t\log p_\theta(x_t\mid x_{<t},v)}{\sum_t m_t}.
$$

Apply the mask to the shifted labels. Ignoring image positions in the loss still allows answer tokens to train the image pathway. Run one step on two otherwise identical pages with different totals. Check the connector gradient, the mapping between image spans and example IDs, and whether the correct answer's log probability moves with the pixels. A nonzero gradient alone does not establish grounding.

Split the test set by document family and source, then perturb evidence within held-out families. Swap two columns, change one digit while preserving the font and blank the requested cell. A grounded model should follow the change and abstain on the blank. Score exact value, units, page and region together. Compare with a text-only baseline and a version with shuffled images. A strong shuffled result warrants checking metadata, filenames, duplicated forms and answer priors.

## Preserve Time Across Audio and Video

Suppose an audio front end emits one vector every 20 ms and a connector groups four vectors. Sixty seconds yield 750 decoder positions before boundaries. Sampling video at two frames per second with 192 positions per frame would add 23,040 positions over the same minute without temporal merging. A short flash between frames can disappear entirely. A higher frame rate also adds near-duplicates in a stationary scene.

Use presentation timestamps for variable-frame-rate video. Preserve sample offsets across audio chunks, resampling, overlap and dropped frames. Qwen2-VL and Qwen2.5-VL illustrate how spatial and temporal position handling can differ from a flat sequence count. Test synchronization with a visible event and an audible marker at a known offset, including one that straddles a chunk boundary. Repeating the test late in a long recording separates fixed latency from clock drift.

A speech-producing system adds another clock. In Qwen3.5-Omni, the Thinker and Talker handle different streams and ARIA addresses the mismatch between text and speech units. Treat this as a specific design. For any implementation, trace the first stable text fragment, the first playable audio buffer, gaps in playback and the last sample heard after an interruption. Text time to first token can improve while the listener waits longer.

## Admit and Cancel a Pipeline

Bound decoded pixels, duration, tiles and frame count before reserving expensive work. Estimate patch and decoder budgets after inspecting the media headers, then reconcile them against actual processor output. Limit concurrent decoding of compressed media separately. Reserve space downstream or apply backpressure before an encoder creates a large feature tensor with nowhere to go.

```text
plan = processor.plan(media_metadata, requested_detail)
reserve(encoder_work=plan.patches, decoder_slots=plan.positions + text + growth)
features, spans = encode_and_validate(plan)
require(spans.count == features.rows)
reconcile_or_release(plan, spans)
publish_to_decoder(request_id, generation, features, spans)
```

The example assumes one inserted position per feature row. A real plan also describes the ordering of frames and examples. Cache media features by content, transform, encoder and connector revision within an authorized scope. A decoder prefix further depends on the surrounding text, positions and model weights. On interruption, invalidate the generation at every stage, drain outstanding device work and discard late audio at the player. A cancelled request can otherwise speak over its replacement.

## Failure Modes

| Observation | Discriminating test | Response |
|---|---|---|
| Page totals are plausible but wrong | Swap two digits and compare reference crops with processed pixels | Fix resolution or evidence selection before changing the decoder |
| Accuracy falls only in mixed batches | Permute requests with unequal image counts and trace span ownership | Repair offsets and test repeated placeholders |
| Speech drifts behind the picture | Compare markers at the beginning and end of the stream | Correct timestamp conversion and overlap accounting |
| GPU memory grows with cancelled turns | Count queued features and unplayed audio by generation | Bound queues and release ownership on completion |

## Decision Framework

Build a frontier of grounded task success against encoder milliseconds, occupied decoder pages and time to the first useful output. Sweep resolution and frame sampling independently. Re-run at peak concurrency with long and short inputs mixed. Choose a bounded representation for stable budgets if it preserves critical evidence. Use adaptive resolution when additional detail demonstrably changes answers and the scheduler can reserve for the tail. Report rejected or truncated inputs alongside successful ones.

## Is a Second View Worth the Cost?

Compare one 896 by 672 page with a 448 by 336 overview plus a 224 by 112 crop of the total. Merge each two-by-two group of 14-pixel square patches into one decoder position. Each position costs 128 KiB. Ignore boundary tokens. How much cache does the second plan save? What failure might make you reject it?

::: details Check your reasoning

The full page uses 768 positions. The overview uses 192 and the crop adds $8\times4=32$, giving 224. The difference is 544 positions, or 68 MiB of KV memory. Count both encoder calls when measuring latency.

A selector that chooses the subtotal can discard the very evidence the crop was meant to preserve. Test rotated receipts and layouts with adjacent totals. Compare the automatic crop with a correctly selected crop on the same pages.

:::

## Key Takeaways

1. Patch count, inserted positions and emitted units describe different resources.
2. Controlled edits to the evidence reveal shortcuts that aggregate answer accuracy hides.
3. Streaming quality depends on synchronized media and cancellation across every stage.

## References

Compare how the first four designs expose visual features to text. The later reports extend the interface to time, speech and multi-stage execution.

- [Dosovitskiy et al., An Image Is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)

- [Liu et al., Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)

- [Li et al., BLIP-2](https://arxiv.org/abs/2301.12597)

- [Alayrac et al., Flamingo](https://arxiv.org/abs/2204.14198)

- [Qwen2-VL](https://arxiv.org/abs/2409.12191)

- [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923)

- [Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804)

- [vLLM-Omni](https://arxiv.org/abs/2610.09307)

---

## Related Chapters

- [Transformer Internals](02-transformer-internals.md): where image projections enter a decoder residual stream
- [LLM Training Data Engineering](../24-llm-training/02-training-data.md): how to split evaluation data by shared sources and templates
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): which elements of a media prefix can safely share state
- [Distributed Inference and KV Transfer](../25-inference-runtime/08-distributed-inference.md): how to move large features without losing request ownership

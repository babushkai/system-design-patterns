# Quantization for Inference

## TL;DR

The four-bit model fits on a smaller GPU and starts producing wrong invoice totals on one document type. You kept the same model architecture. How can changing the way numbers are stored affect one input so much more than another?

**Quantization** replaces a range of numbers with a smaller set of choices. A single large weight can force two small neighbors to round to zero. Trace one group through rounding and back, then use real inputs to decide whether to change the group size, preserve more precision or fix the code that reads the weights.

## Decode One Group by Hand

Imagine a number line marked every 0.4 units. The nearest mark to 0.12 is 0. The nearest to 0.31 is 0.4. Instead of storing those marks as floating-point values, we can store their indices, 0 and 1, plus the spacing they share. That spacing is the **scale**.

Why 0.4? Our four weights are $(0.12,-0.15,0.31,2.8)$. Use integer codes from $-7$ to $7$, leaving one four-bit pattern unused. To reach the largest magnitude, 2.8, in seven steps we need a step of $2.8/7=0.4$. In general, for a nonzero group set $s=\max_i|w_i|/7$. Divide by the scale, round to the nearest code and multiply back to recover the approximate weight.

$$
q_i=\operatorname{clip}(\operatorname{round}(w_i/s),-7,7),\qquad
\widehat w_i=sq_i.
$$

Use a positive sentinel scale and zero codes for an all-zero group. Define rounding at ties, the encoding of negative codes, nibble order and the tail of a partial group. An affine format with a zero point instead reconstructs $s(q_i-z)$. A codebook format looks up a value indexed by a code. A loader that interprets either as this symmetric integer scheme will produce the right shape and the wrong function.

| Original weight | Divide by 0.4 | Stored code | Reconstructed weight |
|---:|---:|---:|---:|
| 0.12 | 0.30 | 0 | 0 |
| -0.15 | -0.375 | 0 | 0 |
| 0.31 | 0.775 | 1 | 0.4 |
| 2.8 | 7 | 7 | 2.8 |

Now split the four weights into two pairs. The first pair gets its own scale of $0.15/7$. It reconstructs as approximately $(0.129,-0.15)$. We recovered two useful coordinates by spending space and bandwidth on an extra scale.

```mermaid
flowchart TD
    A["Floating-point weights"] --> B["Partition and select scales"]
    B --> C["Round and pack codes"]
    C --> D["Reference unpacker"]
    C --> E["Fused device kernel"]
    D --> F["Compare layer outputs"]
    E --> F
```

For 128 four-bit weights and one FP16 scale, the group occupies 66 bytes, or 4.125 bits per weight. At group size 32 it costs 4.5 bits per weight. A 4,096-square matrix with groups of 128 and no padding occupies 8.25 MiB, down from 32 MiB in BF16. If the implementation allocates a separate 32 MiB copy for each multiply, peak memory and bytes moved can both exceed expectations.

## Measure Error Where the Layer Is Used

Treat those four weights as one output column. On input $(10,0,0,0)$ the layer should return 1.2. With one shared scale it returns zero. On $(0,0,0,10)$ it returns 28 both ways. If the calibration set only exercises the fourth input, even a perfect score misses the first failure.

To measure this effect across a sample, stack its inputs as rows of $X$ and call the rounding error $E=W-\widehat W$. The [feature Gram matrix](../23-llm-architecture/01-linear-algebra.md) weights each direction by how much these inputs use it.

$$
\lVert X E\rVert_F^2=\operatorname{tr}(E^\top X^\top X E).
$$

Build a separate calibration slice from the failing document family and inspect which input features have large values there. A direction absent from the calibration sample lies in its null space. The measured error places no bound on what happens in that direction.

GPTQ uses approximate second-order information to compensate remaining weights as coordinates are quantized. For one output column under squared reconstruction error, the Hessian is $2X^\top X$. Near-duplicate features can make the system poorly conditioned. Inspect damping and calibration coverage before blaming the bit width. AWQ uses observed activation magnitudes to identify salient channels and search for rescaling that protects their contribution under group quantization.

SmoothQuant exploits $XW=(XS^{-1})(SW)$ for an invertible diagonal $S$. A channel with a large activation can become easier to quantize at the cost of a larger corresponding weight row. Rotation methods such as QuaRot and SpinQuant exploit related invariances. For an orthogonal matrix $R$, $(XR)(R^\top W)=XW$. Moving a transform through nonlinearities, tied weights or residual additions requires the appropriate compatibility argument. First check equivalence with rounding disabled.

Keep calibration and acceptance data separate. Cover long histories, multilingual inputs, structured generation, infrequent experts and late reasoning steps. Report which experts received too little traffic for a useful estimate. Evaluate on real model-generated prefixes as well as clean teacher-forced ones. A small early error changes the future activation distribution.

## Choose a Kernel and Scale Layout Together

| Path | Common source of savings | Extra work to measure |
|---|---|---|
| W4A16 | Reduced weight traffic in small-batch decode | Load scales, unpack codes and convert fragments |
| W8A8 | Smaller operands and supported low-precision matrix products | Activation maxima, scaling and reduction precision |
| Block-scaled FP4 | Compact operands with a local dynamic range | Scale packing, operand alignment and device-specific instructions |
| Low-bit KV | Smaller history and more resident sequences | Encoding at append, metadata reads and decoding inside attention |

W and A indicate weight and activation widths. They say little about accumulation. A block-scaled floating-point value has its own exponent in addition to the shared scale. NVIDIA's NVFP4 format uses E2M1 values, an E4M3 scale per 16 values and an additional tensor scale. Its payload plus local scales costs 4.5 bits per value before global metadata and alignment. Equal bits per value do not imply compatibility with a group of 32 integer weights.

At a hypothetical sustained read rate of 1 TiB/s, streaming the 32 MiB weight once costs at least 30.5 microseconds. The 8.25 MiB version takes at least 7.9 microseconds at that rate. These are isolated traffic estimates. If a separate unpacker writes and a subsequent kernel rereads a full 32 MiB temporary from device memory, those two transfers alone add about 61 microseconds. Profile the actual path at the batch and sequence sizes that production routes to each implementation.

## Quantize History Without Losing the Timeline

A key error $\delta k_i$ changes the score of a future query by $q^\top\delta k_i/\sqrt{d_h}$. It can change the distribution over all values. With probabilities held fixed, a value error $\delta v_i$ changes the output directly by $p_i\delta v_i$. KIVI exploits different outlier patterns in keys and values by quantizing keys per channel and values per token, with a higher-precision residual region. The best group axis depends on the observed tensors and the cost of appending to an incomplete group.

For the example decoder, 8,192 positions at 128 KiB consume 1 GiB in BF16. Suppose the last 128 stay in BF16 and every older scalar takes four bits plus one 16-bit scale per 64 values. The effective width of a compressed scalar is 4.25 bits. With complete groups and no other overhead,

$$
128\cdot128\ \text{KiB}
+8{,}064\cdot128\ \text{KiB}\cdot\frac{4.25}{16}
=283.75\ \text{MiB}.
$$

That total excludes any transient overlap as a residual group is sealed. Try lengths just below, at and above each group and page boundary. Fork a partially filled prefix, cancel one branch during conversion and compare the other with an isolated run. The format, scaling axis, residual policy and position transform all belong in the cache compatibility check.

Recent FP4 attention work such as ScaleShift studies a regime in which faster reads expose dequantization and softmax costs. A smaller cache can still raise throughput by admitting more sequences even if a single request gets slower. Measure the two effects independently at fixed concurrency and under the service's latency target.

## Separate Conversion Bugs From Model Degradation

Keep a slow, straightforward implementation that decodes the stored codes one by one. If it agrees with the GPU and both get the invoice wrong, the next experiment is about representation. If the same codes and scales produce different results, check the implementation first. The following four runs separate those questions.

```text
reference = floating_point_forward(example)
transformed = forward_without_rounding(example)
decoded = forward_with_reference_unpacker(example)
deployed = run_packed_kernels(example)
compare(reference, transformed, transform_tolerance)
measure_quality_change(transformed, decoded)
compare(decoded, deployed, kernel_tolerance)
```

Use fixed tokens and the same cache state to isolate the first divergent layer. For kernels with different accumulation orders, establish absolute and relative tolerances on a known-good fixture. Add a second test with normal sampling and complete conversations. For a greedy decision, if every logit changes by at most $\epsilon$ and the top-two gap exceeds $2\epsilon$, the winner is preserved for that step. This argument says nothing about a small-margin step or a sampled trajectory.

When post-training quantization misses the acceptance target, try higher precision for the sensitive layers, different calibration coverage or a smaller group. Quantization-aware training simulates the intended rounding in the forward pass and commonly uses a surrogate gradient through the quantizer. Match clipping, scale updates and inference granularity. A fake-quantized training graph can hide a mismatch with the final packed kernel. Re-run the same conversion tests after training.

## Failure Modes

| Symptom | Probe | Response |
|---|---|---|
| Only one device generation regresses | Compare the selected kernel with the reference unpacker | Fix dispatch or retain a qualified fallback |
| Tool syntax fails while perplexity barely changes | Inspect margins on delimiters and constrained tokens | Protect sensitive layers and recalibrate with tool traces |
| Quality drops at a fixed context length | Inspect the residual-to-compressed transition | Correct scale ownership and page sealing |
| Checkpoint is smaller but peak memory grows | Trace temporaries, graph pools and repacked copies | Fuse unpacking or select a native layout |

## Decision Framework

Select candidates against the binding constraint. Test weight formats for decode bandwidth, activation formats for large matrix work and KV formats for history capacity. Compare each path with the same model, workload, sampling policy and quality gate. Choose a rollout only when successful requests within deadline per unit cost improve and the previous artifact can still be restored.

## Is the Error in the File or the Kernel?

For weights $(0.12,-0.15,0.31,2.8)$ the file contains codes $(0,0,1,7)$ and scale 0.4. On input $(0,0,10,0)$ the floating-point model returns 3.1, the reference unpacker returns 4.0 and the GPU returns 0. Which difference can a smaller group fix?

::: details Check your reasoning

Rounding 0.31 to 0.4 explains the change from 3.1 to 4.0. A smaller group can help if it separates 0.31 from 2.8. Splitting into the two adjacent pairs above leaves them together and does nothing for this input.

The gap from 4.0 to 0 is unexplained by rounding. Test one nonzero input at a time and compare the unpacked codes, group offsets and scale loads before changing the format.

:::

## Key Takeaways

1. A bit width is incomplete without grouping, representation and execution details.
2. Calibration weights errors by the inputs a layer sees.
3. Reduced storage, lower latency and higher serving capacity require separate measurements.

## References

Compare the calibration objective with the format consumed by the device. The attention papers show where history adds another conversion path.

- [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323)

- [Lin et al., AWQ](https://arxiv.org/abs/2306.00978)

- [Xiao et al., SmoothQuant](https://arxiv.org/abs/2211.10438)

- [Ashkboos et al., QuaRot](https://arxiv.org/abs/2404.00456)

- [Liu et al., SpinQuant](https://arxiv.org/abs/2405.16406)

- [Liu et al., KIVI](https://arxiv.org/abs/2402.02750)

- [NVIDIA, Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)

- [An et al., ScaleShift](https://arxiv.org/abs/2612.20134)

- [LLM-QAT](https://arxiv.org/abs/2305.17888)

- [Attn-QAT](https://arxiv.org/abs/2603.00040)

---

## Related Chapters

- [Linear Algebra for LLMs](../23-llm-architecture/01-linear-algebra.md): why Gram matrices express the cost of rounding a direction
- [Adapter Training and Model Merging](../24-llm-training/07-adapters-and-merging.md): where merging a low-rank adapter adds a second rounding step
- [KV Cache Internals](02-kv-cache.md): how to account for scale storage and partial pages
- [GPU Kernels for Attention](03-gpu-kernels.md): when bandwidth savings expose conversion and reduction costs

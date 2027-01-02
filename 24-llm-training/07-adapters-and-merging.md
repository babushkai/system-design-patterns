# Adapter Training and Model Merging

## TL;DR

One team teaches a model to extract invoice totals. Another teaches the same base model to produce valid tool arguments. Each ships a small set of extra weights called an **adapter**. Both work alone. When the serving team averages the files, the tool calls break.

Check the arithmetic before retraining. An adapter can store a change as the product of two matrices. Averaging the matrices separately can erase the change, even when both adapters do exactly the same thing. We will build a tiny counterexample and use it to separate a faulty merge from tasks that genuinely interfere.

## Follow One Update Through the Layer

First try ordinary numbers. One file stores the pair $(2,3)$, the other $(-2,-3)$. Each adds $2\times3=6$ or $(-2)\times(-3)=6$ to a weight. Averaging the changes gives 6. Averaging the first numbers gives zero, and so does averaging the second numbers. Their product is zero. The two files agreed all along.

Why store a product at all? A full change to a 4,096 by 4,096 layer takes over 16 million entries. Low-rank adaptation (LoRA) sends a copy of the input through a narrow branch, say 16 numbers wide, and adds its result to the original output. Its two matrices need just $4096\times16+16\times4096=131{,}072$ entries. The narrowest width limits the rank of the change.

Use row-vector inputs $X\in\mathbb R^{n\times d}$ and a frozen matrix $W\in\mathbb R^{d\times h}$. A LoRA branch with rank budget $r$ adds two factors $A\in\mathbb R^{d\times r}$ and $B\in\mathbb R^{r\times h}$. With a constant scale $s$ and dropout disabled,

$$
Y=XW+s(XA)B,\qquad \Delta W=sAB.
$$

A library with weights stored as output by input often writes the update as $BA$. Inspect the actual contractions before exporting a checkpoint. Transposition also changes which dimensions a tensor-parallel worker owns. For a column split of $W$ in our convention, replicate $A$ and split $B$ across output columns. The replicated factor needs the sum of gradient contributions from all output shards exactly once.

The branch also gives us a cheap test of the training implementation. If we want the first prediction to match the base, which matrix should start at zero? Trace the gradient back from the output. Each factor's gradient contains the other factor.

Let $G=\partial\mathcal L/\partial Y$. The branch contributes

$$
\nabla_A\mathcal L=sX^\top GB^\top,\qquad
\nabla_B\mathcal L=s(XA)^\top G,\qquad
\nabla_X\mathcal L=G(W+sAB)^\top.
$$

Here the last expression includes the frozen path. Initialize $A$ randomly and $B$ to zero. The first forward pass should match the base, the first data gradient for $A$ is zero and the gradient for $B$ can be nonzero. Setting both factors to zero leaves both gradients at zero. These observations make a useful three-part smoke test before a long run. A decoupled weight decay can still move a nonzero factor whose data gradient is zero.

Standard LoRA often uses $s=\alpha/r$. Rank-stabilized LoRA uses $\alpha/\sqrt r$. At fixed $\alpha$, raising rank from 16 to 64 quarters the first scale and halves the second. Log scale, initialization, target modules and factor learning rates with each rank sweep. DoRA also separates magnitude from directional changes. Its effective weight includes a normalization step, so a plain additive exporter needs a separate implementation.

## Buy Capacity Where the Gradient Needs It

In the example decoder, query projections have shape 4,096 by 4,096 and value projections have shape 4,096 by 1,024. At rank 16 across 32 layers, adapting these two projections requires

$$
32\cdot16\left[(4{,}096+4{,}096)+(4{,}096+1{,}024)\right]
=6{,}815{,}744
$$

parameters. BF16 factors take 13 MiB. Under a training policy with a BF16 gradient, FP32 master weight and two FP32 moments in addition to the factors, the persistent trainable state is 104 MiB. The frozen base, saved inputs, temporary dequantization buffers and activations remain. Compare this with doubling rank or adding the key and output projections at rank 16. Both alternatives double the trainable count here but give different sets of reachable updates.

Run those two configurations with the same data order and supervised token budget. Evaluate the requested behavior, capabilities that must survive, and the distribution of per-layer output changes on held-out traffic. For a fused QKV projection, one rank-16 factor shared across all three outputs imposes a common input subspace. Three independently trained rank-16 branches have more freedom. A checkpoint converter that silently replaces them with one branch can lose rank before any quantization occurs.

## Keep the Training Base Reproducible

QLoRA trains high-precision adapters through a frozen quantized base. The original recipe uses a 4-bit NormalFloat codebook, quantized scale metadata and paged optimizers. Let $D(Q(W))=\widetilde W$ denote the actual reconstructed weights. The trained function uses $\widetilde W+\Delta W$. Loading the adapter on the original floating-point $W$ introduces a difference $W-\widetilde W$ even if the adapter was exported perfectly.

```mermaid
flowchart TD
    A["Frozen checkpoint"] --> B["Quantize and reconstruct"]
    B --> C["Fit adapter"]
    B --> D["Serve a separate branch"]
    C --> D
    C --> E["Fold into reconstructed weights"]
    B --> E
    E --> F["Quantize for deployment"]
    D --> G["Compare logits and tasks"]
    F --> G
```

Compare unmerged execution on the training base, a high-precision merge into that reconstructed base and the final packed deployment artifact. Use identical input IDs, positions and evaluation mode. The first comparison isolates layout, scale and rounding errors. The next exposes the extra quantization. Merging into the original base is a fourth candidate with its own evaluation. Keep the immutable source weights because repeatedly folding and subtracting deltas in low precision accumulates error.

## Merge Products Before Compressing Them

Return to the two adapters. Put their narrow branches side by side, then add the results with the intended weights. Writing the projections as blocks makes it easy to check that no input from the first branch passes through the second branch's output matrix. For a common base and compatible targets, include the scales and mixing weights in $c_1,c_2$.

$$
c_1A_1B_1+c_2A_2B_2
=\begin{bmatrix}A_1&A_2\end{bmatrix}
\begin{bmatrix}c_1B_1\\c_2B_2\end{bmatrix}.
$$

The rank is at most $r_1+r_2$. Averaging the factors separately would also introduce $A_1B_2$ and $A_2B_1$. These unwanted terms explain the vanished update in the opening example. More generally, a change of basis inside a branch can alter both factors without changing their product. Comparing the raw factors by cosine can therefore mislead you.

To return to a smaller rank without materializing a huge dense update, write the concatenated factors as $U,V$. Compute thin QR decompositions $U=Q_uR_u$ and $V^\top=Q_vR_v$. Take an SVD of the small core $R_uR_v^\top$, keep $k$ directions and map its singular vectors back through the two orthonormal bases. For two rank-16 branches on a 4,096-square projection, the core is only 32 by 32. Split the retained singular values between the two new factors and account for the runtime's scale once.

```text
Qu, Ru = thin_qr(concatenate_columns(A1, A2))
Qv, Rv = thin_qr(transpose(stack_rows(c1 * B1, c2 * B2)))
L, sigma, Rt = svd(Ru @ transpose(Rv))
root = diag(sqrt(sigma[:k]))
new_A = Qu @ L[:, :k] @ root
new_B = root @ Rt[:k, :] @ transpose(Qv)
return adapter(new_A, new_B, scale=1)
```

This truncation minimizes Frobenius error in the summed weight. For output error on examples $X$, a discarded update $E$ costs $\operatorname{tr}(E^\top X^\top X E)$. A rare workflow may need a direction with a small singular value. Score error per workflow and inspect final task behavior after all layers interact. Recent work explores learning shared subspaces before merging and using activation Gram matrices to limit interference. Compare both against the exact higher-rank sum to locate where quality was lost.

## Separate Arithmetic From Policy

Task arithmetic adds differences from a common ancestor. TIES trims small changes, elects a sign and merges aligned entries. Such rules can resolve destructive cancellation in some weights. They cannot decide whether a refund workflow should ever inherit an unrelated adapter's permissions. Keep authorization outside the weights and separate adapters when their behavior or deployment rights must remain isolated.

For a proposed merger, evaluate four columns on every task family. Include the base, the correct dedicated adapter, the uncompressed weighted sum and the deployable candidate. Also test ambiguous prompts and mixed-task sessions. If the exact sum already fails, spending more rank on a faithful approximation of that sum will not solve the behavioral conflict. If only the packed candidate fails, inspect the conversion path first.

## Failure Modes

| Symptom | Evidence to collect | First action |
|---|---|---|
| Training starts with different logits from the base | Compare the effective update and template on step zero | Check initialization, scaling and base revision |
| One shard learns while others drift | Compare replicated-factor gradients with a single-device step | Correct the reduction group and normalization |
| Merging identical adapters erases the change | Negate both factors of one copy | Combine products with their explicit coefficients |
| Outputs change after swapping tenants | Replay the same prompt with a cold cache for each adapter | Bind prefix state and execution handles to the effective weights and scope |

## Decision Framework

Keep independent branches for sparse demand, frequent updates and independent rollback. Consider folding one stable adapter into a dedicated model when its traffic justifies a replica and a compatible kernel removes branch overhead. Combine adapters only after a common-base check, an explicit behavior policy and a per-task regression gate. Compare useful completions per accelerator-hour including load misses, batch fragmentation and the cost of restoring the previous artifact.

## Which Version Broke the Tool Calls?

Your current production adapter produces 198 valid tool calls on 200 requests. You replay the same requests with three candidates. The exact weighted merge produces 198, the lower-rank version 197 and the four-bit serving artifact 161. The release requires 195. What would you serve and what comparison would you run first?

::: details Check your reasoning

Keep serving the verified dedicated adapter while investigating. The first large drop is between the lower-rank weights and the packed artifact. Run both on identical token IDs and compare the packed implementation with a high-precision calculation using the unpacked weights.

If those two agree, measure the representation loss against the pre-quantization model. If they disagree, inspect the kernel, scales and layout. Passing the valid-call count alone would still leave the extracted amounts untested.

:::

## Key Takeaways

1. Zero-initialized factors give a predictable gradient test.
2. An exact sum of low-rank maps may require a higher rank.
3. Evaluate composition, compression and deployment conversion separately.

## References

Check the factor convention in the original adaptation papers. Compare the merging studies on their treatment of rank and the calibration distribution.

- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)

- [Dettmers et al., QLoRA](https://arxiv.org/abs/2305.14314)

- [Kalajdzievski, Rank Stabilization for LoRA](https://arxiv.org/abs/2312.03732)

- [Liu et al., DoRA](https://arxiv.org/abs/2402.09353)

- [Ilharco et al., Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089)

- [Yadav et al., TIES-Merging](https://arxiv.org/abs/2306.01708)

- [He et al., Compress then Merge](https://arxiv.org/abs/2606.03723)

- [Aharoni and Wolf, Implicit Orthogonal Routing in LoRA Merging](https://arxiv.org/abs/2612.16644)

- [Sheng et al., S-LoRA](https://arxiv.org/abs/2311.03285)

---

## Related Chapters

- [Linear Algebra for LLMs](../23-llm-architecture/01-linear-algebra.md): how an activation Gram matrix weights discarded directions
- [Fine-Tuning Patterns](../17-llm-systems/07-fine-tuning-patterns.md): when a task warrants modifying the model in the first place
- [Quantization for Inference](../25-inference-runtime/07-model-quantization.md): what a second quantization pass can do to a small update
- [Inference Engine Architecture](../25-inference-runtime/04-inference-engines.md): how adapter residency changes batching and capture choices

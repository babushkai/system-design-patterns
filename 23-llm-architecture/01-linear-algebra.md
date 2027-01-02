# Linear Algebra for LLMs

## TL;DR

A team shrinks a layer and keeps 99% of its squared weight. On one class of requests, the layer now returns zero. Both results can be right. The weights tell you what the layer can do. The inputs tell you which parts of it people use.

To review the change, measure how much the **output** moves on each task you care about. We will do that first with two numbers, then with a feature Gram matrix that lets us test many candidate layers on the same traffic.

**Reading Part 23.** To follow a message through the model, start with [tokens and embeddings](03-tokenization-embeddings.md), then trace [one Transformer block](02-transformer-internals.md), [what attention remembers](04-modern-attention.md) and [whether the answer uses that memory](05-long-context.md).

**Go deeper.** Stay here for compression. For other designs, choose [routed experts](06-mixture-of-experts.md), [images and audio](07-multimodal-models.md) or [recurrent and diffusion models](08-alternative-architectures.md).

## What Did Compression Remove?

A layer takes two numbers. It multiplies the first by ten and passes the second through. To make the layer cheaper, keep only the first path. Its share of the squared weights is $10^2/(10^2+1^2)=100/101$. Try a request that uses each path.

| Input | Original output | Compressed output | Squared output error |
|---|---|---|---:|
| $(1,0)$ | $(10,0)$ | $(10,0)$ | 0 |
| $(0,100)$ | $(0,100)$ | $(0,0)$ | 10,000 |

The error on any input $(a,b)$ is easy to price. The missing output is $(0,b)$, so add up $b^2$ over the sample. If compression changes both paths, we may also need the sum of $a^2$ and the sum of $ab$. Those three numbers are the distinct entries of a two-feature Gram matrix.

## Read the Axes Before the Values

Write one row per token. Stack $n$ rows of $d$ features into a matrix $X$. A projection is a learned linear map $W$ that turns each row into $h$ output features, so $Y=XW$ has shape $n\times h$. Many libraries store $W$ transposed. Check which axis the code sums over, especially for a square matrix where either orientation fits.

Multiplying $X^\top X$ pairs **columns**. Entry $(i,j)$ sums the product of features $i$ and $j$ over all tokens. Multiplying $XX^\top$ pairs **rows** and asks which tokens point in similar directions. In the opening example it is the columns we need.

Take three states with two features.

$$
X=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix},\quad
XX^\top=\begin{bmatrix}1&0&1\\0&4&4\\1&4&5\end{bmatrix},\quad
X^\top X=\begin{bmatrix}2&2\\2&8\end{bmatrix}.
$$

Read the bottom-right entry of $X^\top X$. Removing the second path would cost $0^2+2^2+2^2=8$ in squared output error for these three rows. Now read the third row of $X$. It is the sum of the first two, so the three token vectors contain only two independent directions. That count is the **rank**.

The row Gram matrix $G=XX^\top$ contains pairwise inner products. Diagonal entries are squared lengths. Off-diagonal entries mix alignment and magnitude. Add the first two rows of $X$ and subtract the third. Writing those coefficients as $a=(1,1,-1)^\top$ gives $X^\top a=0$. For any real vector $a$ of row coefficients,

$$
a^\top G a=\|X^\top a\|_2^2\ge 0.
$$

A squared length cannot be negative. This property makes $G$ **positive semidefinite**. Our particular $a$ gives zero even though its entries are nonzero, so $G$ has no inverse. Whenever $n>d$, some combination like this exists. A standard Cholesky factorization needs a positive definite input, so the dimensions alone can explain why it fails.

In both products the diagonal entries add to 10, a quantity called the **trace**. Both have nonzero eigenvalues $5\pm\sqrt{13}$. Only the $3\times3$ matrix has an extra zero. If a dashboard reports three independent directions, inspect its tolerance and numerical precision.

```mermaid
flowchart TD
    X["States · 3 × 2"] -->|Compare rows| G["Token Gram · 3 × 3"]
    X -->|Compare columns| H["Feature Gram · 2 × 2"]
    G --> Z["Two positive eigenvalues"]
    H --> Z
```

For cosine similarity divide each nonzero row by its length first. Zero vectors need an explicit policy. For sample covariance subtract the column means first and divide the feature product by $n-1$ for $n>1$. Centering removes the shared direction induced by a common mean. It can change a claim about collapse. Compare raw norms, centered variation and normalized alignment on the same tokens, excluding padding.

### Why attention scores behave differently

Even in self-attention, $Q=XW_Q$ and $K=XW_K$ usually use different projections. The unmasked score matrix $XW_QW_K^\top X^\top$ need not be symmetric. For one-dimensional queries $(1,2)^\top$ and keys $(3,4)^\top$, the two off-diagonal entries are 4 and 6. A triangular mask then forbids one direction, and a row softmax divides by a different denominator on each row. A kernel that mirrors a computed triangle to save work would silently change the model. Causal attention can skip the future triangle because of the mask.

## Which Rank Matters?

In the example above, replace both occurrences of 2 in $X$ with the same number $b$. Predict the rank as $b$ approaches zero. At $b=0.1$ there are still two independent directions, although the second feature contributes just $2b^2=0.02$ to the trace. At zero only one direction survives. We need a way to describe how concentrated the signal was *before* a direction disappeared.

Write the thin singular value decomposition as $X=U\Sigma V^\top$. The columns of $U$ and $V$ are orthonormal. Substitution gives $XX^\top=U\Sigma^2U^\top$ and $X^\top X=V\Sigma^2V^\top$. The spectral norm is the largest singular value. The squared Frobenius norm is the sum of their squares. Their ratio $\|X\|_F^2/\|X\|_2^2$ is the stable rank for a nonzero matrix. The example has stable rank about 1.16 despite algebraic rank two. One dominant direction and an exactly missing direction call for different investigations.

<GramExample />

Keeping the largest $r$ singular values of $W$ minimizes the unweighted squared reconstruction error among rank-at-most-$r$ matrices. The discarded sum $\sum_{i>r}\sigma_i^2$ is the price in that metric. For a candidate $\widehat W$, substitute $E=W-\widehat W$ into the error that the next layer sees.

$$
\|XE\|_F^2=\operatorname{tr}(E^\top X^\top X E).
$$

Here $E$ is the change in the weights and $XE$ is the change in the outputs. In our two-path layer $E$ has a single 1 at the bottom right. Multiplying by $E$ on each side selects exactly the entry we read by hand. The trace adds the error across output features. Compute it separately for each important task. When the original output is close to zero, report absolute error as well. Finally replay complete requests, since later layers can amplify or undo a local error.

A rank-16 update to a $4096\times4096$ weight uses $2\cdot4096\cdot16=131{,}072$ learned factor entries against 16,777,216 dense entries. LoRA learns the **change** to the weight. A full-rank base can coexist with a low-rank update. The parameter saving alone says little about activation memory, an extra kernel launch or the quality of merging into a quantized base.

## Compute a Statistic Without Saving the Activations

Suppose a calibration job observes 32,768 tokens of width 4,096. A full FP32 token Gram consumes 4 GiB. The feature Gram consumes 64 MiB. If only a scalar output error is required for one candidate, accumulate $\|X_bE\|_F^2$ per batch instead. If many candidates share the same inputs, a single feature statistic may amortize its construction.

```text
C = zeros(d, d, fp32)
s = zeros(d, fp32)
count = 0
for batch in calibration:
    X = valid_rows(batch).to(fp32)
    C += transpose(X) @ X
    s += sum_rows(X)
    count += rows(X)
C, s, count = all_reduce_sum(C, s, count)
require count > 1
cov = (C - outer(s, s) / count) / (count - 1)
```

This assumes disjoint row partitions with the same feature order. A replica that processes the same examples doubles their weight. A column-sharded team that sums local feature Grams omits cross-shard terms and can even return plausible numbers with the wrong dimensions. For a column partition $X=[A\ B]$, the **row** product is additive, $AA^\top+BB^\top$. To assemble the feature product you also need $A^\top B$ and its transpose. Choose the partition and the statistic together.

The simple covariance formula loses precision when variance is tiny relative to the mean. Merge centered batch statistics instead. For means $\mu_a,\mu_b$, counts $a,b$ and centered sums of outer products $S_a,S_b$, add the correction $\frac{ab}{a+b}(\mu_b-\mu_a)(\mu_b-\mu_a)^\top$ to $S_a+S_b$. Test against a direct, centered FP64 computation on a small sample. Treat calibration statistics as derived data with the same access boundaries as their source.

## Numerical Limits

Forming a Gram squares the ratio of largest to smallest nonzero singular value. A ratio of $10^4$ becomes $10^8$. In FP32 the small eigenvalue may be comparable to roundoff on the scale of the largest. Casting a rounded product to FP64 afterwards cannot restore the lost bits. Use a direct SVD on a tractable sample for rank decisions. A diagonal shift improves conditioning for a solve but deliberately changes the operator. Record its scale relative to the spectrum.

For an optimizer, repeated matrix polynomials can reuse a smaller square product. The benefit depends on aspect ratio, accumulation error and communication. A successful rank diagnostic on activations does not establish that the same precision is safe for iterating on momentum.

## Failure Modes

| Observation | Discriminating check | Response |
|---|---|---|
| Similarities jump after a batch change | Compare counts, padding and per-row norms before normalization | Restore the valid-token mask and cohort weighting |
| Negative eigenvalues appear | Compare their magnitude with the matrix norm and a high-precision reference | Recompute before projecting away a material negative mode |
| Low reconstruction error, severe task loss | Slice $XE$ by language, position and input norm | Increase rank selectively or keep sensitive layers dense |
| Single-worker and distributed spectra disagree | Replay one tiny matrix split along each axis | Fix duplicated samples or missing cross terms |

## Decision Framework

Start with the decision the measurement will change. Use dot products for alignment, centered statistics for variation and a direct factorization when small singular values determine rank. For a compression release, keep the same held-out inputs, vary one layer at a time and set a task-specific regression limit before examining the candidates. Revert to the original weights when the worst critical cohort fails even if the global norm improves.

## Would You Ship the Smaller Layer?

The original layer returns $(10a,b)$ for input $(a,b)$. The smaller layer returns $(10a,0)$. Replay 9,999 copies of $(1,0)$ and one copy of $(0,100)$. A release gate allows up to 2% total squared output error relative to the original squared output. The rare request is a required task. Does the gate pass, and what would you change before release?

::: details Check your reasoning

The original squared output sums to $9{,}999\times100+10{,}000=1{,}009{,}900$. The error is 10,000, about 0.99%. The aggregate passes. The rare task loses 100% of its layer output.

Hold the change until that task passes a separate end-to-end test. If it fails, keep this layer intact or restore the missing direction. The aggregate alone cannot decide whether the final answer survived.

:::

## Key Takeaways

1. Compare columns to measure which features an input sample uses. Compare rows to study relationships between tokens.
2. A small discarded weight can carry the whole output of a particular request. Check each critical task.
3. For one candidate, measure the output error directly. For many candidates, reuse the feature Gram if its size and precision allow it.

## References

Use the attention paper to compare two projected spaces and the optimizer implementation to see when symmetry really applies.

- [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762)

- [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)

- [Gupta et al., Shampoo](https://arxiv.org/abs/1802.09568)

- [Dao AI Lab, Gram Newton-Schulz](https://github.com/Dao-AILab/gram-newton-schulz)

---

## Related Chapters

- [Transformer Internals](02-transformer-internals.md): how projections and residuals carry an error to the logits
- [Tokenization and Embeddings](03-tokenization-embeddings.md): why the geometry of an embedding depends on the token population
- [Optimizers for Language Models](../24-llm-training/03-optimizers.md): where an optimizer can reuse a small symmetric product
- [Fine-Tuning Patterns](../17-llm-systems/07-fine-tuning-patterns.md): when a low-rank update is worth serving separately
- [Quantization for Inference](../25-inference-runtime/07-model-quantization.md): why two rounded matrices with the same error norm can behave differently

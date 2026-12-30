# Linear Algebra for LLMs

## TL;DR

A team proposes to compress a projection because the first 64 singular values explain 99% of its squared weight norm. Ask for the error on the inputs that will actually reach that layer. A small direction in weight space can carry almost the entire output of a rare but important request.

Three products answer different questions. $XX^\top$ compares observations, $X^\top X$ compares features, and $QK^\top$ scores queries against keys. Choosing the axes determines what you can infer, how much memory to reserve and which workers must communicate.

## Read the Axes Before the Values

Use row vectors. At a particular layer, stack $n$ token states of width $d$ into $X\in\mathbb R^{n\times d}$. A projection $W\in\mathbb R^{d\times h}$ produces $Y=XW$. Many libraries store the weight transposed. Check the contraction in the forward pass before assigning a name to an axis. A square weight can hide a transpose bug through every shape assertion.

The row Gram matrix $G=XX^\top$ contains pairwise inner products. Diagonal entries are squared lengths. Off-diagonal entries mix alignment and magnitude. For any real vector $a$,

$$
a^\top G a=\|X^\top a\|_2^2\ge 0.
$$

This proves positive semidefiniteness. It also tells us exactly when $G$ is singular. Any nonzero combination of rows that sums to zero gives a null vector. For $n>d$ such a combination always exists. A failed Cholesky factorization of this matrix can be the expected result of the dimensions alone.

Take three states with two features.

$$
X=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix},\quad
XX^\top=\begin{bmatrix}1&0&1\\0&4&4\\1&4&5\end{bmatrix},\quad
X^\top X=\begin{bmatrix}2&2\\2&8\end{bmatrix}.
$$

The third row is the sum of the first two. Both products have trace 10 and nonzero eigenvalues $5\pm\sqrt{13}$. Only the larger one has an extra zero. If a dashboard reports three independent directions from these rows, inspect its tolerance and dtype before blaming the model.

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

Write the thin singular value decomposition as $X=U\Sigma V^\top$. The columns of $U$ and $V$ are orthonormal. Substitution gives $XX^\top=U\Sigma^2U^\top$ and $X^\top X=V\Sigma^2V^\top$. The spectral norm is the largest singular value. The squared Frobenius norm is the sum of their squares. Their ratio $\|X\|_F^2/\|X\|_2^2$ is the stable rank for a nonzero matrix. The example has stable rank about 1.16 despite algebraic rank two. One dominant direction and an exactly missing direction call for different investigations.

<GramExample />

Keeping the largest $r$ singular values of $W$ minimizes the unweighted squared reconstruction error among rank-at-most-$r$ matrices. The discarded sum $\sum_{i>r}\sigma_i^2$ is the price in that metric. For a candidate $\widehat W$, substitute $E=W-\widehat W$ into the error that the next layer sees.

$$
\|XE\|_F^2=\operatorname{tr}(E^\top X^\top X E).
$$

The feature Gram weights each error direction by its observed energy. Let $W=\operatorname{diag}(10,1)$ and drop the second coordinate. The relative squared Frobenius error in the weight is $1/101$. An input $(0,100)$ loses all of its output. Even a representative aggregate can conceal this if these requests are rare. Compare relative output errors by task and inspect absolute error near zero. Recheck end-to-end decisions after residual paths, normalization and sampling.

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

## Key Takeaways

1. A Gram matrix carries the identity of the axis you compared. Its shape alone can predict singularity.
2. The activation distribution determines how weight errors reach the next layer.
3. Smaller products save space only when their semantics, sharding and numerical precision match the question.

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

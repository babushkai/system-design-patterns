# Optimizers for Language Models

## TL;DR

Changing the optimizer changes the meaning of a shard. AdamW can update most entries from their local gradients and moments once global operations such as clipping are complete. A matrix optimizer may need information from every column of a logical weight. Running it independently on each shard can converge smoothly to a different result.

Start from the update you intend to compute. Decide how to partition a fused weight, where to accumulate statistics and which errors are acceptable in the matrix iteration. Only then compare time to a fixed validation target, including communication and recovery.

## The Coordinate-Wise Baseline

Let $g_t$ be the globally reduced gradient after the specified clipping policy. Adam maintains two exponential averages, initialized to zero,

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
$$

All products here are elementwise. With $\widehat m_t=m_t/(1-\beta_1^t)$ and the analogous second-moment correction, AdamW applies

$$
W_t=(1-\eta_t\lambda)W_{t-1}
-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
$$

On the first nonzero scalar gradient the corrected moments give a step close to $\eta_t$ times its sign when $\epsilon$ is small relative to its magnitude. Adding an L2 penalty to the gradient instead would feed it through both moments. Decoupled decay keeps shrinkage independent of that adaptive division. The total shrinkage in the absence of gradient updates still depends on the entire rate schedule through $\prod_t(1-\eta_t\lambda)$.

A 4,096 by 11,008 weight has 45,088,768 entries. Two FP32 moments consume 344 MiB for that weight alone. A separate FP32 master weight adds 172 MiB. Include the step counter, per-group hyperparameters and any scaling state in a restart test. Losing the step while retaining moments corrupts the bias correction.

## What Shampoo Learns Across Steps

For a matrix gradient $G_t\in\mathbb R^{m\times n}$, a basic Shampoo formulation accumulates

$$
L_t=\epsilon I+\sum_{s\le t}G_sG_s^\top,\qquad
R_t=\epsilon I+\sum_{s\le t}G_s^\top G_s.
$$

A two-axis update uses $L_t^{-1/4}G_tR_t^{-1/4}$. The left factor mixes rows and the right factor mixes columns. For a diagonal gradient history, each side contributes an inverse fourth root of a sum of squares. Together they produce inverse square-root scaling on the diagonal. Off-diagonal statistics let the preconditioner react to correlated directions.

Storage for the two full FP32 statistics alone is $4(m^2+n^2)$ bytes. For the weight above this is about 526 MiB, before storing inverse roots or eigensolver workspace. Blocking reduces memory and root-computation cost but removes correlations across blocks. Reusing an old root for several steps moves expensive work off the common path. Measure the age of the applied factor and time spent waiting for refreshes. Record how a failed root computation falls back and whether all replicas make the same choice.

## What Muon Does to Momentum

Muon applies a matrix transformation to a momentum direction. The exact momentum convention, Nesterov lookahead, weight decay, update scaling and polynomial coefficients vary by implementation. For a real matrix $M$ with compact SVD $U\Sigma V^\top$ over its positive singular values, the idealized polar direction is $UV^\top$. Each nonzero singular value becomes one. A zero direction remains zero under an odd polynomial.

This is different from tracking a long history of gradient outer products. The Gram matrix used below describes the **current normalized direction**. If the matrix is wide and full row rank, the polar factor has orthonormal rows. For rank deficiency the row product is a projector on the supported subspace. Requiring an identity matrix would flag correct behavior as failure.

A direct SVD at every update is expensive. To see the iteration, orient the matrix so $m\le n$, normalize $X_0=M/\|M\|_F$ for nonzero $M$, and take the cubic Newton-Schulz step

$$
X_{i+1}=\tfrac12(3I-X_iX_i^\top)X_i.
$$

A singular value $s$ evolves as $s(3-s^2)/2$. For $M=\operatorname{diag}(4,3)$, normalization gives 0.8 and 0.6. After one step they are 0.944 and 0.792. After three they are approximately 0.99997 and 0.99464. A tiny singular value initially grows by only about 1.5 per step. A fixed short iteration can leave it far from one.

Practical Muon variants use higher-order polynomials, sometimes with coefficients that vary by iteration. They target a useful update in a limited number of products and need not converge to the exact polar factor. Validate against the same finite polynomial before comparing to an SVD. The cubic example is a reference for understanding the algebra.

## Gram Newton-Schulz on a Wide Matrix

Write one iteration as $X_{i+1}=P_i(G_i)X_i$ where $G_i=X_iX_i^\top$. A quintic step on $X$ uses a quadratic $P_i(G)=a_iI+b_iG+c_iG^2$. Substitute into the next Gram,

$$
G_{i+1}=P_i(G_i)G_iP_i(G_i)^\top.
$$

Accumulate a left transformation $A_0=I$, $A_{i+1}=P_i(G_i)A_i$. In exact arithmetic $X_i=A_iX_0$. Form the large rectangular product at the end of a segment of iterations. The intermediate operations now involve $m\times m$ matrices.

```mermaid
flowchart TD
    X["Wide direction X"] --> G["Form small Gram"]
    G --> P["Evaluate polynomial P"]
    P --> A["Accumulate transform"]
    P --> H["Update Gram"]
    H -->|Next iteration| P
    A --> Y["Apply transform to X"]
    X --> Y
```

```text
if norm_fro(M) == 0: return zeros_like(M)
X, undo = orient_wide(M / norm_fro(M))
for segment in coefficient_segments:
    G = X @ transpose(X)
    I = identity(rows(X))
    A = I
    for a, b, c in segment:
        P = a * I + b * G + c * (G @ G)
        A = P @ A
        G = P @ G @ transpose(P)
    X = A @ X
return undo(X)
```

The final Gram in each segment can be skipped. This clear version also leaves symmetric-kernel opportunities unused. For $m=1024,n=8192$, a dense product forming $XX^\top$ costs $2m^2n=17{,}179{,}869{,}184$ operations, about 17.18 billion. An $m\times m$ product costs about 2.15 billion. Several square products replace work on the wide matrix, but forming and applying the transform still costs two wide products per segment. For a square matrix the shape advantage disappears.

In finite precision the independently updated $G$ can drift from $(AX_0)(AX_0)^\top$. Cancellation, low-precision accumulation and nearly dependent rows can make the drift large. A restart materializes the current rectangular iterate and reconstructs its Gram. It keeps progress while spending more bandwidth. The [Gram Newton-Schulz implementation](https://github.com/Dao-AILab/gram-newton-schulz) exposes restart tuning. Treat the choice as dependent on polynomial, aspect ratio and precision. Compare update direction cosine, relative Frobenius error and singular-value response on actual momentum samples.

### Check a restart against direct iteration

The following Python example runs the cubic iteration three times on a matrix with two deliberately correlated rows. The direct path updates the rectangular matrix every step. The Gram path reconstructs it after the second step, then finishes the third step from that new base.

```python
from math import sqrt

def mul(a, b):
    return [[sum(x*y for x, y in zip(row, col))
             for col in zip(*b)] for row in a]

def gram(x):
    return mul(x, list(zip(*x)))

def polynomial(g):
    return [[(3*(i == j) - value)/2 for j, value in enumerate(row)]
            for i, row in enumerate(g)]

m = [[3, 1, 0], [1, 2, 1]]
norm = sqrt(sum(v*v for row in m for v in row))
x = [[v / norm for v in row] for row in m]
direct, g, a = x, gram(x), [[1, 0], [0, 1]]
for step in range(3):
    direct = mul(polynomial(gram(direct)), direct)
    p = polynomial(g)
    a = mul(p, a)
    g = mul(mul(p, g), list(zip(*p)))
    if step == 1:
        x = mul(a, x)
        g, a = gram(x), [[1, 0], [0, 1]]

merged = mul(a, x)
error = max(abs(u-v) for r, s in zip(direct, merged)
            for u, v in zip(r, s))
print(error)
assert error < 1e-12
```

The tolerance applies to these inputs in ordinary Python floating point. Remove the restart block and compare again. In production, repeat with real shapes and rounding at every storage boundary. A restart must reset $A$ to the identity because the new base already includes both preceding updates.

## Preserve the Logical Matrix Across Ranks

If $X=[X_1\ X_2]$ is column-sharded, compute the global squared norm with a sum reduction and form $G=X_1X_1^\top+X_2X_2^\top$ with another reduction. Every rank can then run the same square iteration and apply its $A$ to local columns. For 1,024 rows the FP32 Gram payload is 4 MiB per full matrix before collective algorithm factors. Avoid redundant reductions by deriving the norm from the trace of the unnormalized Gram when precision and range permit.

A one-row example exposes the local-normalization bug. The polar direction of $[3,4]$ is $[0.6,0.8]$. Normalizing the two shards separately produces $[1,1]$. A scalar learning-rate adjustment cannot fix their relative weights. Row sharding may require another orientation, redistribution or access to cross-rank terms. Flattening arbitrary parameters into one optimizer buffer loses these boundaries. Preserve metadata for each logical projection, including the decision to split a fused QKV matrix.

[DMuon](https://arxiv.org/abs/2606.27153) explores distributing matrix updates within existing training pipelines. Compare the implementation's actual partition, communication and overlap with a full-matrix reference. A reported overhead on one topology does not tell you how many small collectives fit between your backward pass and the next forward pass.

## Failure Modes

| Symptom | Isolate | Corrective action |
|---|---|---|
| Loss changes with tensor-parallel degree | Compare one identical gradient on one and many ranks | Restore global statistics and logical matrix boundaries |
| NaNs on nearly repeated rows | Trace norms and Gram drift by iteration in FP32 | Increase accumulation precision, shorten segments or use a direct update |
| Fast steps, slower convergence | Plot update-to-weight RMS and validation by device-hour | Retune rate, decay and group scaling under matched budgets |
| Regression only after restart | Compare counters, moment buffers and factor age | Restore optimizer metadata and synchronize fallback state |

## Decision Framework

Keep AdamW as a measured baseline. Test matrix methods on designated hidden matrices and document the separate policy for embeddings, output head, vectors and biases. For each optimizer allocate a comparable tuning budget. Report validation quality at equal tokens and time to target, peak memory, communication on the critical path and the cost of a failed trial. Require one-step equivalence across supported shard layouts and a multi-step restart before increasing scale.

## Key Takeaways

1. Shampoo accumulates correlations over time. Gram Newton-Schulz reuses a square product within one update.
2. The practical speedup depends on matrix shape, precision, restarts and collective placement.
3. Logical matrix boundaries are optimizer state. A repartition that changes them can change the algorithm.

## References

The papers specify update rules. Check the implementations for coefficient schedules, parameter groups and restart behavior.

- [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980)

- [Loshchilov and Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)

- [Gupta et al., Shampoo](https://arxiv.org/abs/1802.09568)

- [Jordan et al., Muon reference implementation](https://github.com/KellerJordan/Muon)

- [Liu et al., Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)

- [Amsel et al., The Polar Express](https://arxiv.org/abs/2505.16932)

- [Dao AI Lab, Gram Newton-Schulz](https://github.com/Dao-AILab/gram-newton-schulz)

- [Chen et al., DMuon](https://arxiv.org/abs/2606.27153)

---

## Related Chapters

- [Linear Algebra for LLMs](../23-llm-architecture/01-linear-algebra.md): why singular values and Gram eigenvalues have different conditioning
- [Pretraining at Scale](01-pretraining.md): where the learning-rate horizon enters model selection
- [Training Efficiency and Numerical Stability](04-training-efficiency.md): which precision and sharding decisions change update quality
- [Distributed Training Internals](../16-ml-systems/15-distributed-training-internals.md): how optimizer ownership changes the collective schedule
- [Diagnosing Training Instability](08-training-stability.md): how to tell an abnormal update from a large gradient

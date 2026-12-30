# Transformer Internals

## TL;DR

A converted checkpoint produces the right first token and diverges on the second. Start by feeding both implementations the same continuation. Compare the logits from a full forward pass with those from a cached prefix plus one forced token. That single test separates a broken incremental path from a model that was already different before caching.

This chapter follows a dense, decoder-only, pre-normalized Transformer. It gives the tensor shapes, operation counts and invariants needed to review a checkpoint conversion. The original encoder-decoder Transformer and variants that normalize after the residual addition make different choices.

## A Decoder You Can Account For

Use an illustrative model throughout these chapters. It has 32 layers, width $d=4096$, 32 query heads, eight key/value heads of width 128, feed-forward width $f=11008$, a vocabulary of 65,536 and tied input and output weights. Omit biases. These are design inputs for arithmetic, independent of any vendor checkpoint.

For a batch of $B$ sequences each containing $T$ tokens, the embedding lookup returns $X$ of shape $[B,T,d]$. A block carries this residual stream forward. Two branches read a normalized copy and add their results back to the stream.

$$
H=X+\operatorname{Attention}(\operatorname{RMSNorm}_1(X)),\qquad
Y=H+\operatorname{MLP}(\operatorname{RMSNorm}_2(H)).
$$

```mermaid
flowchart TD
    X["Residual X"] --> A["RMSNorm · attention"]
    X --> H["Add to X"]
    A --> H
    H --> F["RMSNorm · gated MLP"]
    H --> Y["Add to H"]
    F --> Y
```

For one token, $\operatorname{RMSNorm}(x)_i=\gamma_i x_i/\sqrt{d^{-1}\sum_j x_j^2+\epsilon}$. The learned scale has one entry per feature. The mean stays in the signal. Moving $\epsilon$ outside the square root changes small activations. Accumulate squares in adequate precision. In FP16 a single component of magnitude 300 overflows when squared even though the normalized result could be small.

The residual connection gives the backward pass a direct term. For $y=x+F(x)$ the Jacobian is $I+J_F$. This helps gradients propagate through depth, but products of these Jacobians can still amplify errors. Track residual RMS and each branch's output RMS by layer, including the ratio of the two. A global gradient norm often misses a single branch that contributes almost nothing.

### More than one residual stream

Some architectures widen the path that bypasses a block. For one token let $H$ have $n$ rows of width $d$. A pre-mix reads a weighted combination of the rows into a width-$d$ layer. A post-mix distributes its output back to the streams. A separate $n\times n$ matrix $R$ mixes the bypass, giving a schematic update $H'=RH+bF(a^\top H)$ for column vectors $a,b$ of length $n$.

[Manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880) constrain the residual mixing toward doubly stochastic matrices using a finite Sinkhorn-Knopp iteration. For an exact nonnegative doubly stochastic $R$, every output row of $RH$ is a convex combination and the sum of the rows is preserved. Products of such matrices retain both properties. These guarantees concern the bypass. The learned branch still changes the sum, and input-dependent routing contributes to the Jacobian.

With two streams and $R$ having rows $(0.9,0.1)$ and $(0.1,0.9)$, the mean survives and the difference shrinks by a factor of 0.8 per application. Ten such applications leave about 11% of the original difference without new writes. A matrix close to the identity can still change information across depth. [An analysis of trained streams](https://arxiv.org/abs/2609.05309) motivates measuring read and write selectivity separately from bypass mixing. Log row and column sum errors, changes in stream differences and extra residual traffic. Four BF16 streams at 8,192 positions and width 4,096 occupy 256 MiB for one sequence at a single boundary. The single-stream count is 64 MiB.

## Follow One Attention Head

Flatten batch and time for the linear projections, then split the projected axis into heads. The attention kernel must recover sequence boundaries before mixing positions.

| Projection | Weight shape | Output per token |
|---|---|---|
| Query | $4096\times4096$ | 32 vectors of 128 |
| Key | $4096\times1024$ | 8 vectors of 128 |
| Value | $4096\times1024$ | 8 vectors of 128 |
| Output | $4096\times4096$ | 1 vector of 4,096 |

Head $h$ uses KV head $\lfloor h/4\rfloor$ with zero-based contiguous grouping. A checkpoint may interleave groups within a fused QKV weight. A flat split into three equal chunks is already wrong for these shapes. Record the mapping from serialized offsets to logical heads, including the rotary coordinate order.

Apply rotary position transforms to queries and keys. For query position $i$, score the allowed keys $j$ in the same example, including $i$ and excluding future positions. With $g$ denoting the KV group,

$$
s_{ij}=\frac{q_{i,h}^\top k_{j,g}}{\sqrt{128}},\quad
p_{ij}=\frac{\exp(s_{ij}-m_i)}{\sum_{k\in A_i}\exp(s_{ik}-m_i)},\quad
o_{i,h}=\sum_{j\in A_i}p_{ij}v_{j,g}.
$$

Here $A_i$ is the allowed set and $m_i$ its maximum score. Under independent zero-mean unit-variance components, the dot product has variance 128. Scaling controls the typical logit magnitude under that approximation. Subtracting the maximum avoids exponential overflow. Neither operation defines an empty row. Skip padded queries or explicitly define their output and exclude them from the loss.

A two-key check is enough to catch several layout bugs. After scaling, let the scores be $(0,\log 3)$ and one value coordinate be $(2,10)$. The weighted result is $0.25\cdot2+0.75\cdot10=8$. Mask the second key and it becomes 2. Repeat with distinct values in adjacent KV groups to catch accidental broadcasting.

## Where the Parameters Go

A SwiGLU branch projects the same input twice. With elementwise multiplication $\odot$ and $\operatorname{SiLU}(u)=u/(1+e^{-u})$,

$$
\operatorname{MLP}(Z)=(\operatorname{SiLU}(ZW_g)\odot ZW_u)W_d.
$$

Exchanging the gate and up projections passes every shape check but changes which factor gets the nonlinearity. The three matrices cost $3df$ parameters. Matching the $8d^2$ entries in an ordinary two-matrix branch of width $4d$ gives $f\approx 8d/3$ before alignment.

| Component | Entries |
|---|---:|
| Attention per layer, $2d^2+2d\cdot1024$ | 41,943,040 |
| Gated branch per layer | 135,266,304 |
| Two RMSNorm scales per layer | 8,192 |
| All 32 layers | 5,670,961,152 |
| Shared embedding plus final scale | 268,439,552 |
| Total | 5,939,400,704 |

At two bytes per entry, weights alone occupy about 11.06 GiB. Tying the output saves another 512 MiB of storage against a separate head. Applying the output head still costs about $2dV$ operations per scored position for vocabulary size $V$, counting a multiply-add as two. Training typically needs scores for many positions. A server producing one next token can often score only the final valid prompt position.

For one layer the dense projections consume about 354 million operations per token. A causal prompt of length $T$ has $T(T+1)/2$ allowed pairs. Dot products and weighted sums across heads cost about $4d$ per pair, or $2d(T+1)$ per token on average. At $T=8192$ this adds roughly 67 million operations per token per layer. At decode with 8,192 visible keys, one query pays roughly 134 million. Neither figure includes softmax, wasted tiles, communication or memory stalls.

## From Hidden States to a Learning Signal

After the final normalization, project through the transposed embedding to get logits. Teacher forcing supplies the real prefix. At position $t$ supervise the **next** token $x_{t+1}$. A target mask $w_t$ selects which predictions count. For logits $z_t$ the mean token loss is

$$
\mathcal L=\frac{\sum_t w_t\left(\operatorname{logsumexp}(z_t)-z_{t,x_{t+1}}\right)}{\sum_t w_t}.
$$

Differentiating a single unweighted term gives the predicted probability vector minus the one-hot target. A tied weight receives gradients from both lookup and classification. For packed independent documents, prevent attention across boundaries and mask the prediction from the last token of one document into the first of the next. Fixing only the attention mask still trains an unintended transition.

## A Conversion Test That Locates the Fault

```text
ids = fixed_prompt_and_continuation()
reference = full_forward(ids, dropout=False)
for split in [1, block_size - 1, block_size, block_size + 1]:
    cache = empty_cache()
    prefix = run(ids[:split], positions=range(split), cache=cache)
    compare(prefix.last_logits, reference[split - 1])
    for t in range(split, len(ids)):
        step = run([ids[t]], positions=[t], cache=cache)
        compare(step.last_logits, reference[t])
```

Choose a fixture longer than every split. First compare the source and converted **full** passes. Then run the split test against each. Record maximum absolute error, relative error away from zero and top-two margin. If every logit changes by at most $\delta$, a margin above $2\delta$ guarantees the same argmax. A smaller margin can flip even with accurate kernels. Use an independently implemented small FP32 path to localize differences, and establish tolerances per precision and sequence length before promotion.

## Failure Modes

| First divergence | Likely boundary | Next measurement |
|---|---|---|
| Embedding lookup | Token IDs or vocabulary permutation | Compare exact IDs and selected rows |
| First attention output, positions after zero | Rotary pairing, mask offset or KV grouping | Export rotated vectors and allowed positions for one head |
| MLP only | Fused projection order or activation | Compare gate preactivations before multiplication |
| Page boundary only | Logical position confused with physical offset | Replay a noncontiguous allocation with identical token IDs |

## Decision Framework

Require a checkpoint manifest with tensor orientation, head layout, norm convention, position policy, tied-weight identity and tokenizer revision. Approve a fused implementation when the first divergent tensor is understood within tolerance and a held-out task suite passes. Retain the unfused path for differential tests. A plausible paragraph is weak evidence because sampling hides small disagreements and amplifies early ones.

## Key Takeaways

1. A residual branch must agree on layout, normalization and position semantics as well as dimensions.
2. Count parameters, projection work and attention pairs separately. Sharing weights leaves computation behind.
3. Force the same tokens through both paths before interpreting differences in free-running text.

## References

Read the original block beside LLaMA to locate changes in normalization, position handling and the feed-forward path.

- [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762)

- [Zhang and Sennrich, Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)

- [Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

- [Touvron et al., LLaMA](https://arxiv.org/abs/2302.13971)

- [Ainslie et al., GQA](https://arxiv.org/abs/2305.13245)

---

## Related Chapters

- [Attention Is All You Need](../09-whitepapers/15-attention-transformers.md): the original architecture and the limits of its experiments
- [Modern Attention Mechanisms](04-modern-attention.md): how KV sharing changes the memory cost of each head
- [Training Efficiency and Numerical Stability](../24-llm-training/04-training-efficiency.md): how to preserve this calculation under lower precision
- [Anatomy of an Inference Request](../25-inference-runtime/01-inference-request.md): where a serving request splits the forward pass
- [Multimodal Language Models](07-multimodal-models.md): how a decoder accepts images and time-aligned audio features

# Preference Optimization and Reinforcement Learning

## TL;DR

An invoice assistant must return the amount due and cite the amendment that sets it. Sometimes the reply is unreadable by the billing tool. Sometimes the amount is right but the explanation is confusing. Sometimes it confidently quotes the obsolete amount. Would you train on the same feedback for all three failures?

Start with the distinction your data can support. **Show** a valid response when the model cannot produce one. **Compare** two acceptable responses when people can say which is clearer. **Check** a new attempt when a reliable rule can determine the right outcome. Then decide how to update the model.

## From Demonstrations to Preferences

Suppose all four attempts omit the field `currency`. A strict checker awards four zeros. Ranking those attempts against each other gives no clue what to add. Give the model checked examples such as `{"amount":650,"currency":"EUR","revision":2}` paired with the documents they came from.

**Supervised fine-tuning (SFT)** increases the likelihood of the demonstrated target tokens. Change the currency and revision on held-out examples to catch a model that simply learned to print “EUR” and “2”.

Once the tool can parse the answer, consider two explanations that both cite revision 2. One starts with the amount due. The other buries it under the full invoice history. Ask reviewers to choose on the **same prompt**, randomize the order, allow ties and keep separate scores for correctness and clarity. A simple Bradley–Terry reward model predicts the probability of preferring the winner $w$ over the loser $l$ as $\sigma(r_w-r_l)$, where $\sigma$ maps a score difference to a probability. Test equally long answers too. Otherwise a judge can learn to reward length.

**Direct Preference Optimization (DPO)** uses the recorded pairs directly. Imagine a frozen copy of the starting model. For each answer $y$ to prompt $x$, ask how much more likely the model being trained makes it than that copy. In log units the change is $u(y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)$. We want the winner to gain more ground than the loser. With positive scale $\beta$, one pair contributes

$$
\ell_{\mathrm{DPO}}=-\log\sigma\left(\beta[u(w)-u(l)]\right).
$$

For $u(w)=1$, $u(l)=-1$ and $\beta=0.5$, the logit is one and the loss is about 0.313, down from $\log 2$ at equal ratios. Both completion probabilities can decrease while the preferred one decreases less. Monitor absolute chosen log probability alongside preference accuracy. Sum over the intended completion tokens with identical prompt boundaries and end-marker policy. A cached reference score becomes invalid after a template or tokenizer change.

A fixed reference can be costly to run. SimPO uses length-normalized log probability and a target margin without a separate reference. ORPO combines a supervised term with an odds-ratio preference term. If all you have is a thumbs-up or thumbs-down on one response, KTO accepts unpaired labels. First join that feedback to the execution trace. A tool outage can earn a good answer a thumbs-down.

### Who supplied the preference?

In a common reinforcement learning from human feedback (RLHF) pipeline, people rank examples, a reward model learns to generalize the comparisons and a policy optimizer acts on its scores. [Reinforcement learning from AI feedback (RLAIF)](https://arxiv.org/abs/2309.00267) can replace some ranking work with a model judge. [Constitutional AI](https://arxiv.org/abs/2212.08073) illustrates using explicit principles for critique, revision and comparison. Either source of labels can also feed an offline preference objective.

Test the judge before scaling collection. On 200 held-out pairs, suppose it agrees with independent reviewers on 170 in the original order and 166 after swapping the answers. How many rankings are stable? The two totals cannot tell you. Join by pair ID after reversing the presentation mapping. With binary decisions and one fixed human label per pair, the two sets of errors can overlap in zero to 30 cases. The number of flips can therefore range from four to 64. Track ties and abstentions separately. Stratify flips by length, language, tool use and whether the judge belongs to the same family as one candidate.

Keep the rubric, judge weights, prompt and sampling settings with the labels. If the judge changes halfway through training, score a frozen bridge set under both versions before interpreting the reward curve. For tasks with an executable outcome, measure how often a persuasive explanation outranks a correct result.

## Four Distributions in an Online System

Now give the assistant fresh invoices and let it try several answers. A program checks the effective date, amount, currency and supporting revision. This is reinforcement learning with verifiable rewards (RLVR). The term tells us where the score comes from. We still have to decide how to turn a score for the whole answer into credit for individual choices.

A **policy** gives a probability to each next token given the text so far. Record which policy actually sampled the answer. By the time a worker returns an attempt, the learner may already have changed the model.

| Role | Question it answers | Lifetime |
|---|---|---|
| Behavior policy $\mu$ | What actually sampled this action? | Stored with each rollout, including sampling transforms |
| Old policy $\pi_{\mathrm{old}}$ | Around which snapshot is the update constrained? | One update window |
| Current policy $\pi_\theta$ | Which parameters receive gradients? | Changes during optimization |
| Reference $\pi_{\mathrm{ref}}$ | How far has the policy moved from an anchor? | Usually frozen for a stage |

In a simple synchronous implementation the behavior and old policies coincide. Different precision, temperature, top-p filtering or delayed workers can separate them. A KL penalty against a reference discourages drift from the anchor. It does not repair mismatched sampling probabilities. Record log probabilities at the point of sampling and specify whether the objective models the transformed or raw policy.

```mermaid
flowchart TD
    B["Behavior snapshot"] --> G["Sample completions"]
    G --> R["Score with verifier"]
    R --> A["Estimate advantage"]
    G --> L["Recorded action logprobs"]
    A --> U["Policy update"]
    L --> U
    F["Frozen reference"] --> U
```

## PPO and Credit Across Time

A score of 1 is good news when a correct answer was unlikely and less informative when it was nearly certain. The difference between the return and a baseline is called the **advantage**. Proximal Policy Optimization (PPO) commonly learns a baseline with a second predictor, the critic. At “revision”, for example, the critic estimates how well the rest of this attempt is likely to go.

An action is a generated token conditioned on the prefix. A critic estimates expected discounted return $V(s_t)$. With reward $r_t$ and discount $\gamma$, the temporal-difference residual is $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$. Generalized advantage estimation combines future residuals with weights $(\gamma\lambda)^j$. A true terminal state has zero continuation value. A rollout cut off for a worker time limit may require bootstrapping instead. Mark the distinction in the trace.

Let $\rho_t=\exp(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t))$. PPO maximizes a clipped surrogate whose token contribution is

$$
\min\left(\rho_t A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon) A_t\right).
$$

At $\epsilon=0.2$ and $\rho=1.5$, clipping reduces the contribution of an advantage of $+2$ from 3 to 2.4. An advantage of $-2$ contributes $-3$, retaining pressure against increasing a bad action. Clipping is directional. It does not bound the full distribution's KL. Log the clipped fraction by advantage sign, value prediction error and divergence from both the old and reference policies. A critic adds memory and another training objective but can assign different credit along a trajectory.

## GRPO and the Price of a Comparison

What if we can check four attempts at the same invoice cheaply? Three choose the effective revision and one uses the old amount. We can compare each result with the other attempts at that invoice. **Group Relative Policy Optimization (GRPO)** uses the group as a baseline. For $G$ responses with rewards $R_i$ and mean $\bar R$, one outcome-only variant assigns each generated action in response $i$ the same normalized advantage

$$
A_i=\frac{R_i-\bar R}{\sqrt{G^{-1}\sum_j(R_j-\bar R)^2}+\epsilon}.
$$

With rewards $(1,1,1,0)$, population mean 0.75 and standard deviation $\sqrt{3}/4$, the three successes get approximately $+0.577$ each and the failure $-1.732$. This example uses a population denominator. A sample standard deviation changes the scale. In an all-correct or all-wrong group, every centered reward is zero. Numerical epsilon prevents division by zero. It cannot supply a missing contrast. Other terms such as a KL penalty can still update the policy.

For independent binary successes with probability $p$, the chance of a mixed group is $1-p^G-(1-p)^G$. For four draws at $p=0.5$ it is 87.5%. At $p=0.01$ it is about 3.94%. Correlated samples can lower it further. Large groups buy more chances to see a success but spend tokens that could cover more prompts. Track mixed groups per million generated tokens and the task distribution they represent.

<GrpoExample />

```text
snapshot = freeze_behavior_policy()
for prompt in draw_prompts():
    group = sample_same_snapshot(snapshot, prompt, G)
    scored = verify_with_status(group)
    if any_infrastructure_failure(scored):
        quarantine_or_retry_complete_group()
        continue
    rewards = extract_rewards(scored)
    centered = rewards - mean(rewards)
    record_group_statistics(prompt.family, rewards, group.lengths)
    advantages = centered / (population_std(rewards) + epsilon)
    enqueue(group, advantages, snapshot.version, verifier.version)
```

This sketch keeps zero-variance groups for accounting. A dynamic sampler may replace them. Bound replacement attempts, identify which domains lose representation and account for all discarded work. The [Where Groups Split preprint](https://arxiv.org/abs/2610.25325) studies predicting which prompts will yield useful contrasts later in training. A local scheduler should retain an exploration sample to detect changing difficulty and verifier failures.

## What Changes Between Recipes

A loss name rarely specifies the complete experiment. Suppose two completions have 10 and 90 valid generated tokens. Averaging each sequence's mean loss gives each half the total coefficient. Each short-response token then weighs nine times a long-response token. Summing over all tokens and dividing by 100 gives each token the same coefficient and the longer response 90% of the total. These are different objectives even before clipping.

| Recipe | Mechanism to reproduce | Diagnostic |
|---|---|---|
| Original outcome GRPO variant | Per-prompt centering and scaling, per-response normalization | Zero variance and length-conditioned gradient contributions |
| DAPO | Asymmetric clipping, dynamic sampling, token-level aggregation and overlength shaping | Extra generation cost and behavior near the cap |
| Dr. GRPO | Remove group standard-deviation scaling and use a fixed loss denominator in the proposed formulation | Reward scale across tasks and realized update magnitude |
| GSPO | Clip a sequence-level ratio built from the mean token log ratio | Sequence rejection versus individual extreme tokens |

For GSPO, $\exp(\sum_t\log\rho_t/T)$ is a geometric mean. A pair of ratios 4 and 0.25 has geometric mean one. A sequence-level check can accept a trajectory with a severe local discrepancy. Inspect the tails of both views. Confirm the trainer's actual implementation of loss aggregation, masking, KL estimator and distributed denominator. Selecting a library loss option alone may implement only one component of the named paper.

## Reward Quality Is a Production Dependency

Run generated programs in isolated workers with time, memory and output limits. Separate a wrong answer, invalid syntax, timeout, unavailable verifier and ambiguous reference. If a grader outage is scored as failure, the model can learn to avoid expensive tasks. Keep hidden cases outside the generation environment. Compare independent checks, inspect sampled false positives and freeze a verifier revision within each comparison group.

A reward gain can come from concentrating on one successful strategy. The [December 2026 diversity study](https://arxiv.org/abs/2612.38168) examines this tradeoff using information projection. In a deployment, measure single-attempt success, success with multiple attempts, semantic diversity among correct answers and cost at the intended sampling budget. Counting different strings overstates diversity when all implement the same flawed reasoning.

## Failure Modes

| Symptom | Discriminating evidence | Action |
|---|---|---|
| Reward up, external success down | Independent grader and length-matched human audit | Freeze promotion and repair the reward contract |
| Nearly every group unanimous | Separate all-right, all-wrong and verifier-error rates | Rebalance difficulty, seed demonstrations or repair infrastructure |
| Large clip fraction before the first update | Replay sampled log probabilities under the stored snapshot | Align generation and training transforms |
| Longer outputs without more correct answers | Loss denominator, stop policy and truncation near the cap | Re-evaluate the objective at a fixed token budget |

## Decision Framework

Use SFT for missing behavior, offline preferences for reliable comparisons and online optimization when exploration and trustworthy scoring are affordable. Prefer an explicit critic when intermediate credit is important and it can be trained well. Try group-relative credit when multiple comparable completions are feasible. Require an independent evaluation set, frozen scoring contract, accounting for discarded generation and a rollback checkpoint before raising rollout concurrency.

## Did Higher Reward Buy a Better Assistant?

Yesterday the assistant solved 80 of 100 held-out invoices using 10,000 generated tokens. Today its training reward is higher. It solves 84 on the same invoices using 21,000 tokens. The service can afford 150 tokens per solved invoice on average. Would you promote it? If all training groups now receive four identical scores, what would you check first?

::: details Check your reasoning

Yesterday cost $10{,}000/80=125$ tokens per success. Today costs $21{,}000/84=250$. Hold the release and compare both policies under the same generation limit. Include failed attempts in the cost.

Separate groups where every attempt passed, every attempt failed and the verifier was unavailable. The first may need harder tasks, the second may need demonstrations and the third needs a repaired checker. Identical group rewards supply no relative outcome signal.

:::

## Key Takeaways

1. Choose the feedback you can trust. A demonstration, a ranking and a checked outcome answer different questions.
2. Inspect the baseline and the loss denominator. The same rewards can give different credit to long and short answers.
3. Compare independently verified results at a fixed budget. When the model tries several times, [measure which answer the user actually gets](06-reasoning-models.md).

## References

Read the objective in each paper alongside the trainer configuration. In particular, check how the denominator is formed across responses.

- [Ouyang et al., Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)

- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

- [Meng et al., SimPO](https://arxiv.org/abs/2405.14734)

- [Hong et al., ORPO](https://arxiv.org/abs/2403.07691)

- [Ethayarajh et al., KTO](https://arxiv.org/abs/2402.01306)

- [Schulman et al., Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)

- [Shao et al., DeepSeekMath](https://arxiv.org/abs/2402.03300)

- [Yu et al., DAPO](https://arxiv.org/abs/2503.14476)

- [Liu et al., Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783)

- [Zheng et al., Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)

- [Ellison, Where Groups Split](https://arxiv.org/abs/2610.25325)

- [Hou et al., Diversity-Preserving RLVR via Information Projection](https://arxiv.org/abs/2612.38168)

- [Hugging Face TRL, GRPO Trainer and loss variants](https://huggingface.co/docs/trl/grpo_trainer)

---

## Related Chapters

- [Fine-Tuning Patterns](../17-llm-systems/07-fine-tuning-patterns.md): when demonstrations and adapters solve the problem more cheaply
- [Training Reasoning Models](06-reasoning-models.md): how rollout staleness and verification affect policy learning
- [LLM Evaluation and Observability](../17-llm-systems/10-llm-evaluation.md): how to detect disagreement between reward and user outcomes
- [Advanced Decoding](../25-inference-runtime/05-advanced-decoding.md): how sampling transforms alter the recorded probability of an action
- [Adapter Training and Model Merging](07-adapters-and-merging.md): which parameters can move when the base is frozen

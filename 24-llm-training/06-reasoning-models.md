# Training Reasoning Models

## TL;DR

A reasoning model solves more tasks if allowed 16 attempts, but the product returns one answer. A training run generates more trajectories per hour, but the learner rejects half because their policy versions are too old. Both teams improved an intermediate counter. The useful unit is a verified decision within a specified budget.

Design the training system around a complete trajectory. Preserve the policy that generated each action, the environment that supplied observations, the verifier that scored the result and the exact positions that contribute to learning. Those records let you distinguish better reasoning from easier prompts, a weaker judge or more inference compute.

## Build a Curriculum With Measurable Transitions

The [DeepSeek-R1 report](https://arxiv.org/abs/2501.12948) contrasts direct reinforcement learning from a base model with a staged recipe involving cold-start examples, reasoning RL, rejection sampling, supervised training and broader alignment. It also reports distillation into smaller models. The report establishes a particular sequence of experiments. Decide which stages to keep by what fails in your own model.

| Stage | What it should change | Evidence to advance |
|---|---|---|
| Cold-start SFT | Produce valid task attempts and stop correctly | Parse rate and independent success on unseen formats |
| Verified exploration | Discover additional correct solutions | More solved families at a fixed generation budget |
| Rejection sampling and consolidation | Make useful behavior easier to reproduce | Better first-attempt success without the selection loop |
| Broader alignment | Retain instruction following and calibrated abstention | Regression checks outside the reasoning domains |
| Distillation | Transfer behavior to a cheaper policy | Quality and tail cost on the actual serving engine |

For a concrete task, give a model a read-only table of invoice lines, a dated amendment and a deterministic arithmetic tool. Verify the amount, currency, applied revision and cited rows. A correct number copied from a distractor should fail the provenance check. Generate variants by changing the effective date while leaving the numbers visible. A model that merely picks the last number will fail one of the pair.

Rejection sampling changes the prompt distribution. If prompt $x$ succeeds with probability $p_x$ per independent attempt, retaining at most one success from $k$ attempts includes that prompt with probability $1-(1-p_x)^k$. At $k=8$, a prompt with $p=0.5$ appears about 99.6% of the time. At $p=0.01$ it appears only 7.7%. Track the missing families. A curated dataset of correct traces can quietly remove almost all of the hard cases.

## Outcome, Process and Tool Credit

An outcome verifier scores the final state. A process reward model labels intermediate steps. Intermediate labels can localize the first invalid inference and help search choose which branch to extend. They are expensive and can reward familiar wording over valid alternative derivations. Compare judgments on different correct paths and on fluent paths with one false premise. A plausible explanation is insufficient evidence of the causal process that produced a prediction.

In a tool trajectory, distinguish the assistant's decision to call, its generated arguments, the tool observation and the final answer. The observation can condition subsequent tokens but was produced by the environment. Mask it out of the action loss. Keep elapsed time and tool errors as separate fields. A read timeout says little about the mathematical validity of a query.

A [2026 study of tool credit](https://arxiv.org/abs/2611.11330) analyzes how token weighting can suppress tool use. Suppose one successful trace has 10 generated tool tokens with advantage $+1$ and one failed trace has 40 with advantage $-1$. The sum of advantage coefficients across those tokens is $-30$ even though the two trajectories have opposite equal scores. This calculation isolates the weighting. The parameter gradient also depends on the individual score vectors. Inspect call initiation separately from argument completion, and measure valid calls and successful tool-dependent tasks after changing the loss.

## Run the Actor, Verifier and Learner

```mermaid
flowchart TD
    P["Versioned policy"] --> A["Rollout workers"]
    A --> E["Isolated environment"]
    E --> A
    A --> V["Independent verifier"]
    V --> Q["Bounded trajectory queue"]
    Q --> L["Learner and checkpoints"]
    L --> P
```

A rollout worker is an inference engine with a recording obligation. Store prompt and completion IDs, per-action behavior log probabilities, action masks, group identity, policy and tokenizer versions, sampling configuration, terminal reason, environment snapshot and score components. Avoid recording private tool payloads in general-purpose telemetry. Persist a restricted replay reference when necessary.

A learner should consume a trajectory only once per intended use. Give each attempt an immutable ID, keep group membership stable through retries and commit consumed IDs with the training step. If a verifier response is lost, reuse a recorded deterministic result or repeat the isolated check against the same snapshot. A retry of a real external side effect is unsuitable for an experimental rollout. Use resettable environments.

```text
group = queue.lease_complete_group()
require one_behavior_snapshot(group)
require compatible_tokenizer_and_masks(group)
require fixed_verifier_and_environment(group)
if stale(group) or incomplete(group):
    quarantine(group, reason)
else:
    compare_behavior_logprobs_on_sample(group)
    loss = objective(group, action_positions_only=True)
    update_and_record_consumption(group.ids, loss)
    acknowledge_after_durable_commit(group)
```

This is a strict synchronous-group policy. Systems that permit several policy versions inside a trajectory need per-segment probabilities and an objective designed for that mixture. Do not silently relabel unfinished samples when publishing new weights.

## Asynchrony Has a Statistical Cost

Synchronous batches wait for the slowest completion. If seven workers finish at 20 seconds and one at 100 seconds, a barrier idles $7\cdot80=560$ worker-seconds out of 800. Continuous dispatch can recover some of that capacity. It also changes which examples reach the learner first. A fast-completion bias can favor short easy tasks even before filtering on age.

Measure lag both in policy updates and in differences between sampled and current log probabilities. Five small updates and one large update have different effects. For a trajectory sampled from $\mu$, an exact likelihood ratio under matching environment dynamics and adequate support would be

$$
w=\exp\left(\sum_{t\in\mathrm{actions}}\left[\log\pi_\theta(a_t\mid s_t)-\log\mu(a_t\mid s_t)\right]\right).
$$

A mean log-ratio of just 0.01 over 1,000 actions gives $e^{10}\approx22{,}026$. A few trajectories can dominate. A useful weight concentration diagnostic is $(\sum_i w_i)^2/\sum_i w_i^2$. For weights $(1,1,1,9)$ this effective sample size is about 1.71 out of four. Compute in log space. Clipping or rejecting trajectories reduces variance at a cost in bias and representation. A behavior sampler that pruned actions the target would take creates a support gap no finite ratio can fill.

[AReaL](https://arxiv.org/abs/2505.24298) studies asynchronous reasoning RL. [DORA](https://arxiv.org/abs/2604.26256) maintains multiple policy versions and migrates KV within a version. This can avoid repeating prefill, but each active version consumes residency and complicates draining. [COPC](https://arxiv.org/abs/2610.09597) examines stale **advantages** as well as action probabilities. Correcting an action ratio alone does not make the old continuation a sample of the new policy. Use a synchronous control to test how much bias the faster system introduces.

Bound queue age, in-flight tokens and versions in memory. When the learner slows, reduce new dispatch before discarding completed expensive tasks. Compare accepted, rejected and pending length distributions. Preserve a small randomly selected synchronous evaluation stream so the training queue cannot define its own success metric.

## Distill on the States the Student Visits

Offline sequence distillation treats accepted teacher responses as demonstrations. It works across tokenizers when text can be transferred faithfully. On-policy distillation samples student prefixes and asks the teacher for guidance at those states. This exposes mistakes the teacher would rarely visit on its own. For a shared vocabulary, one option is forward KL at each sampled prefix,

$$
D_{\mathrm{KL}}(p_T\Vert p_S)=\sum_v p_T(v)\left[\log p_T(v)-\log p_S(v)\right].
$$

Reverse KL weights student-supported tokens more heavily and can concentrate on a subset of teacher modes. Record direction and temperature. If only the teacher's top tokens are stored, renormalizing them discards tail mass. A residual bucket can preserve its total probability without preserving distinctions inside it. Incompatible token boundaries require a sequence-level target or a justified alignment method.

[On-policy self-distillation](https://arxiv.org/abs/2601.18734) can condition a teacher view on a verified solution while the student receives the ordinary task. Keep privileged tokens out of the student's input, cache and evaluation. Compare to the same student trained on hard labels at equal teacher-compute cost. Check whether it generalizes when the surface form changes.

## Separate Search from Selection

For $n$ exchangeable sampled completions with $c$ correct, the standard estimate of the probability that a random subset of $k$ contains a correct answer is

$$
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},\quad 1\le k\le n.
$$

With two correct among five and two draws without replacement, this is $1-3/10=0.7$. A selector can still return a wrong answer from a successful set. Report oracle coverage, actual selected accuracy and conditional selection success given a correct candidate. Keep the candidate generator, verifier cost, wall deadline and total tokens visible. Evaluate sequential revision, parallel sampling and early stopping at matched budgets. A larger search budget can amplify verifier false positives.

## Failure Modes

| Signal | Evidence to examine | Recovery |
|---|---|---|
| More rollouts, fewer usable groups | Queue lag, version spread and completion lengths | Rate-limit dispatch and drain old versions |
| Tool-dependent success falls | Call initiation, argument credit and tool outages | Correct masks and test per-turn aggregation |
| High training reward, poor new variants | Hidden checks, prompt families and grader revision | Replace contaminated evaluation and replay a fixed policy |
| More candidates help only the oracle | Selector accuracy conditional on a correct candidate | Improve selection before increasing fan-out |

## Decision Framework

Start with a fixed-budget baseline and a verifier you can audit. Add exploration where correct attempts are rare but attainable. Add asynchronous workers only when accepted learning signal per device-hour rises without degrading long tasks. Distill when the cheaper model preserves the behavior that made the teacher valuable. Release the policy and its inference budget together.

## Key Takeaways

1. A trajectory is a versioned record of actions, observations and outcomes. Only actions receive policy gradients.
2. Asynchronous queues alter the data distribution as well as utilization. Compare against synchronous learning.
3. Search coverage, selection quality and returned accuracy answer different product questions.

## References

Use the rollout papers for version ownership and the distillation studies for the distribution of prefixes used to teach the student.

- [DeepSeek-AI, DeepSeek-R1](https://arxiv.org/abs/2501.12948)

- [Lightman et al., Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)

- [AReaL, Asynchronous Reinforcement Learning for Language Reasoning](https://arxiv.org/abs/2505.24298)

- [Hu et al., DORA](https://arxiv.org/abs/2604.26256)

- [Hu et al., COPC](https://arxiv.org/abs/2610.09597)

- [When Credit Turns Against Tools](https://arxiv.org/abs/2611.11330)

- [Agarwal et al., On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)

- [Self-Distilled Reasoner](https://arxiv.org/abs/2601.18734)

- [Chen et al., Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)

- [Snell et al., Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314)

---

## Related Chapters

- [Preference Optimization and Reinforcement Learning](05-preference-optimization-rl.md): how to translate verified outcomes into an update
- [Agent Evaluation Infrastructure](../17-llm-systems/13-agent-evaluation-infrastructure.md): how an independent evaluator checks changes to external state
- [Agent Inference](../17-llm-systems/12-agent-inference.md): how inference budgets change the cost of a successful task
- [KV Cache Internals](../25-inference-runtime/02-kv-cache.md): why a rollout cannot reuse state across incompatible policies

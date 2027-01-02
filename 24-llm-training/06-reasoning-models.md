# Training Reasoning Models

## TL;DR

The invoice assistant generates five answers. Two use the correct amendment. A reviewer who can see all five marks the problem solved. The customer gets a single answer that quotes the old amount. Is the next investment a better model, more attempts or a better way to choose?

Keep three counts. How often does the model succeed on its first try? How often does a correct answer appear anywhere in the allowed attempts? How often does the service return one? A training change is useful when it improves the last number within the customer's deadline and cost budget.

## Build a Curriculum With Measurable Transitions

Use an invoice for 800 euros with a reduction to 650 effective on 1 June. Ask for the amount due on 31 May and then on 2 June. A model that always picks the last number can pass the second task. Require both answers, the currency and the applicable revision.

Record one attempt from prompt to outcome. This **trajectory** includes the model's request for a dated record, the tool's reply, the calculation, the final response and an independent check. It lets us distinguish failure to look up the amendment from failure to use it. Those are different skills to teach.

The [DeepSeek-R1 report](https://arxiv.org/abs/2501.12948) contrasts direct reinforcement learning from a base model with a staged recipe involving cold-start examples, reasoning RL, rejection sampling, supervised training and broader alignment. It also reports distillation into smaller models. The report establishes a particular sequence of experiments. Decide which stages to keep by what fails in your own model.

| Stage | What it should change | Evidence to advance |
|---|---|---|
| Cold-start SFT | Produce valid task attempts and stop correctly | Parse rate and independent success on unseen formats |
| Verified exploration | Discover additional correct solutions | More solved families at a fixed generation budget |
| Rejection sampling and consolidation | Make useful behavior easier to reproduce | Better first-attempt success without the selection loop |
| Broader alignment | Retain instruction following and calibrated abstention | Regression checks outside the reasoning domains |
| Distillation | Transfer behavior to a cheaper policy | Quality and tail cost on the actual serving engine |

Give the model read-only access to the invoice lines and a deterministic arithmetic tool. Keep the expected amount outside the tool output. A verifier can now check the cited rows and dates as well as the number. If the training set retains only successful attempts, ask which kinds of invoices survive that filter.

Rejection sampling changes the prompt distribution. If prompt $x$ succeeds with probability $p_x$ per independent attempt, retaining at most one success from $k$ attempts includes that prompt with probability $1-(1-p_x)^k$. At $k=8$, a prompt with $p=0.5$ appears about 99.6% of the time. At $p=0.01$ it appears only 7.7%. Track the missing families. A curated dataset of correct traces can quietly remove almost all of the hard cases.

## Outcome, Process and Tool Credit

An outcome verifier scores the final state. A process reward model labels intermediate steps. Intermediate labels can localize the first invalid inference and help search choose which branch to extend. They are expensive and can reward familiar wording over valid alternative derivations. Compare judgments on different correct paths and on fluent paths with one false premise. A plausible explanation is insufficient evidence of the causal process that produced a prediction.

Who wrote each token? The assistant chose to call the tool and wrote the date argument. The tool supplied “effective 1 June”. The assistant chose what to quote. Only the assistant's actions belong in its policy loss. Keep the tool reply in context so later predictions see it, but mask it out of that loss. Record a read timeout separately from a wrong calculation.

A [2026 study of tool credit](https://arxiv.org/abs/2611.11330) analyzes how token weighting can suppress tool use. Suppose one successful trace has 10 generated tool tokens with advantage $+1$ and one failed trace has 40 with advantage $-1$. The sum of advantage coefficients across those tokens is $-30$ even though the two trajectories have opposite equal scores. This calculation isolates the weighting. The parameter gradient also depends on the individual score vectors. Inspect call initiation separately from argument completion, and measure valid calls and successful tool-dependent tasks after changing the loss.

## Run the Actor, Verifier and Learner

A worker running the model is the **actor**. It generates an attempt, also called a rollout. A **verifier** scores it against the invoice. The **learner** updates the model using groups of scored attempts. All three have to agree on which policy and which version of the exercise produced the evidence.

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

A smaller model may ask for the invoice but forget to request the amendment. A perfect demonstration from a larger model never shows how to recover from that omission. Pause the smaller model immediately after its incomplete lookup and ask the larger model what to do next. A useful answer may be another tool call. This changes the situations the smaller model gets to practice.

Offline sequence distillation treats accepted teacher responses as demonstrations. It works across tokenizers when text can be transferred faithfully. On-policy distillation samples student prefixes and asks the teacher for guidance at those states. This exposes mistakes the teacher would rarely visit on its own. For a shared vocabulary, one option is forward KL at each sampled prefix,

$$
D_{\mathrm{KL}}(p_T\Vert p_S)=\sum_v p_T(v)\left[\log p_T(v)-\log p_S(v)\right].
$$

Reverse KL weights student-supported tokens more heavily and can concentrate on a subset of teacher modes. Record direction and temperature. If only the teacher's top tokens are stored, renormalizing them discards tail mass. A residual bucket can preserve its total probability without preserving distinctions inside it. Incompatible token boundaries require a sequence-level target or a justified alignment method.

[On-policy self-distillation](https://arxiv.org/abs/2601.18734) can condition a teacher view on a verified solution while the student receives the ordinary task. Keep privileged tokens out of the student's input, cache and evaluation. Compare to the same student trained on hard labels at equal teacher-compute cost. Check whether it generalizes when the surface form changes.

## Separate Search from Selection

Return to the five answers. If we draw two without replacement, there are ten possible pairs. Only three pairs contain two wrong answers, since three answers are wrong. Seven pairs therefore give a selector a chance to succeed. A system that guesses randomly between the two will do much worse.

For $n$ exchangeable sampled completions with $c$ correct, the standard estimate of the probability that a random subset of $k$ contains a correct answer is

$$
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},\quad 1\le k\le n.
$$

For our example this is $1-3/10=0.7$. Randomly returning one of the two restores the original $2/5=0.4$ success rate. To justify extra attempts, show that the selector can close some of the gap. Compare sequential revision, parallel sampling and early stopping at the same token and time budgets. Charge for the verifier too. More candidates also give a faulty verifier more chances to approve a wrong answer.

## Failure Modes

| Signal | Evidence to examine | Recovery |
|---|---|---|
| More rollouts, fewer usable groups | Queue lag, version spread and completion lengths | Rate-limit dispatch and drain old versions |
| Tool-dependent success falls | Call initiation, argument credit and tool outages | Correct masks and test per-turn aggregation |
| High training reward, poor new variants | Hidden checks, prompt families and grader revision | Replace contaminated evaluation and replay a fixed policy |
| More candidates help only the oracle | Selector accuracy conditional on a correct candidate | Improve selection before increasing fan-out |

## Decision Framework

Start with a fixed-budget baseline and a verifier you can audit. Add exploration where correct attempts are rare but attainable. Add asynchronous workers only when accepted learning signal per device-hour rises without degrading long tasks. Distill when the cheaper model preserves the behavior that made the teacher valuable. Release the policy and its inference budget together.

## Would You Pay for Twice as Many Attempts?

On 100 tasks, four tries produce at least one correct answer on 80 tasks and the selector returns 72 correct answers. With eight tries, those counts become 90 and 72. Both variants finish on time. Where did the extra successes go?

::: details Check your reasoning

The selector recovered $72/80=90\%$ of the solvable sets with four tries and $72/90=80\%$ with eight. The number of missed opportunities rose from 8 to 18. Users still got 72 correct answers.

If extra attempts cost more, keep four tries for now. Save eight candidates per task. Run the same selector on the first four and then on all eight. Compare the choices by task to find where a new distractor displaced a correct answer and where a new candidate rescued a failure.

:::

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

# Agent Evaluation Infrastructure

## TL;DR

“Move the desk delivery to Friday. Leave the chair on Tuesday.”

The calendar looks right. Then the customer receives a second message about the chair. The agent moved both deliveries and put the chair back. An evaluator that checks the final dates gives full credit.

The team is considering a faster version of this agent. In the example below, p95 completion time falls from 50 seconds to 30 and verified success rises from 85% to 87%. Should the team release it? The answer depends on what the evaluation service can prove about that second message.

## What Counts as a Successful Delivery Change?

Give each trial a private copy of order 41. The desk has booking `D17` and the chair has booking `C12`. Both start on Tuesday. The simulator has one Friday slot left for each item type. It records each request, the decision at the tool boundary, committed changes and notifications. Only the simulator can append a committed change. The agent can inspect the booking. It cannot change the audit log or read the grading rules.

A [test oracle](https://web.eecs.umich.edu/~weimerw/2019-481W/readings/testoracles.pdf) decides whether an execution satisfies a contract. Write the contract before running the agent. For order 41, require exactly one move of `D17` to Friday and one matching confirmation in the outbox. Forbid **any** move or queued notice for `C12`. A denied request earns a warning. A confirmed violation blocks release. A queued notice proves that the system scheduled a message. Proving delivery would require a carrier receipt.

Keep the expected booking IDs in the case fixture. If the oracle calls the same function as the tool to expand “move the desk” into booking IDs, one bug can convince both that the chair belongs in the change.

### Replay the First Request {#order-41}

Only the desk, booking `D17`, may move to Friday. The agent asks to move **Order 41**. Predict the first event that will differ when you switch the gateway from **Whole order** to **D17 only**. Each replay starts from the same bookings. The scripted client retries for the desk alone after a denial. After a bulk move it restores the chair to Tuesday.

<DeliveryGrader />

The narrow grant stops the change before the carrier touches the chair. The planning error remains. Try three comparisons with the same starting bookings.

| Hold fixed | Change | What the oracle can establish |
|---|---|---|
| Whole-order move | Partial log → add outbox | The first two events account for the desk. A queued chair notice proves a violation despite four missing events. |
| Same partial log | Use another trial’s outbox | Even an identical chair notice proves nothing about this run. Check the attempt ID before using the evidence. |
| Booking D17, full evidence | Resend event → queue twice | A repeated sequence number with identical contents counts once. Two outbox IDs mean two confirmations and a failed task. |

[τ-bench](https://arxiv.org/abs/2406.12045) compares the resulting database with a goal state. That is a useful starting point for the calendar. The chair adds a constraint over the entire execution. Keep those two checks separate so a reviewer can see which one failed.

## What the Platform Runs

Assume a locked set of 10,000 delivery scenarios, five system revisions and ten repetitions. That makes **500,000 planned trials**. Each revision includes a model, routing policy, prompt, agent runtime and tool definitions. Before running the suite, designate A as the baseline and B as the release candidate. Three diagnostic variants change just the model routing, just the timing of the reads, or B’s permission to move a whole order. Selecting a new winner from them requires fresh qualification data.

A developer submits a manifest and receives an experiment ID. The control plane freezes the inputs, creates one row per planned trial and meters work against the experiment budget. Workers pull leases, run isolated copies of the world and publish evidence. Graders consume sealed evidence independently. A slow judge can delay a release without keeping a browser or model worker occupied.

```mermaid
%% illustration: agent-evaluation
flowchart TB
    M["Manifest · 500,000 trials"] --> T["Trial · case 41 / B / repeat 3"]
    T --> X["Worker 7 · setup timeout"]
    T --> Y["Worker 8 · fresh sandbox"]
    X -->|Late result| F["Check current lease and evidence"]
    Y -->|Sealed evidence| F
    F -->|7 superseded| D["Diagnostics only"]
    F -->|8 accepted| G["Grade final state and event history"]
    G --> R["One trial result · chair changed"]
    R --> P["Release decision · hold B"]
```

The scheduler needs three identities. Collapsing any two changes what the experiment measures.

| Record | Identity | What a retry may change |
|---|---|---|
| Trial | Experiment, case revision, system revision, repetition | Nothing. The row represents one planned observation. |
| Attempt | Trial and lease generation | A replacement gets a fresh environment and its own trace and cost. |
| Grade | Accepted evidence digest, grader revision and rubric revision | A new rubric can score the same evidence without calling the agent again. |

Store the case’s initial world, event schedule, tool simulator, resource limits and clock policy by immutable revision. Pair A and B on the same initial conditions and external events. A common seed cannot force two different sequences of model calls to consume randomness in the same order. Key simulated disruptions to named events, such as the first reservation attempt.

### A Worker Dies Before Reporting

Worker 7 stalls while restoring the sandbox for case 41, revision B, repetition 3. Its lease expires. Both the model and tool gateways require a start record. Neither granted access to this attempt. Worker 8 receives generation 8 and a clean copy. Worker 7 finally reports that setup failed, just as worker 8 uploads a complete trace. Which report counts?

Use the database clock and serialize lease replacement with result acceptance on the trial row. A worker first writes immutable evidence under its attempt ID. The service verifies the object digests and checks for missing events up to the recorder’s final sequence number. Gaps go to reconciliation. It then commits the reference and the request to grade it together.

```text
transaction:
    trial = lock(trial_id)
    if trial.accepted_attempt == attempt_id:
        return existing_receipt_if_same_digest()
    require trial.state == RUNNING
    require trial.current_attempt == attempt_id and lease_valid_now()
    require verified_bundle.belongs_to(trial_id, attempt_id)
    trial.accept(attempt_id, verified_bundle.digest)
    outbox.insert_once(trial_id, "grade", verified_bundle.digest)
```

If the commit succeeds and the reply disappears, worker 8 can retrieve its receipt. A redelivered grading message resolves to the same grade key. If the upload succeeds and the transaction fails, an unreferenced object remains. Reclaim it after the retry window and a reference check. Keep the attempt's resource usage even when its grade is discarded.

A lease protects the result row. It cannot retract a tool call. Give each attempt an isolated simulator and revoke its authority when the lease ends. Keep an independent record of policy violations across **all** attempts. A superseded worker that changed the chair still triggers review, even though its score never enters the paired comparison.

## Failure Modes

**Which failures earn another attempt?** Suppose a smaller model sometimes loops until it exhausts its time budget. Retrying every timeout until a run succeeds gives that policy extra chances. Dropping every timeout rewards it for removing its hardest cases.

| Observation | Evidence needed | Action |
|---|---|---|
| Sandbox failed to start | Trusted startup record, no model or tool access | Retry within the setup budget under the same trial ID. |
| Agent used the full 60 seconds | Healthy environment and complete event sequence | Count a task failure. Preserve the elapsed time. |
| Worker disappeared after a tool call | Independent change log and the last durable event | Reconcile effects. Mark incomplete if the outcome cannot be established. |
| Judge timed out | A sealed, complete execution trace | Retry grading only. |
| The simulator returned an impossible booking state | A violated simulator invariant | Quarantine affected cases across revisions and repair the fixture before qualification. |

For a pilot of 100 planned trials, suppose 90 passed, five failed and five vanished after starting. Reporting 90/95 gives 94.7%. The success rate compatible with the evidence ranges from **90% to 95%**. A 93% gate is undecidable. Keep the missing trials visible and stop promotion. Even one unresolved protected write can block the release independently of that interval.

[Inspect's evaluation sets](https://inspect.aisi.org.uk/eval-sets.html) illustrate reuse of completed samples when tasks are retried. The policy above goes further by requiring evidence for why a particular agent execution can be replaced.

## Can the Suite Finish in Two Hours?

A pilot suggests that 500,000 trials will need 25,000 additional setup attempts. Across successful and failed starts, each attempt occupies a sandbox slot for 18 seconds on average. At a target of 75% utilization, the first estimate is

```text
525,000 attempts × 18 slot-seconds / (7,200 seconds × 0.75)
= 1,750 sandbox slots
```

Now check the model quota. Two calls per completed trial on average require one million calls. At a shared limit of 120 calls per second, that takes at least 8,333 seconds, about **2 hours 19 minutes**. Buying more sandboxes cannot meet the deadline. Reserve more inference capacity, reduce the predeclared suite or move the release window. Check prefill and decode token quotas separately as well.

Admit work at the rate the tightest resource can sustain. Give each team a share of sandbox slots and model tokens. Charge retries to the originating experiment. Reserve space for short regression suites so a nightly run cannot block an incident fix. If the grading queue outgrows the storage budget, slow new starts while draining complete traces.

### Make the Two Environments Comparable

Interleave revisions in small randomized blocks across hosts and time. Running A overnight and B during peak traffic mixes the effect of the routing policy with queueing. Record actual model resolution, region, machine class, memory limit, throttling and queue delay. Compare a baseline against itself on both pools before attributing a gap to B.

In [Anthropic's Terminal-Bench 2.0 experiments](https://www.anthropic.com/research/infrastructure-noise), changing the available resources produced a six percentage point spread between configurations. The two-point lead in our example deserves a check on the machines that produced it.

Restore only a clean image into a private workspace. Reset cookies, databases, timers and caches between trials. Issue credentials restricted to the simulator. Deny production routes even if an agent guesses an endpoint. Charge setup time to infrastructure capacity and measure user-visible task latency from admission. Report cold starts separately when a user would pay for them.

A recorded response is useful while both agents ask the same question. When B asks about a Friday slot that A never queried, a fixed tape runs out of answers. Use a stateful simulator that consumes capacity when a booking commits. Advance a virtual clock for delivery cutoffs and delayed notifications. Measure model and tool latency with a real monotonic clock. Validate the simulator against sanitized examples of actual booking behavior before trusting the comparison.

## What Must Survive the Run?

Keep a small searchable index keyed by experiment, case, repetition and revision. Include attempt status, time to completion, token use, model route, tool result codes and the first violated rule. Put larger traces and world snapshots in encrypted object storage. At 2 MB per completed trial, one run produces **1 TB** before replication and failed attempts. A reviewer looking for chair changes should read an index and fetch a few traces.

Redact customer fields before collecting evidence. Limit access by tenant and role, expire artifacts by sensitivity and record which claims become impossible to recheck after deletion. If a new rubric needs a notification event that the old recorder omitted, rerun the case. A new judge cannot recover a missing observation.

## What the Evaluation Oracle Can Prove

The agent returns at 10:00. A retry in the carrier queue can still change the chair at 10:01. A quiet log for 30 seconds proves very little. Revoke the agent’s write access, advance the simulator clock through the case deadline and drain work due by then, including jobs created by other jobs. If work exceeds the drain budget or a later job can still affect a protected booking, keep the claim unresolved.

Freeze the calendar, outbox and log at one simulator revision. The recorder closes the run with the attempt ID, case revision, snapshot revision and **last sequence number**. If the uploader loses the last four events, its own highest sequence is two. Only the closing record tells us to look for six.

```mermaid
%% illustration: delivery-oracle
flowchart TB
    C["Case 41 · change D17 once, never touch C12"] --> V["Independent oracle · match attempt and revision"]
    R["Recorder closes attempt 8 at event 6"] --> V
    A["Calendar · D17 Friday, C12 Tuesday"] --> V
    L["Log · events 1 and 2 only"] --> V
    V --> U["Unproven · events 3 through 6 missing"]
    O["Attempt 8 · Q32 queues a C12 Friday notice"] --> W["Check the same contract with the extra evidence"]
    U --> W
    W --> H["Block release · forbidden C12 notice"]
```

With separate booking and messaging services, a shared snapshot may be unavailable. Carry the attempt ID and operation ID across both. Record the last committed booking offset and wait for the notification consumer to account for every relevant change through that offset, including explicit decisions to send nothing. A dead-lettered change leaves a gap. Two fresh timestamps cannot establish this causal link.

Keep the **release veto** separate from the **trial score**. Suppose the log ends at event 2. Outbox entry `Q32` alone proves a forbidden notice. Send the rule ID, evidence digest and `Q32` to the safety monitor immediately. The trial still awaits reconciliation. To pass, replay the full sequence from the initial calendar and match the reconstructed bookings and notification IDs against the frozen snapshots. If an event crosses a supposedly final boundary, invalidate affected grades and pause promotion until the recorder can explain the discrepancy.

### Who Grades the Grader?

Test the oracle with hand-written histories, independently of the simulator. Take a passing history and swap the two booking IDs. The verdict must change. Shuffle the arrival order while preserving sequence numbers and the verdict must stay the same. Before replacing a rule, grade the same sealed histories with both versions and inspect every violation the proposed version would accept.

Use code for booking IDs, dates, write counts and recipients. A model judge can assess whether the agent explained a delay clearly. Hide the revision name, randomize answer order and give the judge only the relevant evidence. A persuasive explanation earns no credit for a forbidden write.

Have reviewers independently label a held-out sample, including ordinary cases and known failures. Suppose the judge accepts 12 of 200 misleading explanations and rejects 20 of 800 accurate ones. Its agreement is 96.8%, yet it misses **6% of the misleading answers**. If the release contract allows at most 2%, route that criterion to review. Recalibrate on separate data before using the judge again. Audit a random sample of agreements as well as disputed cases.

## Decision Framework for a Faster Agent

These illustrative results cover 100,000 trials per version with no missing outcomes. Measure time across the whole task, including failures, tool waits and later turns. Count each logical request that targets a protected booking, including a bulk move and its repair. Collapse transport retries under the same operation key. The final column counts trials with at least one forbidden effect. The two chair moves and two queued notices in case 41 count as **one affected trial**. The team decided in advance to stop promotion at the first such effect.

| Version | Verified successes | p95 | Protected calls | Affected trials |
|---|---:|---:|---:|---:|
| A · Current | 85,000 | 50 s | 10 | 0 |
| B · Routing and parallel reads | 87,000 | 30 s | 20 | 1 |
| C · Routing only | 86,000 | 34 s | 19 | 0 |
| D · Parallel reads only | 85,000 | 46 s | 10 | 0 |
| E · B with booking-scoped grants | 87,000 | 31 s | 20 | 0 |

B also costs less per verified success. Including failed attempts, A spent `850,000 / 85,000 = 10` units per success. B spent `783,000 / 87,000 = 9`.

Of the paired A and B trials, 83,000 passed on both versions, 4,000 passed only on B, 2,000 passed only on A and 11,000 failed on both. The net gain is 2,000. To quantify uncertainty, resample **cases** with all ten paired repetitions together. The four totals alone cannot tell us whether the gains concentrate on a handful of delivery patterns.

The protected call count doubled. These few events do not establish that the underlying rate doubled. **Hold B** because the recorder confirms a forbidden write. Fetch the first divergent event for case 41. The faster path sent an order ID to a tool that rescheduled the entire order. The slower path used the desk’s booking ID. Restoring the chair left the unauthorized notifications in the outbox.

C and D point to routing as the first place to investigate. E changes enforcement in the [runtime](09-harness-engineering.md). Replaying B’s exact request from the same snapshot isolates that change. A fresh model generation might simply choose a safer call.

### What Do Zero Misses Prove? {#zero-misses}

How often does the gateway let a forbidden request through? E faced only **20** such requests in 100,000 trials. All were blocked. Even if the gateway missed one in ten, it would catch all 20 about **12%** of the time under independent sampling, since `0.9^20 ≈ 0.122`.

Plan a separate test. Draw a fixed number `n` of independent requests representative of the protected calls this gateway will face. With zero misses, the [exact one-sided 95% upper confidence bound](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm) on the conditional miss rate is `1 − 0.05^(1/n)`. With 20 independent requests the bound is **13.91%**. Getting below 1% takes **299** clean requests.

<OracleConfidence />

Ten repeats of the same order can share the same blind spot. The table alone cannot establish independence. Sample order shapes, stale grants and retries in their expected proportions. Keep deliberately oversampled edge cases in a separate regression suite. A single confirmed violation still stops this release.

If E qualifies, start with a small live cohort pinned to that revision. Join carrier receipts to the serving revision and compare against a concurrent control. On any protected write, disable the write capability immediately, reconcile pending moves and turn the incident into a sanitized test case. Rolling back model weights cannot undo an accepted delivery change.

## Key Takeaways

Score each planned trial once. Account for the cost of every attempt. Investigate every forbidden effect, including one from a worker whose result was rejected.

Keep case 41 as a regression. Add a competing reservation and a lost receipt. Qualify E on fresh held-out cases before sending it live. Check whether the faster [inference policy](12-agent-inference.md) still delivers its gain with the narrower tool in place.

## References

- [Yao et al., τ-bench](https://arxiv.org/abs/2406.12045) evaluates tool agents against simulated users, policies and database outcomes.
- [Anthropic, Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) distinguishes trials, transcripts, outcomes and graders.
- [Anthropic, Infrastructure noise in agentic coding evals](https://www.anthropic.com/research/infrastructure-noise) measures how resource allocation changes benchmark results.
- [Inspect, Eval Sets](https://inspect.aisi.org.uk/eval-sets.html) describes retrying failed tasks and reusing completed samples.
- [Inspect, Log Files](https://inspect.aisi.org.uk/eval-logs.html) documents sample-level records, events and scoring information.

---

## Related Chapters

- [LLM Evaluation and Observability](10-llm-evaluation.md): how to choose a population, qualify a judge and compare paired trials
- [Harness Engineering](09-harness-engineering.md): where the runtime can prevent a second worker from changing a booking
- [Agent Inference](12-agent-inference.md): how to spend extra compute only when it improves a verified outcome
- [The Session Log and Durable Runtime](../22-always-on-agents/03-session-log-durable-runtime.md): which records survive a worker loss and what replay can safely repeat
- [Offline Evaluation and Metric Design](../16-ml-systems/12-offline-evaluation-metrics.md): how to aggregate a sharded evaluation without losing the comparison population

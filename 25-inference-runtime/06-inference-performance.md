# Inference Performance Engineering

## TL;DR

Two engines serve the same 12,000 requests over ten minutes. The new one generates 25% more tokens per second and finishes 60 more answers correctly. It also delivers **600 fewer correct answers on time**. Should it ship?

Hold the interactive release. If the promise is 95 correct, timely answers per hundred requests, the new engine delivers 90. We will reconstruct that decision from a single user's timeline, then design a replay to find out who waited and why. All measurements in the example are illustrative.

## Choose a Unit of Success

Consider five visible tokens. The user sees three quick updates, a pause and two more updates.

| Token | Time since submission | Wait since previous token |
|---|---:|---:|
| 1 | 100 ms | First output |
| 2 | 110 ms | 10 ms |
| 3 | 120 ms | 10 ms |
| 4 | 310 ms | **190 ms** |
| 5 | 320 ms | 10 ms |

The average gap is $(320-100)/4=55$ ms. A dashboard with a 60 ms average target stays green. A customer promised no pause longer than 150 ms experienced a failure. Save the individual events so you can answer both questions later.

For each logical request record scheduled arrival $a$, actual send time, admission, first scheduled iteration, first useful output $t_1$, every subsequent visible token time $t_i$, terminal response and outcome. Attach workload class, input length, generated count, cache reuse, attempt ID, model and engine revision. Keep timestamps on a common monotonic clock for each measured interval. Use separate server spans to locate work.

For $n$ visible tokens with individual timestamps, define

$$
\mathrm{TTFT}=t_1-a,\qquad
\mathrm{ITL}_i=t_i-t_{i-1},\qquad
\mathrm{TPOT}=\frac{t_n-t_1}{n-1}\quad(n>1).
$$

TTFT is time to first token, ITL is one inter-token latency and TPOT is a per-request average after the first token. Here TTFT includes load-generator delay from the intended arrival. Also report actual-send to first output so a saturated client is visible. A one-token answer has no TPOT. A response without useful output is a failure or a separately documented empty response. Never assign either case a synthetic zero to improve percentiles.

For the five tokens above, TTFT is 100 ms, the largest ITL is 190 ms and TPOT is 55 ms. Many clients receive several tokens in a single network chunk. In that case report gaps between chunks and count how many tokens each contains. Stamping all tokens in a chunk with one arrival time creates artificial zero gaps. Record the engine's token times separately.

## Count the Intersection

Take one more step before computing a percentage. Mark each original request as passing only when the **same request** meets all its promises. If 95 customers got a correct answer and 95 got a timely one, anywhere from 90 to 95 of the 100 may have received both. Two separate dashboards cannot tell you which.

Define a workload-specific pass for an interactive task. Require a correct terminal response, first useful output within 300 ms, no visible stall above 150 ms and end-to-end completion within the task's deadline. A bulk job might need only a completion deadline. For an arrival cohort over interval $W$, goodput is

$$
G=\frac{1}{W}\sum_{i\in\mathrm{offered}}\mathbf 1\{\text{correct}_i\land\text{timely}_i\}.
$$

If correctness labels are unavailable online, call the measurement latency-qualified throughput and estimate quality separately on a blinded sample. Do not silently call every HTTP success correct. Count a retried logical request once, charge every attempt and retain the original deadline. Track policy rejections, server failures, client cancellations and measurement failures separately.

| Ten-minute replay | Baseline | Candidate |
|---|---:|---:|
| Offered logical requests | 12,000 | 12,000 |
| Correct completions | 11,700 | 11,760 |
| Correct and within every deadline | 11,400 | 10,800 |
| Generated tokens per second | 4,000 | 5,000 |
| Qualified requests per second | 19 | 18 |
| Qualified fraction of offered work | 95% | 90% |
| Total cost in illustrative currency units | 30 | 30 |
| Cost per 1,000 qualified answers | 2.63 | 2.78 |

The candidate loses about 5.3% of useful throughput. At equal spend the unit cost rises about 5.6%. If the release requires at least 95% qualified answers, the candidate misses the target even though it produces 60 more correct completions. Marginal p99 TTFT and p99 TPOT cannot reveal how often the **same request** meets both. Evaluate the conjunction per request before aggregating.

```mermaid
flowchart TD
    O["Scheduled arrivals"] --> C["Client event log"]
    O --> E["Engine trace"]
    C --> J["Join attempts to requests"]
    E --> J
    V["Independent task checks"] --> J
    J --> G["Deadline goodput and cost"]
```

### Score a cohort before aggregating

This Python check consumes one resolved record per offered request. Times are milliseconds relative to its original arrival. `finished` includes the terminal frame. A missing result stays in the denominator, and a one-token result has no inter-token gap.

```python
def qualifies(record):
    if record is None:
        return False
    times, finished, deadline, correct = record
    if not times or not correct:
        return False
    assert 0 <= times[0] <= times[-1] <= finished
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(g >= 0 for g in gaps)
    return (times[0] <= 300 and max(gaps, default=0) <= 150
            and finished <= deadline)

offered = ["a", "b", "c", "d", "e"]
records = {
    "a": ([100, 110, 120, 310, 320], 330, 500, True),
    "b": ([220], 235, 500, True),
    "c": ([100, 200], 210, 500, False),
    "d": ([300, 450], 500, 500, True),
}
passed = [key for key in offered if qualifies(records.get(key))]
assert passed == ["b", "d"]
print(len(passed) / len(offered))
```

The fraction is 0.4. Request A misses only the stall objective. Request C is fast but wrong. Request D lands exactly on the inclusive thresholds and E never returns. To calculate goodput, divide the number passing by the duration of the arrival window in seconds. In a real pipeline validate malformed records separately and retain the original trace for diagnosis.

## Replay the Workload Without Hiding Overload

Suppose the generator sends its next request only when a reply arrives. When the service slows down, the generator slows down with it. A graph may show a short queue precisely because the test stopped sending traffic at the worst moment.

Choose the arrival process to match the service. For independent arrivals, schedule requests in advance and keep sending on that clock (**open loop**). For a fixed population of users who wait before asking again, let completion trigger new work (**closed loop**). Report how closely the actual sends followed the intended pattern.

```text
start = monotonic_time() + warmup_margin
for item in recorded_arrivals:
    due = start + item.offset
    wait_until(due)
    submit_without_waiting(item, scheduled=due, deadline=due + item.slo)
close_arrival_cohort()
drain_until_last_deadline()
for request in all_offered_ids:
    attempts = join_client_and_engine_events(request)
    classify_missing_or_late_results(attempts)
    score_once(request, attempts, original_deadline(request))
```

The submission path needs bounded resources and an explicit record of unsent arrivals. If the generator cannot keep up, mark the run invalid for server capacity estimation and repair the generator. Count outcomes for the fixed arrival cohort through its deadlines. Do not count extra arrivals during the drain or silently discard requests still running when the timer ends. When reporting cost, include the resources consumed to drain the cohort and state the time denominator.

Preserve correlation between input length, output length, shared prefix, grammar complexity and arrival bursts. Shuffling tokens destroys locality. Replaying a single shared prompt can turn a cold workload into a cache benchmark. Run distinct cold-start, warm steady-state, burst and recovery experiments. Include a rolling worker replacement and a cache flush. Keep independent tenant scopes intact.

### A runnable experiment plan

1. Save a versioned, sanitized trace with relative arrival times, exact token lengths, expected task outcomes and cache families. Pin model, tokenizer, template, adapter, sampler, GPU topology, power policy and engine configuration.
2. Run an isolated short prompt and an isolated long prompt. Verify the dispatched kernels and numerical behavior. Warm graph buckets deliberately, recording startup cost separately.
3. Sweep offered load below saturation, near the first SLO breach and past it. Alternate baseline and candidate order. Repeat windows with independent seeds and comparable thermal conditions.
4. Save client events, engine spans, resource counters, errors and the realized workload mix. Stop if the generator falls behind or output validation fails. Keep those runs in the experiment record.
5. Replay the recovery window. Confirm that old queued work drains, expired requests leave the allocator and the system returns to normal without restarting the whole fleet.

Tools such as [vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/) and [GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) provide useful traffic and timing primitives. Check their event definitions and denominators against the product contract. A tool cannot infer whether a generated invoice reconciliation was correct.

## Move From a Symptom to a Kernel

Return to the 190 ms pause. In the trace, suppose it coincides with a long uncached prompt joining 64 active conversations. Replay once without that prompt, then insert it at the same point. Line up the user's gap with the scheduling decision, GPU launch, completion and network flush. If the GPU sat idle for most of those 190 ms, optimizing its matrix multiplication would address the wrong interval.

| Observation | Evidence to collect | One controlled intervention |
|---|---|---|
| Host gaps between short kernels | CPU scheduling, launch timestamps and graph fallback | Capture a supported decode shape |
| Long attention kernel on one step | Prefix length, tile path, HBM traffic and chunk size | Reduce that chunk while preserving total input |
| One rank enters a collective late | Rank arrivals, routing counts and link traffic | Rebalance hot experts or remap the parallel group |
| Engine output steady, client stalls | Proxy framing, output buffer occupancy and slow readers | Change flush policy with identical model work |
| Repeated prefill under pressure | Evicted positions and preemption events | Lower admission and reserve growth |

Use a system timeline first. Then profile a representative kernel with a tool such as [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html). Device events measure work on a stream. A CPU timer around asynchronous launches mostly measures submission unless synchronized at the correct boundary. Kernel profilers can replay kernels and perturb scheduling. Keep profiled runs separate from acceptance measurements.

### A bandwidth sanity check

The example model has about 11.06 GiB of BF16 weights. Assume one full weight read per step, effective 2 TiB/s of HBM bandwidth and no other traffic. The weight-only floor is about 5.4 ms. Sixteen active sequences with 8,192 positions each add 16 GiB of historical KV if read once in full. The corresponding bandwidth estimate grows to about 13.2 ms for the step. The same step advances 16 sequences by one token each. At that bound aggregate rate is about 1,210 tokens/s while one sequence sees about 76 tokens/s.

This is conditional on the traffic assumptions. Weight reuse across steps, replicated KV reads, windowing, compression, caches and sharding change them. Compare with measured HBM bytes and sustained bandwidth. If the trace moves half the assumed bytes, revise the model before claiming a hardware limit. If observed time greatly exceeds both compute and bandwidth floors, inspect overlap, small launches and synchronization.

## Quantify Uncertainty and Failure Headroom

Ten thousand independent requests place roughly 100 observations in the top percentile. A burst can make those observations highly correlated. Report cohort counts, interval estimates and repeated windows. When comparing two deployments on paired traffic, resample independent sessions or contiguous time blocks, preserving the pairing. Pooling millions of tokens from a handful of long sessions can make a fragile result look precise.

Suppose a replica sustains 18 qualified requests per second at an offered load that satisfies the acceptance fraction. A forecast needs 120 **qualified** requests per second. Seven replicas give a nominal 126. With one lost they provide only 108. Eight give 126 after one loss under ideal balancing. This is a lower-bound plan. Validate with realistic routing, cache misses after failure and the offered rate needed to produce those 120 successes. A throughput point that misses the acceptance fraction cannot be used as SLO capacity.

## Failure Modes

- **Coordinated omission.** A blocking generator reduces demand when the service slows. Compare scheduled arrivals with actual sends and run an independent arrival trace.
- **Survivorship bias.** A lower p99 after a timeout change can mean slow requests disappeared from the sample. Reconcile every offered ID before celebrating.
- **Mismatched cache states.** A warm candidate against a cold baseline measures reuse. Reset or prime both pools consistently.
- **Unbounded retries.** A client retry can double work exactly as the queue fills. Cap retries under the original deadline and include all attempt costs.

## Decision Framework

Reject the illustrative candidate for the interactive workload. Test a smaller prefill quantum on an otherwise unchanged replay and inspect the slowest cohort first. If total throughput falls but deadline-qualified work rises, compare unit cost and recovery headroom before proceeding. Canary with a predeclared rollback threshold for errors, quality, stall rate and free-page pressure. Record the operating range, including the first offered load at which the system stops meeting its promise.

## Did the Canary Meet Its Promise?

In 100 seconds the service receives 1,000 distinct requests. Thirty produce wrong answers and 40 miss at least one deadline. Ten belong to both groups. Twenty successful requests required a retry within their original deadlines. All outcomes are known. Does this pass a 95% release rule? What is the goodput?

::: details Check your reasoning

There are $30+40-10=60$ distinct failures. The 940 successes give 94% and 9.4 correct, timely responses per second. Hold the release.

The 20 retried requests are already in the 940. Count them once for user outcomes. Charge the work of both attempts when estimating cost. Restarting the deadline at retry would change the promise.

:::

**Try the same rule on an agent.** A customer asks to move the desk delivery to Friday and leave the chair alone. The agent moves both deliveries and then moves the chair back. It finishes on time. Does this request belong in the 940? Check the [change history and notifications](../17-llm-systems/13-agent-evaluation-infrastructure.md) before counting it.

## Key Takeaways

1. Compute success on the same logical requests that entered the system, including retries and missing outcomes.
2. Reproduce the load shape and trace the critical path before optimizing the hottest kernel.
3. Plan capacity from a sustainable SLO-compliant point, then test loss of a worker and its cache.

## References

Use the metric papers to choose a population and the tool guides to check exactly which events the measurement records.

- [Zhong et al., DistServe](https://arxiv.org/abs/2401.09670)

- [Revisiting SLO and Goodput Metrics in LLM Serving](https://arxiv.org/abs/2410.14257)

- [vLLM, Serving Benchmark CLI](https://docs.vllm.ai/en/latest/cli/bench/serve/)

- [NVIDIA, GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html)

- [NVIDIA, Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

- [Williams et al., Roofline](https://doi.org/10.1145/1498765.1498785)

---

## Related Chapters

- [Anatomy of an Inference Request](01-inference-request.md): which events define the beginning and end of useful output
- [Inference Engine Architecture](04-inference-engines.md): how to test a suspected scheduling or execution cliff
- [GPU Inference Internals](../17-llm-systems/11-gpu-inference-internals.md): how to interpret the gap between a roofline and a trace
- [SLOs and Error-Budget Control](../11-observability/05-slos-error-budgets.md): how a workload-level objective becomes an error budget
- [ML Capacity and Cost Planning](../16-ml-systems/14-ml-capacity-cost-planning.md): where failure headroom enters a financial capacity plan

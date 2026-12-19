# Reactions and Leaderboards

## TL;DR

A user taps like, sees a timeout, removes the like on a second device and retries the original request. Which state wins? Now put the post on a live leaderboard. A duplicate increment can change a prize even when the user's button looks right.

Keep three distinct records. The authoritative fact is whether a user likes a post. The displayed count is a projection of those facts. The leaderboard is a ranking of complete post totals at a named point in time. Each step discards information. Recovery must start far enough upstream to recover what was lost.

## Requirements and Contract

Assume one current reaction per user and post. A successful write must survive a retry and immediately determine the button shown to its author. Public counts may lag by five seconds in normal operation. The public top 100 refreshes every minute. A prize decision requires a reproducible snapshot. All figures below are illustrative.

| Operation | Return | Failure contract |
|---|---|---|
| PUT /posts/P/my-reaction with desired boolean, operation ID and expected revision | Accepted revision and state | Same operation returns the original receipt. A different payload under that ID is rejected. |
| GET /posts/P/my-reaction | Current state and revision | Route to the authority if a replica cannot satisfy the caller's minimum revision. |
| GET /boards/B?edition=E | Ranked post IDs, totals, cutoff and next cursor | Never silently switch editions between pages. Request a restart if E has expired. |

Derive the actor from the authenticated session. Check visibility before accepting a write and before returning board entries. Suppressing a newly private post takes precedence over filling every public slot. Keep an access-controlled audit copy for a disputed award under the applicable retention policy.

## Write Path

Partition by a hash of the actor and post together. A viral post spreads across writers. Store the following records on the same shard.

| Key | Value | Purpose |
|---|---|---|
| (post, actor) | active, revision | Serialize one person's intent |
| (actor, post, operation) | request digest, original result | Resolve a lost response |
| (post, actor, revision) | old state, new state, bucket, delta | Durable outbox entry for a real transition |

In one transaction, claim the operation ID, then create the initial inactive row if absent and lock it. Compare the expected revision only after checking for a saved receipt. Reject stale new requests. A change increments the revision and emits +1 or −1. A no-op saves a receipt without emitting a delta. Commit before replying. Preserve the revision on removal. Deleting the row would allow a stale command expecting revision zero to recreate it.

| Arrival | Authority after processing | Effect on total |
|---|---|---|
| A sets true at revision 0, response lost | true, 1 | +1 |
| B reads 1 and sets false | false, 2 | −1 |
| A returns with its original ID | false, 2. Return A's historical receipt for 1. | 0 |
| A returns with a fresh ID but expects 0 | Reject the conflict. Current revision is 2. | 0 |

An old receipt answers whether a command succeeded. A client that has already seen revision 2 must ignore revision 1 when painting the button. After receipt retention expires, the revision guard still blocks stale changes, but the service may no longer be able to reproduce the original response.

## From Hot Keys to Complete Totals

Suppose a single post receives 120,000 transitions/s. A bucket worker sustains 3,000/s at the target latency. Forty buckets leave no slack. With 64 uniformly loaded buckets the mean is 1,875/s. A bucket at twice the mean still overloads. Measure the busiest bucket before release.

Route every actor for P to a stable bucket. Within each ordered input partition, atomically persist the last applied offset with the bucket updates. Reject duplicate offsets and stop at gaps. This requires an input log with one logical occurrence per transition. If outbox publication can repeat at new offsets, deduplicate transition IDs before counting, or retain each actor's last revision and state and derive the change against that state. Never add a delta twice merely because the broker assigned it two offsets.

Once per second each dirty bucket publishes an absolute subtotal and a monotonic sequence. The post owner replaces its previous contribution only with a newer sequence, adjusting the total by the difference. Sixty-four busy buckets now send at most 64 normal updates/s for that post. Retries and recovery add traffic. During rebucketing build a new generation from a consistent cut and catch it up before switching. Summing both generations counts the same people twice.

## Ranking and Publication

Assign each complete post total to exactly one ranking shard. Order by descending count, then ascending immutable post ID. At a consistent cut, merge the top 100 from each shard. For 128 shards the coordinator receives at most 12,800 candidates. Any omitted post already has 100 posts ahead of it on its own shard under the same total order. It cannot be in the global top 100.

**Where does the proof break?** Suppose two shards store partial counts. A has 60 on each. B has 70 only on the first and C has 70 only on the second. Local winners B and C hide A's 120. Increasing the candidate list by a fixed factor cannot generally repair this. Combine contributions per post before pruning.

A second trap is filtering after pruning. For a regional board, rank eligible posts within that region before selecting candidates. For a personalized visibility rule, either request deeper pages until the remaining upper bounds cannot beat the cutoff or explicitly offer an approximate result.

## Failure and Recovery

A live board can serve its previous edition with its age displayed when a shard stalls. For an award, define the cutoff by committed source positions. Capture a consistent snapshot with its corresponding log positions, or coordinate an ingestion barrier across all owners. Freeze eligibility at the same cut. A vector sampled independently does not by itself prove a common wall-clock deadline.

Build immutable partials through the cut without mixing in newer writes. Require a completion marker from every partition, including quiet ones. Persist the cut, ranking rule version, input generation and result digest in the edition manifest. Publish by conditionally moving one pointer after verification. A restarted publisher must recognize an already published edition. Roll back a bad display by repointing the live board. A prize already paid requires a separate correction process.

### Tracing an extra vote through the pipeline

Suppose a worker crashes after incrementing a bucket but before acknowledging its input. After restart the leaderboard shows one extra reaction, even though each user sees the right button state. Compare the stages at a common input offset.

1. Replay the affected partition from a checkpoint into a shadow generation. Compare distinct transition IDs with applied offsets. The same ID at two offsets implicates publication or consumer deduplication.
2. Compare each bucket with an independent count of active rows at the same cut. Correct buckets and a wrong post total implicate subtotal replacement or a generation overlap.
3. Compare complete totals with a full sort. Include ties at ranks 100 and 101, an empty partition and the split-winner example above. Compare ordered IDs, not just the sum of counts.
4. Hold back one completion marker. Public reads should retain the previous edition. Award publication must stop. Restore the marker and repeat publication twice. Expect one immutable result and one externally recorded award per winner.

## Publication Decisions

| Evidence at the cutoff | Live board | Awards |
|---|---|---|
| A partition is missing | Keep the last complete edition and display its age | Wait for the missing position |
| All positions arrived but the independent ranking disagrees | Keep the last verified edition | Rebuild and compare the ordered winners, including ties |
| The ranking matches but a payout response is missing | Publish the verified ranking | Reconcile the original payout ID before retrying |

A freshness target governs what viewers can see. A prize requires a reproducible ranking and evidence that each winner was paid once.

## References

- [HTTP Semantics, idempotent methods](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2) defines the intended effect of repeated requests.
- [PostgreSQL INSERT](https://www.postgresql.org/docs/current/sql-insert.html) describes conflict handling for the initial row and operation key.
- [Redis sorted sets](https://redis.io/docs/latest/develop/data-types/sorted-sets/) describes a candidate ranking index. Check tie ordering against the contract before choosing a traversal direction.

---

## Related Chapters

- [Idempotency and Operation Identity](../01-foundations/08-idempotency.md): explains the lifetime of an operation receipt
- [Transactional Outbox, Inbox, and CDC Publication](../05-messaging/07-outbox-pattern.md): traces the failure between commit and publication
- [Stream Execution](../13-data-pipelines/02-stream-processing.md): covers state recovery and consistent cuts
- [Ad Click Aggregation](./04-ad-click-aggregation.md): contrasts reversible reactions with billable events

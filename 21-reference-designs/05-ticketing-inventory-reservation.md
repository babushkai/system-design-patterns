# Ticketing and Inventory Reservation: Holds, Contention, and Fair Admission

## TL;DR

Selling a fixed inventory, whether seats, rooms, or limited stock, has one invariant that cannot be relaxed: the number sold plus the number held never exceeds the number that exists. Everything else in the design is a consequence of defending that invariant while a payment, which takes minutes and happens in someone else's system, is in progress, and while far more buyers than items arrive in the same second.

Three mechanisms carry the design. A **hold** is a time-limited claim that reserves an item before payment and expires on its own, turning a multi-minute purchase into two short atomic steps. **Conditional writes** on the authoritative inventory record make the invariant a property of the database instead of a property of application logic, which is the only place it survives concurrency. **Admission control** in front of the purchase path, usually a waiting room, converts a stampede into a queue so that the contended records see a rate they can serve. The recurring mistakes are equally consistent: checking availability and then writing in separate steps, letting correctness depend on a background sweeper, and treating a successful payment as proof that the hold was still valid. [Stripe](../08-case-studies/06-stripe.md) covers the payment state machine; this design covers the inventory side of the same transaction. All capacity figures are illustrative.

## Requirements and Contract

Selling tickets to a popular event is a problem of extreme contention over a small, fixed supply. A stadium has a certain number of seats, each can be sold once, and at the moment sales open, the number of people trying to buy may exceed the number of seats a hundredfold. Selling the same seat to two people is the one thing the system must never do, and it must hold to that while under a load far above its ordinary level.

The correctness requirement is met at the database, by making the act of claiming a seat conditional on the seat being free, so that of any number of simultaneous attempts exactly one succeeds. That part is well understood. The harder questions concern everything around it. A customer needs time to enter payment details, so a seat has to be held for them, and a hold that is never released is a seat that is never sold. If every buyer attempts the same few seats, nearly all the attempts fail and are wasted. And the surge at the opening of sales will overwhelm any system that tries to serve everyone at once, so the fairest and most stable designs admit buyers gradually through a waiting room, keeping the load on the reservation system within what it can handle.

**Functional.**

- Show availability for an event or product.
- Let a buyer hold specific items or a quantity for a limited time.
- Convert a hold into a sale when payment succeeds; release it when payment fails, the buyer abandons, or time runs out.
- Enforce per-buyer limits.
- Admit buyers fairly when demand exceeds capacity.

**Contracts.**

| Property | Contract |
|---|---|
| No oversell | For every inventory unit, `sold + held <= capacity` at all times, under any interleaving and after any crash |
| Hold exclusivity | An item has at most one unexpired holder |
| Hold expiry | A hold that is past its deadline confers no rights, whether or not anything has cleaned it up |
| Sale finality | A confirmed sale is never reassigned; a charge without a sale is refunded automatically |
| Idempotency | Retrying a hold or confirm request produces no additional hold or sale |
| Availability display | Advisory and possibly stale; only the write path is authoritative |
| Fairness | Stated explicitly, for example arrival order after the sale opens |

Overselling is a policy question as well as a correctness one. Airlines overbook deliberately against expected no-shows. The invariant is whatever the business defines; the design's job is to make the defined limit impossible to exceed by accident.

## Primary Evidence and Scope

| Source | What it establishes | Boundary |
|---|---|---|
| O'Neil, The Escrow Transactional Method (ACM TODS, 1986) | Concurrent updates to an aggregate quantity are safe when each transaction first sets aside the amount it may need, so the constraint holds under every commit order | Aggregate quantities, not individually identified items |
| Garcia-Molina and Salem, Sagas (SIGMOD 1987) | A long activity as a sequence of local transactions with compensations | Compensation must be semantically valid |
| Helland, Life beyond Distributed Transactions (CIDR 2007) | Entities updated by single-entity transactions, coordinated by messages and tentative operations that are later confirmed or cancelled | An architectural position paper |
| Bailis et al., Coordination Avoidance in Database Systems (VLDB 2015) | Whether an invariant can be preserved without coordination is decidable from the invariant and operations; a lower bound on a decremented counter is not such an invariant | Analysis framework and benchmarks of that paper |
| PostgreSQL documentation | Row-level locks, and `SKIP LOCKED` for taking unlocked rows without waiting | One database's semantics |

## Purchase State Machine

```mermaid
stateDiagram-v2
    [*] --> Available
    Available --> Held: hold (conditional write)
    Held --> Available: cancel or expiry
    Held --> Sold: confirm with valid hold
    Sold --> Available: refund or cancellation policy
    Sold --> [*]
```

A purchase is two short transactions with an external wait between them:

1. **Hold.** Atomically move items from available to held, recording holder and deadline. Fails if any item is not available.
2. **Pay.** Outside the inventory system. May take minutes, may time out with an unknown result.
3. **Confirm.** Atomically move the items from held to sold, **only if** the hold still belongs to this buyer and has not expired.

The condition in step 3 is the part most often omitted. Payment success and hold validity are independent facts decided by different systems, and the design must handle every combination.

## The Authoritative Write

The invariant has to be enforced where concurrent writers meet, which is the storage engine. Application code that reads availability, decides, and then writes is a check-then-act race: two requests read "available" before either writes.

**Identified items (assigned seats).** Each seat is a row. A hold is a conditional update that succeeds only from the available state or from an expired hold:

```sql
-- Inside one transaction, lock all requested seats in ID order first.
SELECT id FROM seats WHERE event_id = :event AND id = :seat FOR UPDATE;
SELECT clock_timestamp() AS decision_time;
-- Bind this result once for the whole set.
UPDATE seats
   SET state = 'held', holder = :buyer, hold_id = :new_hold_id,
       hold_expires = :decision_time + interval '8 minutes'
 WHERE event_id = :event AND id = :seat
   AND (state = 'available'
        OR (state = 'held' AND hold_expires <= :decision_time));
-- one row updated means the hold was acquired; zero means someone else has it
```

The update either changes the row or does not, atomically. No prior read is trusted. Holding several seats is one transaction that succeeds only if every row is updated.

For "any N adjacent or best-available seats", selecting candidates and locking them invites lock waits and deadlocks when many buyers want the same block. **Documented, PostgreSQL:** `SELECT ... FOR UPDATE SKIP LOCKED` returns rows that are not currently locked and skips the rest instead of waiting, which lets concurrent buyers each take a different free block.

Sample time after lock acquisition. PostgreSQL fixes `now()` at transaction start, which can precede a long lock wait. At equality the old hold has expired. `SKIP LOCKED` can skip a seat in the middle of a row. Check physical adjacency and count before committing. A short result can mean contention, so it cannot establish a sellout.

**Counted inventory (general admission, stock).** The record is a quantity, and the hold is a conditional decrement:

```sql
UPDATE inventory
   SET available = available - :n
 WHERE item = :item
   AND :n > 0 AND available >= :n;
```

This is correct and, on a popular item, a single hot row. Every buyer contends for the same lock. The isolation subtleties are in [Isolation Levels](../01-foundations/02-isolation-levels.md).

### Relieving the Hot Counter

**Documented, O'Neil:** the escrow method lets many transactions update one aggregate concurrently by having each reserve its amount first; because the reserved total never exceeds what exists, the constraint holds regardless of the order in which they commit.

Applied as a design, split the quantity into **allocations**: give each of `k` shards, application nodes, or regions a portion of the stock, let each decrement its own portion locally, and rebalance unused allocation in the background. Contention drops by a factor of `k`. The cost appears at the end: when total stock is low, one allocation may be empty while another still has units, so a buyer can be refused while stock exists. Rebalance aggressively as stock runs down, or collapse to a single counter for the last units.

**Documented, Bailis et al.:** a constraint such as "the counter never goes below zero" under concurrent decrements cannot be maintained without coordination. Escrow does not avoid the coordination; it moves it out of the hot path into the allocation step.

The alternative for extreme contention is a single-writer design: one process per event owns the inventory in memory, applies requests in sequence from a durable log, and never takes a lock at all. That is the approach of [Order Matching Engine](./06-order-matching-engine.md), and it suits the largest on-sales.

## Expiry Without a Sweeper

A hold must stop conferring rights at its deadline even if every background job is down. Make expiry a **predicate evaluated on read and on write**, as in the update above, not an action performed by a cleaner. A sweeper may still run to release rows eagerly and keep counts tidy, but if it stops, the only effect is that expired holds are reclaimed lazily by the next buyer.

Use one clock, the database's, for both setting and testing deadlines. Deadlines compared across application servers with skewed clocks expire early for some buyers and late for others. See [Distributed Time](../01-foundations/05-distributed-time.md).

For counted inventory, a hold is a row in a holds table plus the decrement. Expiry returns the quantity. Because that return is an increment performed by a cleaner, it must be idempotent per hold, or a retried sweep credits stock twice and the system oversells.

## Payment and the Late Success

Payment is an external effect with three outcomes: success, failure, and unknown. Combined with a hold that may or may not still be valid, there are cases the happy path never exercises.

| Payment | Hold at confirm time | Action |
|---|---|---|
| Succeeded | Valid | Confirm the sale |
| Terminal failure | Any | Release only a matching original hold |
| Succeeded | Expired, items still free | Refund unless the buyer authorized atomic reacquisition |
| Succeeded | Expired, held again or resold | Refund automatically; tell the buyer clearly |
| Unknown | Any | Keep the original expiry. Query the provider or wait for its callback, then apply a row above |

Three practices shrink the bad cases:

- **Authorize, then confirm, then capture.** Place a payment authorization first, confirm the sale, and capture funds only after the sale is recorded. A failure between steps leaves an authorization to void, not a charge to refund.
- **Extend the hold when payment begins.** The hold deadline should exceed the payment timeout, with the extension itself a conditional write.
- **Make confirm idempotent.** The payment provider's callback and the buyer's browser redirect both trigger confirm, often concurrently. The second must be a no-op that returns the first's result.

The compensation logic is a saga; the general treatment is in [Effect Commit Protocols for Workflows](../18-workflow-job-systems/06-retry-idempotency-compensation.md) and [Idempotency and Operation Identity](../01-foundations/08-idempotency.md).

## Admission and the Waiting Room

When two million people want fifty thousand seats, most requests cannot succeed no matter how the inventory path is built. Letting them all reach it guarantees lock contention, timeouts, and retries that make the experience worse for the buyers who could have succeeded.

**Reference design:** a waiting room in front of the purchase flow.

```mermaid
flowchart LR
    B[Buyers] --> WR[Waiting room<br/>static page + queue position]
    WR -->|admit at controlled rate| TOK[Signed admission token]
    TOK --> SM[Seat selection]
    SM --> H[Hold service]
    H --> INV[(Inventory, authoritative)]
    H --> PAY[Payment]
    PAY --> C[Confirm]
    C --> INV
    INV -.->|availability feed| WR
```

- The waiting room is served from static, cacheable infrastructure and keeps buyers out of the dynamic path.
- Buyers are admitted at a rate the hold and payment services sustain, and receive a signed, expiring token. The purchase path rejects requests without one.
- When inventory is exhausted, the room says so, and nobody else is admitted.

Fairness is a product decision with engineering consequences. Strict arrival order rewards fast networks and automation. Assigning random positions to everyone who arrived before the opening time removes the advantage of arriving a millisecond earlier. State the rule publicly; it will be examined.

Abuse controls belong here as well: per-account and per-payment-method purchase limits, a cap on simultaneous holds per identity, and bot detection before admission. Without a cap on holds, an attacker can reserve the entire inventory repeatedly without paying and deny the sale to everyone. The limiter mechanics are in [Rate Limiting](../06-scaling/05-rate-limiting.md).

## Availability Display

A seat map is stale the moment it renders. Treat it as a hint: serve it from a cache or a replica with a short lifetime, push updates where practical, and design the interface for the common case where a displayed seat is gone by the time the buyer clicks. A failed hold should offer alternatives immediately, not an error that invites a manual retry storm against the hottest rows.

## Capacity Model

Assume 50,000 seats, two million buyers arriving in the first minute, two seats per order, a three-minute median checkout, and an eight-minute hold.

```text
without admission    = 2,000,000 x 5 requests / 60 s    = 167,000 requests per second on the hold path
orders needed        = 50,000 / 2                       = 25,000
assuming 1,000 successful holds/s while open, 60% convert
  expected holds       = 25,000 / 0.60                ≈ 41,667 holds (41.7 active seconds)
hot counter ceiling  = 1 / 5 ms lock hold               = 200 transactions per second on one row
```

The first 25,000 holds yield about 15,000 orders. Another 20,000 seats must return to circulation. The 41.7 seconds count only active acquisition time. Wall time depends on abandonment, expiry and further waves. Even the admitted rate exceeds the single counter ceiling.

```text
seats held after 25 s of admission at 1,000 buyers/s x 2 seats = 50,000
```

Every seat is held within half a minute, the event appears sold out, and the unconverted 40% return on release or expiry. Buyers who left are gone. Admit in proportion to remaining inventory, keep holds short, release immediately on abandonment, and tell waiting buyers that held seats may return.

## Failure Traces

### Check, then write

1. Two requests read seat 14C as available.
2. Both write `state = 'held'` unconditionally.
3. The second write overwrites the first; both buyers proceed to pay.
4. Two confirmed sales exist for one seat.

The availability read must not be the gate. The conditional write is.

### Paid after expiry

A buyer's bank takes nine minutes to approve. The hold expired at eight; another buyer holds the seats. The payment callback confirms without checking the hold, and the seat is now sold twice, or the buyer is charged for nothing. Confirm conditionally, and automate the refund path for the case where the items are gone.

### The sweeper outage that froze inventory

Expiry is implemented only by a scheduled job that sets expired holds back to available. The job fails for an hour. Every abandoned hold stays held and the event shows no availability while half the seats are unclaimed. With expiry as a predicate in the hold statement, the next buyer simply takes the seat.

### Hold squatting

A script opens thousands of sessions, holds every seat, lets the holds lapse, and repeats. No seat is ever sold. Cap concurrent holds per account, per payment instrument, and per admission token, and shorten the hold for buyers who have not entered payment.

### The retried hold

A buyer's hold request times out at the gateway but succeeded in the database. The client retries and holds two more seats. The buyer now holds four and other buyers see less inventory. Key hold requests by an idempotency key and return the original hold on retry.

### Double credit on release

A sweeper releases an expired quantity hold by adding back to the counter, crashes before marking the hold released, and on restart adds it back again. Available stock now exceeds reality by that amount, and the system oversells later, far from the cause. Make release a single transaction that changes the hold's state and the counter together, conditional on the hold not already being released.

## Operations and Verification

Track holds created, confirmed, expired, and cancelled; hold-to-confirm conversion and duration; conditional-write failure rate by cause; lock wait time on inventory rows; payments succeeded with invalid holds and their resolution; refunds issued automatically; queue depth and admission rate; and, continuously, an invariant check that `sold + held <= capacity` for every unit and that no item has two live holders.

Verify with concurrency tests that would fail a naive design: thousands of simultaneous holds for the last unit, asserting exactly one success; confirm racing with expiry; duplicate confirm callbacks; a killed sweeper; and a process crash between payment success and confirm. Run a full on-sale rehearsal at the expected arrival rate with the waiting room in place.

## Staff Review

### Can you defend the last seat after a lost response?

**Review brief.** Two million buyers arrive in a minute for 50,000 seats. A buyer can open two tabs. The bank may report a capture nine minutes after checkout began. You have eight-minute holds, one write region per event and a waiting room. Decide which operations must stop if that region becomes unreachable. Write down what you will return when the client retries after a timeout.

#### Work backward from a disputed charge

At 12:00 the database commits hold H1 on 14C. The response is lost. A retry with the original key recovers H1 and the buyer starts payment P1. At 12:08 the same buyer acquires H2 for 14C in another tab. At 12:09 the provider reports that it captured payment P1 for H1. The buyer ID matches, the seat matches and the current deadline is in the future. **Every one of those checks passes for the wrong purchase.**

A request identifies an attempt to create a hold. A hold identifies one interval of ownership. A payment identifies a movement of funds. Each identity answers a different recovery question.

| Interface | Durable identity | Result after a lost response |
|---|---|---|
| `POST /events/E/holds` with seats and an idempotency key | Unique `(event, buyer, key)` with a canonical request digest | Same input returns the original hold ID and deadline, even after expiry. Reject a changed seat list under the same key. |
| `GET /holds/H1` | Immutable hold ID, checked against the authenticated buyer | Return current status and the original deadline. A stale seat map cannot extend it. |
| Payment notification | Unique `(provider, account, payment_id)` bound to H1, amount and currency | Authenticate the notification. Resolve the persisted payment binding before reading the current seat owner. |
| Refund dispatch | Unique `(payment_id, full_refund)` in this single-capture design | Retry the same provider operation or reconcile its result before issuing another. |

**Commit boundary.** Route every mutation for E to its fenced owner. Keep its seats, holds, operation receipts and outbox together. In one transaction, claim the request key, lock the distinct requested seats in canonical order, read the database clock, update every seat and save the receipt. Roll back the entire set on a conflict. An ambiguous timeout goes back to the same owner with the same key. Retain the receipt beyond the longest supported replay horizon. A fresh key represents a new attempt.

Allow one winning capture per hold. Enforce uniqueness on the order’s hold ID and reconcile any additional capture against the winner. For a capture, first lock the payment record and return a previously committed disposition on replay. Lock the seats, then sample the clock once. The essential guard for each row is:

```sql
UPDATE seats
   SET state = 'sold', order_id = :order_id
 WHERE event_id = :event AND id = :seat
   AND state = 'held' AND hold_id = :payment_hold_id
   AND hold_expires > :decision_time
RETURNING id;
```

Check the entire set **before** applying the updates. If any row fails, leave all seats untouched. Under the strict policy below, record the captured payment as refund due and enqueue its compensation in the same commit. A successful transaction records the order, payment disposition and ticket issuance intent together. Keep provider calls outside the locks. A second delivery of P1 must find the disposition before it sees a sold seat and mistakenly schedules a refund.

<HoldRace />

#### What would make you stop the sale?

At 1,000 admissions per second and two seats per buyer, 25 seconds can consume all free inventory. A three-minute median checkout means conversion data arrives too late to control that first wave. If the inventory feed is five seconds behind, up to 10,000 seats of attempted demand can already be in flight. Reserve admission capacity for outstanding tokens. Never use that estimate as authority to sell.

Keep browsing open through a partition with a visible freshness warning. Pause new grants and confirmations for the affected event until the old writer is fenced and the successor has every acknowledged mutation. A separately durable callback inbox can still accept payment evidence. Without one, return a retryable failure and reconcile from the provider. A missing decision is a reason to investigate, never proof that no money moved.

**Release test.** Drop the reply after the hold commits. Deliver P1 twice after H2 takes over. Crash the refund worker after the provider accepts the refund but before it saves the receipt. Verify one H1, H2 untouched, zero tickets for P1 and exactly one external refund. Join the provider ledger to the order and compensation records to verify the last assertion. A database-only count cannot establish it.

Next review → [Can the seat map and the receipt disagree?](../01-foundations/04-consistency-models.md#staff-review)

## Design Review Questions

1. Which single statement or operation enforces the no-oversell invariant, and can any code path write inventory without going through it?
2. Does a hold stop conferring rights at its deadline if every background job is stopped?
3. Which clock sets and tests hold deadlines?
4. What happens when payment succeeds after the hold has expired, in each of the two sub-cases?
5. What happens when the payment result is unknown?
6. Are hold, confirm, and release each idempotent, and what are their keys?
7. What rate reaches the contended inventory record during the first minute of a sale, and what enforces that rate?
8. How many holds can one identity keep at once, and for how long without paying?
9. What does the buyer see when a displayed seat is no longer available, and does that response create a retry storm?
10. Which continuous check would detect an oversell, and how quickly?

## References

- [O'Neil, *The Escrow Transactional Method* (ACM TODS, 1986)](https://doi.org/10.1145/7239.7265)
- [Garcia-Molina and Salem, *Sagas* (SIGMOD 1987)](https://doi.org/10.1145/38713.38742)
- [Helland, *Life beyond Distributed Transactions: an Apostate's Opinion* (CIDR 2007)](https://www.cidrdb.org/cidr2007/papers/cidr07p15.pdf)
- [Bailis et al., *Coordination Avoidance in Database Systems* (VLDB 2015)](https://www.vldb.org/pvldb/vol8/p185-bailis.pdf)
- [PostgreSQL, Date/Time Functions](https://www.postgresql.org/docs/current/functions-datetime.html)
- [Stripe, Webhooks](https://docs.stripe.com/webhooks)
- [PostgreSQL documentation, *SELECT* (the locking clause and `SKIP LOCKED`)](https://www.postgresql.org/docs/current/sql-select.html)
- [PostgreSQL documentation, *Explicit Locking*](https://www.postgresql.org/docs/current/explicit-locking.html)
- [AWS Solutions, *Virtual Waiting Room on AWS*](https://aws.amazon.com/solutions/implementations/virtual-waiting-room-on-aws/)

---

## Related Chapters

- [Isolation Levels](../01-foundations/02-isolation-levels.md): why a read followed by a write is not a check, and what a conditional update guarantees
- [Idempotency and Operation Identity](../01-foundations/08-idempotency.md): keys for hold, confirm, and release so a retry changes nothing
- [Stripe](../08-case-studies/06-stripe.md): the payment state machine on the other side of the hold, including unknown outcomes
- [Effect Commit Protocols for Workflows](../18-workflow-job-systems/06-retry-idempotency-compensation.md): compensation when payment and inventory disagree
- [Distributed Transactions](../02-distributed-databases/07-distributed-transactions.md): the alternatives to holds, and what they cost across services
- [Rate Limiting](../06-scaling/05-rate-limiting.md): admission tokens and per-identity caps in front of the contended records
- [Order Matching Engine](./06-order-matching-engine.md): the single-writer design for when one record is hotter than locks allow

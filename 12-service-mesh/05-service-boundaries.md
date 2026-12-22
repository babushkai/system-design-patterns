# Service Boundaries and Decomposition: Where to Cut and When Not To

## TL;DR

A service boundary is three decisions that usually get made as one: how the code is divided, which process runs it, and which component has authority over each fact. The first is cheap to reverse, the second takes weeks, and the third can take years. Most failed decompositions moved the processes apart and left the data shared, which buys every cost of distribution and none of the independence.

Cut where decisions change independently, and keep together whatever a single rule must check at commit. Our default is a modular monolith with enforced interfaces and private tables. A component leaves it when a named force (scaling shape, failure containment, security scope, release cadence, ownership) has been measured and a cheaper step has been tried.

The number to watch is $p$, the fraction of changes that cross the proposed boundary. It can be estimated from version control before anything is built, and it has a break-even point above which the split makes delivery slower regardless of tooling.

This chapter decides where a boundary goes. [API Design and Evolution](./04-api-design-patterns.md) covers the contract placed on it, [Distributed Transactions](../02-distributed-databases/07-distributed-transactions.md) covers atomicity when a rule must span it, and [Service and Platform Migration](../15-deployment/06-migration-strategies.md) covers moving live traffic across it.

---

## What a Boundary Actually Separates

"We should split orders into its own service" sounds like one proposal. It contains three, and they have very different price tags.

The first is about source code: other modules may use orders only through a declared interface. The second is about processes: orders is built, released, scaled, and crashed on its own. The third is about data: orders is the only component that may write order facts, and the only one that decides what they mean.

| Boundary | What it separates | What it buys | What it costs | Time to undo |
|---|---|---|---|---|
| **Module** | Names and dependencies in source | Local reasoning, parallel work | A CI check and the discipline to keep it | Days |
| **Process** | Release, memory, CPU, crashes | Independent rollout and scaling, crash containment | Network calls, version skew, another pipeline and pager | Weeks |
| **Data authority** | Who may write a fact and define its meaning | Private schema, free choice of storage | No joins, no shared transaction, reconciliation | Months to years |

The three can be adopted separately, and the combinations are where the interesting designs live. Module boundaries without process boundaries give a modular monolith. Data authority without process boundaries, meaning private schemas inside one deployment, is the most useful intermediate state in this chapter. Process boundaries without data authority give a distributed monolith, the one combination with nothing to recommend it.

**Documented (Ghemawat et al., 2023):** a group at Google argues that microservices conflate logical boundaries, how code is written, with physical boundaries, how it is deployed, and that many of their costs follow from that conflation. We do not need their runtime to use the distinction. It is enough to ask, for each proposed service, which of the three separations the problem in front of us requires.

What changes at the process line is easy to underestimate because the code looks the same afterward. A call that used to be a jump can now be slow, can fail after having succeeded, and can reach a version of the callee that nobody tested against this caller. It cannot join the caller's transaction. The compiler that rejected a mismatched signature is silent, and the stack trace stops at the socket.

### Invariants

1. Every durable fact has exactly one component that may write it.
2. A rule that must hold at commit is checked inside one authority.
3. No component reads another's private tables, and reporting jobs and admin tools count as components.
4. A component can be deployed and rolled back without scheduling a neighbor.
5. A component has a stated behavior for the unavailability of each dependency.
6. One team owns the component, carries its pager, and has the right to change it.

A component that violates the first two is not yet a service, whatever its deployment looks like. One that violates the fourth is a module with a network in the middle.

---

## The Arithmetic of a Cut

Decomposition is often argued by analogy. Most of it can be computed, at least well enough to reject bad proposals.

### Latency and Availability

An in-process call costs nanoseconds. A call to another process in the same zone commonly costs a few hundred microseconds once serialization, the kernel, encryption, and any proxies are counted. One such call is irrelevant. The trouble is the loop that used to be a join: a cart page that asks pricing about forty lines, one at a time, at 0.5 ms each has added 20 ms, and the interface has to be redesigned around batches before the split is tolerable.

Availability multiplies. If a request requires $n$ services and failures are independent, then

$$
A = \prod_{i=1}^{n} a_i
$$

Eight required services at 99.95% give 99.60%, which is about 172 minutes of failure in a 30-day month against 22 minutes for one of them alone. Improving each service helps slowly. Removing a service from the required path helps immediately, which is why the question of what a component does without its dependency belongs in the boundary discussion rather than in a later hardening phase.

Fan-out does the same to the tail. A request that waits for ten parallel calls, each with a 1% chance of exceeding its own 99th percentile, meets at least one slow call 9.6% of the time. [Retries, Timeouts, and Hedging](../06-scaling/10-retries-timeouts-hedging.md) covers the remedies and what they cost.

### Compute

**Documented (Kanev et al., 2015):** across Google's fleet, nearly 30% of cycles went to a "datacenter tax" of common work such as remote procedure calls, serialization, and compression.

**Documented (Ghemawat et al., 2023):** an eleven-service demonstration shop, ported to Go and driven at 10,000 requests per second, used 78 cores with gRPC on Kubernetes at a median latency of 5.47 ms. Keeping all eleven components in separate processes but deploying them atomically, which permits an unversioned wire format, used 28 cores at 2.66 ms. Running them in one process used 9 cores at 0.38 ms.

**Inference:** a demonstration shop does little work per request, so these ratios are closer to an upper bound than to a forecast for a real system. The middle figure is the instructive one. The components were still separated by a network, and most of the saving came from removing version skew. Part of what we pay for at a service boundary is the right to deploy the two sides at different times, and a pair of services that is always deployed together pays for that right without using it.

### Change, the Cost That Dominates

Latency and compute can be bought back with money. Delivery speed is harder to buy, and it is usually the reason given for splitting, so it deserves a model.

Let $p$ be the fraction of changes that need edits on both sides of the proposed boundary. A change on one side takes $t_{local}$. A crossing change takes $t_{cross}$: extend the provider's contract, deploy it, migrate the consumer, deploy that, and remove the old form later, usually across two teams' backlogs. In a shared codebase every change takes $t_{local}$ plus $t_{queue}$, the wait for a shared build and release.

$$
T_{split} = (1-p)\,t_{local} + p\,t_{cross}
\qquad
T_{shared} = t_{local} + t_{queue}
$$

The split delivers faster only when

$$
p < p^{*} = \frac{t_{queue}}{t_{cross} - t_{local}}
$$

With illustrative values of one day of local work, one day of queueing, and five days for a crossing change, $p^{*}$ is 0.25. If more than a quarter of changes cross the line, the split makes the average change slower.

Two consequences follow. The value of $p$ belongs to the position of the cut, so good tooling cannot rescue a badly placed one. And $t_{queue}$ can be reduced without splitting anything, which lowers the threshold a split has to beat.

It helps to know where the queue comes from. Suppose each change independently has a 1% chance of forcing its release to be rolled back. A release of ten changes survives 90% of the time, and a release of fifty survives 61% of the time. The pain that teams attribute to the monolith is often the pain of the batch. Merge queues, smaller releases, and [feature flags](../15-deployment/02-feature-flags.md) attack it in weeks. When hundreds of engineers commit every day the batch cannot be made small enough, and at that point the case for separate releases is real.

There is a fixed cost as well. Every service carries a pipeline, dashboards, alerts, dependency upgrades, and capacity reviews. At an illustrative four engineer-hours per service per month, 120 services consume 480 hours, which is three engineers who do nothing else. A good platform lowers the figure per service and never reaches zero.

---

## Cut Along Decisions, Not Nouns

**Documented (Parnas, 1972):** modules should be derived from a list of difficult design decisions, or decisions likely to change, with each module hiding one of them from the others. Dividing the program by its processing steps was the approach the paper argued against.

The modern equivalent of dividing by steps is dividing by nouns. A team reads the schema, sees customers, products, and orders, and creates a service for each. Every service exposes create, read, update, and delete over its table, and the logic that used to connect the tables has nowhere to live, so it moves into a gateway or an orchestrator that nobody designed.

```mermaid
flowchart TB
    subgraph D["Cut by decision: one rule, one owner"]
        direction TB
        K["Checkout"] -->|"cart, customer id"| Q["Pricing service<br/>decides what is charged"]
        Q -->|"signed quote"| K
        K -->|"reserve"| I["Inventory service<br/>decides what is promised"]
    end
    subgraph N["Cut by noun: one rule, four deployments"]
        direction LR
        O1["Orchestrator<br/>holds the promotion rule"] --> C1["Customer service<br/>loyalty tier"]
        O1 --> P1["Product service<br/>oversize flag"]
        O1 --> R1["Order service<br/>cart total"]
    end
```

Consider a request from the business: free shipping for loyalty members on orders above a threshold, except for oversized items. Cut by noun, the rule needs a loyalty tier from one service, a flag from another, a total from a third, and an edit to the orchestrator. Cut by decision, pricing owns the question "what does this customer pay", takes whatever inputs it needs, and the change is one edit in one place.

The same word then means different things in different components, and that is a sign the cut is good. A product is a page of text and images to the catalog, a price-book entry to pricing, a countable unit with a location to inventory, and a line of frozen text on a receipt. **Documented (Evans):** domain-driven design calls the region within which a model holds one meaning a bounded context. Forcing one shared `Product` type across the four would require agreement among teams that have no reason to agree, and every change to it would be a negotiation.

### Start With the Rules That Must Hold at Commit

Before drawing boxes we list the rules that must be true at the instant a write commits: an order's total equals the sum of its lines, reserved stock never exceeds stock on hand, a refund never exceeds its charge. Each rule draws a circle around the data it reads. A boundary that passes between circles is cheap. A boundary that cuts through one takes a check the database performed and turns it into a protocol we have to build, operate, and explain: a reservation, a saga, a reconciliation job.

For each rule it is worth asking the business what happens if it is broken for five seconds, and what happens if it is broken for a day. Some rules turn out to be preferences. Issuing two extra discount coupons costs a few dollars and may never be noticed. Selling the same seat twice puts two people in front of an usher. Only the second kind should constrain the design, and engineers left to guess tend to treat both kinds as sacred.

### Forces That Justify Separation

Rules pull components together. A handful of forces pull them apart, and each has a cheaper remedy that should be tried first.

| Force | Evidence to ask for | Cheaper step to try first |
|---|---|---|
| **Scaling shape** | A profile showing one path dominating a resource the rest does not need | A separate pool running the same build |
| **Failure containment** | Incidents in which an optional feature took down a critical one | Bulkheads, separate pools, [cells](../06-scaling/11-cell-based-architecture.md) |
| **Security scope** | A data classification or audit boundary the whole codebase now falls inside | Separate database credentials and a restricted pool |
| **Release cadence** | Measured $t_{queue}$ after batches were reduced | Merge queue, smaller releases, flags |
| **Ownership** | Files that routinely need review from several teams | Module ownership enforced in review |
| **Technology** | A runtime, library, or accelerator the host cannot use | A batch job or a sidecar process |

Security is the force that most often survives this table. Code that touches card numbers or signing keys benefits from a small process with its own identity and few reasons to change, even in a small company.

### Measure Coupling Before Drawing the Line

Version history already contains an estimate of $p$. This script maps files to the components we are proposing and counts how many changes would have crossed between them. The mapping function is the design under test, so we edit it, rerun, and compare cuts.

```python
import subprocess
from collections import Counter
from itertools import combinations

def component(path):
    """Map a file to the service you are proposing. Edit this, rerun, compare."""
    return path.split("/")[0] if "/" in path else None

log = subprocess.run(
    ["git", "log", "--no-merges", "--since=12 months ago", "--name-only", "--format=%x00"],
    capture_output=True, text=True, check=True).stdout

changes, crossing, pairs = 0, 0, Counter()
for entry in log.split("\0"):
    touched = {component(p) for p in entry.split("\n") if p.strip()} - {None}
    if not touched or len(touched) > 8:      # skip repository-wide sweeps
        continue
    changes += 1
    crossing += len(touched) > 1
    pairs.update(combinations(sorted(touched), 2))

print(f"p = {crossing / max(changes, 1):.2f} over {changes} changes")
for (a, b), n in pairs.most_common(10):
    print(f"{n:5}  {a} <-> {b}")
```

The result needs interpretation. It is most meaningful where one commit is one reviewed change, as with squash merges. People cross module lines freely while crossing is cheap, so the figure tends to overstate what would happen after a split. It also cannot see that a team will avoid an expensive boundary by putting code on the wrong side of it, which is a cost that appears later and under another name.

Change history is one of three graphs worth drawing. The second is transactional: which tables are written together in one transaction, recovered from the database log or from instrumentation in the data-access layer. The third is runtime: how many calls per request would cross the line, recovered from [traces](../11-observability/01-distributed-tracing.md). A good cut is thin in all three. When they disagree, we give most weight to the transactional graph, then change, then runtime, because chatty calls can be batched or cached, while a rule split across two databases has no comparable fix.

### A Worked Cut: Commerce for Forty Engineers

**Reference design.** A shop has grown a single application to forty engineers, and releases have become slow and tense. The proposal on the table has nineteen services, one for each cluster of tables.

Orders, order lines, and order state share a commit rule and stay together. Inventory has its own rule, that reservations never exceed stock, and orders does not need to read stock at commit provided it can obtain a reservation. That makes inventory separable in principle. We make it a module with private tables and leave it in the process until a second sales channel or a warehouse system needs stock without orders.

Pricing changes every week at the request of a commercial team, and orders keeps a copy of the quote it accepted, so the two share no commit rule. Measured $p$ between them is low. It is a strong module and the likeliest next extraction. Payments talks to an external party, has ambiguous outcomes, and handles data that puts whatever touches it in audit scope, so it becomes a separate process now. Recommendations uses different hardware and may be absent without stopping a sale, so it separates too, with the page specified for the case where it does not answer. Notifications consumes events and never needs to answer a customer, so it runs as a worker pool from the main build.

The outcome is two services and one application with strict modules, run as a web pool and a worker pool. The nineteen-service version would have placed the order rule on the network and left forty people operating it.

---

## Data Authority Is the Real Boundary

If two services write the same table, there is one service with two deployment pipelines. The schema has become a public interface with no version, no deprecation path, and no list of consumers. Neither side can rename a column alone, and neither can say what a row means, because the other might have written it.

**Documented (Helland, 2005):** data inside a service lives in the "now" of its transactions, while data in a message comes from the past, because it was unlocked as it was sent and may have changed before it arrived. The practical reading is that anything received from another service is a dated statement by that service. We store it with its version or time, and we do not edit it.

This settles an argument that comes up in every design review. An order that copies the unit price, the tax rate, and the delivery address is sometimes criticized as denormalized. It is recording a different fact. The catalog owns what the item costs now. The order owns what the customer was promised at 14:02, and that must survive the next price change.

### Getting Data You Do Not Own

There are three ways for one component to use another's data, and most designs need all of them in different places.

It can ask at request time. The answer is current and the two components now fail together. We choose this when the decision is only valid against the present value and we would refuse to proceed without it, as with a fraud check on a large payment.

It can keep a copy, fed by events or [change data capture](../13-data-pipelines/04-change-data-capture.md). The copy survives an outage of its source and is always somewhat old. It also has to be built, rebuilt after a bug, and compared with its source, which is the subject of [CQRS and Projection Architecture](../05-messaging/06-cqrs.md). We choose this when a stated amount of staleness is acceptable, and we write the amount down.

Or the caller can hand it over. Checkout presents a quote that pricing signed, with an expiry, and orders verifies it without calling anyone. This is the cheapest option and the most often overlooked. It works when an authoritative statement was already made earlier in the same flow and the remaining question is whether to trust it.

### What Disappears With the Shared Database

Foreign keys go first. Nothing stops an order from naming a customer who has been deleted, so deletion becomes a published event with a retention period, and a job compares the two sides and reports orphans. Joins go next, replaced by batch lookups for a screen and by projections for a list that must be filtered or sorted across both sides.

The loss that surprises people is the shared backup. One database restored to 09:00 is consistent with itself. Two databases restored to 09:00 and 09:04 contain payments for orders that do not exist. Once data authority is split, recovery needs a procedure for bringing the parts back into agreement, and [disaster recovery](../15-deployment/05-disaster-recovery.md) exercises have to include it. A proposal to split data should describe that procedure before the split, while there is still one database to compare against.

### Reporting Is a Consumer Too

A pipeline that copies private tables into a warehouse is a reader of those tables. Sooner or later the finance close depends on a column whose owner does not know the report exists, and the private schema has been published by accident. We either publish modeled events or a versioned view for analytical use, or accept in writing that these particular tables are a contract.

---

## Coupling That Survives the Cut

Separate repositories and separate deployments do not establish independence. Coupling has several ways of surviving, and each leaves evidence.

The plainest is lockstep deployment. If the deploy log shows two services released within the same hour far more often than chance would produce, they are one unit. Whatever the reason given each time, the boundary is not doing its job.

Shared libraries are quieter. **Documented (Segment, 2018):** the company ran more than 140 services, one per delivery destination, over common libraries. Updating a library meant testing and deploying dozens of services, so versions drifted until all of them were using different ones. We share libraries for mechanism, such as tracing, token verification, and retry policy, where an old version is merely old. A library that contains a business decision distributes that decision across every service's release schedule, and the decision belongs behind an interface instead.

Long synchronous chains recreate the monolith's shared fate with more ways to fail. Beyond the availability product above, each layer that retries multiplies the load on the layer below. A chain deeper than two or three calls on a critical journey usually means some component in the middle holds data it should have been given or should have kept.

A shared staging environment is a tell. If a change can be trusted only after running it beside the latest version of everything else, the deployments are independent on paper. Contract checks against recorded consumer expectations, covered in [Verification Strategy for Distributed Systems](../20-production-readiness/04-verification-strategy-for-distributed-systems.md), let each side release on its own evidence.

Events do not remove coupling by themselves. An `OrderUpdated` event that carries the whole row is a shared table with latency, since every column is now a promise. An event should name something that happened in the business, such as `OrderShipped`, and carry what a consumer needs in order to act. There is also a limit to how much of a process should be left to events reacting to events. When a flow has a deadline, a compensation, or a support team asking where a given order is stuck, it needs an owner that knows all the steps, and [Distributed Transactions](../02-distributed-databases/07-distributed-transactions.md) discusses the trade between the two styles.

---

## The Modular Monolith as a Destination

The modular monolith is often presented as a waiting room for microservices. For many organizations it is the right final state, because it provides the first and third boundaries from our table and declines the second.

**Documented (Shopify, 2019):** Shopify describes a modular monolith as a system where one application runs all the code and strictly enforced boundaries separate the domains. More than a thousand developers had worked on its codebase over more than a decade. The post explains that microservices would have brought their own problems, among them several test and deployment pipelines, and latency and unreliability on every call between services.

The word that matters is *enforced*. A boundary that relies on reviewers noticing erodes a little with every deadline. **Reference design:**

1. Each module has a public interface, and a build check rejects any other import across modules.
2. Each module has its own schema and its own database role. Cross-schema reads fail because the permission does not exist, which no deadline can argue with.
3. A transaction that spans modules is allowed only from a reviewed list, and the list is expected to shrink.
4. Events between modules go through an [outbox](../05-messaging/07-outbox-pattern.md) even though both sides share a process, so that consumers are written for redelivery from the beginning.
5. Each module has one owning team, enforced in code review.

Static checks have limits that are worth knowing in advance. **Documented (Shopify, 2024):** a retrospective on Packwerk, the company's dependency checker, reports that a package with no remaining violations could still crash with name errors when its code was executed. It also reports that privacy checks were removed in version 3.0 because they had turned the tool into something it was never meant to be, an API design tool, and that fully isolating even a relatively simple package took many months. A dependency graph records which names are mentioned. It does not see what is loaded at runtime, which rows are shared, or whether the interface is any good.

### One Build, Several Pools

What a single process cannot provide is containment. A memory leak in report generation takes checkout down with it, and one hot endpoint forces everything to scale.

There is a step between this and separate services that teams routinely skip. The same build can run as several pools, with the load balancer sending checkout traffic to one, administrative pages to another, and background work to a third. Each pool has its own instance count, memory limits, connection budget, and failure domain. No new network contract is created and no code moves. **Inference:** when the stated force is scaling or containment, this step supplies most of what a separate service would, for a routing change and a deployment change.

It has two limits. Pools still share a database, so a bad query in one can starve the others unless connections and statement timeouts are budgeted per pool. And during a rollout the pools run different versions against one schema, so the expand and contract discipline from [Database Schema Migrations](../15-deployment/03-database-migrations.md) still applies.

The monolith has stopped being the right answer when releases queue after batches have been reduced, when a compliance boundary forces a large codebase into scope for the sake of a small part of it, when modules need runtimes that cannot share a process, or when builds and tests no longer fit in the time an engineer will wait. Those are observations, and each can be put in a document with a number beside it.

---

## Teams Are Part of the Architecture

A boundary with nobody to defend it dissolves. Every interface needs someone who can say no to a convenient shortcut, and that person needs to be on the team that suffers when the shortcut fails. [Architecture Review and Technical Governance](../20-production-readiness/02-architecture-review-and-governance.md) covers how decision rights are assigned. What concerns us here is how many boundaries an organization can afford.

On-call supplies a hard limit. **Documented (Google SRE):** with week-long shifts and both a primary and a secondary on call, a single-site rotation needs at least eight engineers. An organization of sixty therefore supports about seven independently paged areas of ownership. It may run more processes than seven, but it cannot honestly make more than about seven separate operational promises, and a design with fifty services has to say which seven groups they form.

**Documented (Uber, 2020):** with around 2,200 critical microservices, engineers sometimes had to work through around 50 services across 12 teams to find a root cause. Uber's response was to group services into 70 domains, each entered through a gateway, with layers limiting which domains may depend on which. The post also gives the half-life of a microservice as 1.5 years.

**Inference:** the domain is the unit that deserves a stable contract, an owner, and a place on the architecture diagram. How many processes run inside it, and how they talk to one another, is the owning team's private business, which it can change without asking. This also dissolves a common argument. Two services owned by one team may deploy together and share a repository without embarrassment, since no coordination cost is being paid. A service owned by two teams needs its ownership settled before anyone redraws a diagram.

Reorganizations are the other hazard. Teams change shape every year or two, while authority over data tends to last a decade. Boundaries drawn around the current org chart have to be redrawn with it. We draw them around things the business will still be doing after the next reorganization, such as pricing, fulfillment, and settlement, and let a team own several.

---

## Extracting a Service Without Stopping

When a force has survived the cheaper remedies, the order of work decides how much risk is carried at any moment. We take the semantic risk first, while everything still runs in one process under one debugger, and the operational risk afterward.

```mermaid
flowchart LR
    A["1. Module<br/>public interface"] --> B[("2. Private tables<br/>grants enforced")]
    B --> C["3. No shared<br/>transactions"]
    C --> D["4. Interface built<br/>for distance"]
    D --> E["5. Separate process<br/>same database server"]
    E --> F[("6. Separate<br/>database")]
    F --> G["7. Old path<br/>deleted"]
    C -.->|"valid stopping point"| S["Modular monolith"]
    E -.->|"valid stopping point"| T["Service with<br/>shared hardware"]
```

1. **Make it a module.** Give it a public interface and move every caller onto it.
2. **Give it its own tables.** Move them to a private schema, replace cross-module joins and foreign keys, and revoke access so that forgotten readers fail now rather than after the move.
3. **Break the shared transactions.** Find each transaction that writes on both sides and turn it into an outbox event or a reservation. This is where user-visible behavior changes, because states that used to be invisible can now be observed.
4. **Prepare the interface for distance.** Batch the chatty calls, add deadlines and [idempotency keys](../01-foundations/08-idempotency.md), define the errors, and inject latency and failure into the in-process version until callers cope.
5. **Run it as a separate process** against its schema on the same database server. Rollback is a routing change.
6. **Move the data** to its own server, using backfill, shadow comparison, and a cutover with one write authority at a time.
7. **Delete the old path**, including its tables, flags, and dashboards.

Step 3 carries most of the difficulty and most of the benefit. Many teams discover there that the problem they set out to solve is gone, and stopping is a legitimate result. A program that produces value only if all seven steps are completed for every module is a rewrite, and should be evaluated as one.

The choice of what to extract first matters. The core of the business is tempting because that is where the pain is, and it has the most shared transactions. A trivial utility teaches nothing. A good first candidate has a real force behind it, few commit rules shared with its neighbors, and an outage the company can tolerate while it learns to operate two things.

---

## Merging Services Back

Organizations have a process for creating services and almost never have one for removing them, so the count only rises. Merging deserves the same standing as splitting.

**Documented (Segment, 2018):** the company had given each destination its own queue and service so that one slow destination could not block the rest. With more than 140 of them, three full-time engineers were spending most of their time keeping the system alive. The team had made 32 improvements to its shared libraries while the separate services were in place, and reported 46 a year after consolidating into one. The post is candid about the price: a bug in one destination can now crash the service for all, and a cache that stayed warm in small services is spread thinly over more than 3,000 processes.

**Documented (InfoQ, 2023, reporting a Prime Video engineering post):** a stream-monitoring tool built from serverless steps reached only about 5% of its expected load. Its main costs were state transitions in the orchestrator and intermediate work items passed through object storage. Placing the steps in one process removed the intermediate storage and cut cost by 90%.

**Inference:** neither case is a verdict on services in general. Segment had cut between instances of the same kind of thing, and Prime Video had cut between steps of one computation. In both, the parts changed together or worked on the same data at the same moment, so the boundary separated nothing that wanted to be apart.

The candidates for merging are services with one owning team, $p$ above break-even, correlated deployments, several calls between them per request, and no force from our table that anyone can name. The work runs extraction in reverse. We bring the code into one repository and build, run it as one process with the old interface bound to a local call, and then remove the serialization layer. Data is merged last, and often there is no reason to merge it at all.

One precaution belongs before the merge. Process boundaries were containing failures whether or not anyone had intended them to. Limits per tenant, per destination, or per job type have to be in place first, or the first bad input after the merge will show what the old arrangement had been preventing.

It is also worth resisting the service count as a measure of anything. **Documented (Huye et al., 2023):** on one day in December 2022, Meta's topology held 18,500 active services and more than 12 million instances, and the median service exposed a single endpoint. On an average day about 60% of the observed services had been generated by one platform that registers each hosted machine-learning model under its own service identity. A number like that describes how the scheduler is used at least as much as how the software is designed.

---

## Failure Traces

### The Rule That Was Cut in Half

**Reference design.** Orders and inventory are separated. Orders reads the stock level, and if it is positive, creates the order and asks inventory to subtract.

```text
stock(sku-7) = 1
t0  checkout A   GET  /stock/sku-7        -> 1
t1  checkout B   GET  /stock/sku-7        -> 1
t2  checkout A   create order A, POST /stock/sku-7/decrement
t3  checkout B   create order B, POST /stock/sku-7/decrement
    stock(sku-7) = -1, two confirmed orders, one unit
```

Before the split, a row lock made t0 and t2 one step. The first repair proposed is usually a distributed lock around the sequence, which fails when a holder pauses past its lease, for reasons covered in [Distributed Locks](../01-foundations/09-distributed-locks.md). The lock treats the symptom. The rule "never promise more than we hold" belongs to inventory, and orders was enforcing it from the outside using a number that was already out of date.

The repair changes the interface. Inventory exposes `reserve(order_id, sku, quantity)`, which performs a conditional decrement in one local transaction, is idempotent on the order, and expires if it is never confirmed. Orders no longer reads stock at all. The boundary did not have to move. The rule had to move entirely to one side of it.

### The Reader Nobody Listed

Billing recognizes revenue by reading the orders table directly, selecting rows whose status is `SHIPPED`. The orders team introduces partial shipments with a new status, `PARTIALLY_SHIPPED`. The schema does not change, every test passes, and nothing raises an error. Billing silently omits those orders, and the gap is found three weeks later, when finance closes the month.

No compatibility tool would have caught it, because the column's type was unchanged and only its meaning moved. Two things would have. Revoking billing's access to the table would have forced the dependency into view as a request for an interface. And a daily comparison of shipped value on both sides would have reported the difference on the first day.

### The Extraction That Stopped Halfway

A team extracts customer profiles. The new service is running, both old and new paths accept writes, and a job synchronizes them. Then priorities change and the team is reassigned.

Two years later, every change to profiles is made twice, the synchronizer has its own incidents, and nobody is certain which side is right for the records where they differ. This state is worse than either endpoint, and it is where unfunded migrations come to rest. We guard against it by allowing one write authority at every stage, so that a halt leaves a stale copy rather than a dispute, and by not starting the next extraction until the previous one has deleted its old path.

---

## Measuring Whether the Boundary Works

A boundary is a hypothesis about which things will change independently. It should be tested after it is built, using data the organization already collects.

| Signal | How to compute it | What a bad value tells us |
|---|---|---|
| **Crossing ratio** | Share of changes needing edits in two ownership domains | Above $p^{*}$, the cut is in the wrong place |
| **Lockstep rate** | Pairs of services deployed within an hour, compared with chance | The pair is one deployment unit |
| **Synchronous depth** | Longest required call chain per critical journey, from traces | Some component is asking for what it should hold |
| **Borrowed outages** | Share of a domain's error budget spent by its dependencies | A stated degraded behavior is missing or untested |
| **Orphan rate** | Mismatches found by reconciliation per million records | Two authorities are drifting, or deletion is not propagated |
| **Unowned services** | Services whose owning team no longer exists | Merge, transfer, or retire them |

We review these about once a quarter, alongside the service inventory. A single bad quarter usually reflects a large project crossing several domains. A pair of services that stays bad for a year is asking to be merged or recut.

---

## Decision Framework

For any proposed boundary, we answer the following in order and stop at the first answer that ends the discussion.

1. Which rules must hold at commit, and does the line cut through one? If so, move the line or move the rule.
2. Which force justifies separation, and what is the evidence? With no named force, it is a module.
3. Has the cheaper step been tried? A pool, a bulkhead, a smaller batch, or a flag may be enough.
4. What is $p$ for this cut, and what is $p^{*}$ given our real queueing and crossing times?
5. Who owns each side, and does each owner have enough people to carry a pager?
6. What does each side do while the other is down? If the answer in both directions is "it is also down", they are one service.
7. How do we recover both sides to an agreed state after a restore?
8. How do we undo this, and by what date would we decide to?

| Situation | Default | What would change our mind |
|---|---|---|
| One team, new product | Single application with modules and private schemas | A component with its own compliance scope |
| Tens of engineers, slow releases | Smaller batches, enforced modules, several pools | Low measured $p$ and a queue that persists |
| Hundreds of engineers, several business lines | Domains with stable contracts, services private to each domain | A domain with one owner and no internal force needs one service |
| Many services released in lockstep | Merge within each team's ownership | A containment or security force that can be demonstrated |
| External side effects such as payments or email | An isolated adapter with an outbox and idempotent operations | Volume too small to justify a second process |

When the evidence is balanced, reversibility decides. Two modules that should have been services can be separated in a quarter, because the interface and the private tables already exist. Two services that should have been one have already split their data, their backups, and their teams, and putting them back together competes for funding with every new feature. We keep things together until something specific pulls them apart, and we enforce the internal boundary all the while so that the option stays open.

---

## References

- [Parnas, *On the Criteria To Be Used in Decomposing Systems into Modules* (CACM, 1972)](https://doi.org/10.1145/361598.361623): modules that hide decisions likely to change
- [Conway, *How Do Committees Invent?* (Datamation, 1968)](https://www.melconway.com/Home/Committees_Paper.html): why system structure follows communication structure
- [Evans, *Domain-Driven Design Reference*](https://www.domainlanguage.com/ddd/reference/): bounded contexts, aggregates, and context maps
- [Helland, *Data on the Outside versus Data on the Inside* (CIDR, 2005)](https://www.cidrdb.org/cidr2005/papers/P12.pdf): the temporal meaning of data that leaves a service
- [Helland, *Life Beyond Distributed Transactions* (ACM Queue, 2016)](https://queue.acm.org/detail.cfm?id=3025012): entities as the unit of atomicity at scale
- [Ghemawat et al., *Towards Modern Development of Cloud Applications* (HotOS, 2023)](https://doi.org/10.1145/3593856.3595909): logical versus physical boundaries, atomic rollout, and the core and latency figures cited here
- [Kanev et al., *Profiling a Warehouse-Scale Computer* (ISCA, 2015)](https://research.google/pubs/profiling-a-warehouse-scale-computer/): the share of fleet cycles spent on common infrastructure work
- [Huye, Shkuro, and Sambasivan, *Lifting the Veil on Meta's Microservice Architecture* (USENIX ATC, 2023)](https://www.usenix.org/conference/atc23/presentation/huye): topology scale, endpoint counts, and generated services
- [Uber Engineering, *Introducing Domain-Oriented Microservice Architecture* (2020)](https://www.uber.com/en-us/blog/microservice-architecture/): domains, layers, gateways, and extension points
- [Noonan, *Goodbye Microservices* (Segment, 2018)](https://www.twilio.com/en-us/blog/developers/best-practices/goodbye-microservices): splitting per destination and merging back, with the trade-offs listed
- [Gancarz, *Prime Video Switched from Serverless to EC2 and ECS to Save Costs* (InfoQ, 2023)](https://www.infoq.com/news/2023/05/prime-ec2-ecs-saves-costs/): secondary account of an engineering post that is no longer online at its original address
- [Westeinde, *Deconstructing the Monolith* (Shopify, 2019)](https://shopify.engineering/deconstructing-monolith-designing-software-maximizes-developer-productivity): the modular monolith and its enforcement
- [McGibbon and Salzberg, *A Packwerk Retrospective* (Shopify, 2024)](https://shopify.engineering/a-packwerk-retrospective): what static boundary checks can and cannot establish
- [Google, *Being On-Call* (Site Reliability Engineering, 2016)](https://sre.google/sre-book/being-on-call/): minimum rotation sizes

---

## Related Chapters

- [API Design and Evolution](04-api-design-patterns.md): once the line is drawn, this is the promise that has to be kept across it
- [Distributed Transactions](../02-distributed-databases/07-distributed-transactions.md): what it costs when a commit rule cannot be kept on one side
- [CQRS and Projection Architecture](../05-messaging/06-cqrs.md): how to keep a copy of data another component owns without lying about its age
- [Service and Platform Migration](../15-deployment/06-migration-strategies.md): the cutover mechanics behind the last steps of an extraction
- [Cell-Based Architecture and Shuffle Sharding](../06-scaling/11-cell-based-architecture.md): containment by copying the whole system instead of dividing it by function
- [Architecture Review and Technical Governance](../20-production-readiness/02-architecture-review-and-governance.md): who has the right to approve a boundary and later retire it

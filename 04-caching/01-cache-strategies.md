# Cache Semantics and Economics

## TL;DR

A cache is a disposable, incomplete, and potentially stale projection of an authoritative system. The design is not complete when a team chooses Redis, a TTL, or an eviction policy. It is complete when the team can state:

- which system owns the truth;
- exactly which reads are eligible;
- how keys and values are versioned;
- the maximum acceptable age of a response;
- what happens on a miss, cache timeout, or stale hit;
- how much origin load a cold cache creates;
- which capacity, cost, and correctness measurements justify the cache.

Cache-aside and read-through describe who performs a load. Write-through, write-around, and write-behind describe where writes flow. None of them creates atomicity between an independent cache and database. Treat a cache hit as an optimization that must preserve the application's correctness contract.

A cache design must state its policy, tier placement, sizing, and economics. Freshness and invalidation are covered in [Cache Invalidation and Coherence](02-cache-invalidation.md), cluster mechanics in [Distributed Cache Internals](03-distributed-caching.md), and refill protection in [Stampede, Cold Start, and Warming](04-cache-stampede.md).

---

## Start With the Cache Contract

Caching is the first thing most teams reach for when a system is slow, and with good reason: keeping a copy of an expensive result near where it is needed is the most effective performance technique there is. It is also where a large share of subtle production bugs originate. The reason is that adding a cache converts a system with one copy of each fact into a system with two, and nothing keeps the two in agreement except the code the team writes. Every cache bug is some version of the copy and the original disagreeing in a way nobody planned for: a user who changes their email and still sees the old one, a price that was corrected in the database and is still wrong on the site, one customer's data shown to another because a key omitted the tenant.

The second hazard is quieter. A system that has run behind a cache for a year has usually come to depend on it for capacity as well as speed. The database was sized for the trickle of requests that miss, and nobody remembers what the full load looks like. When the cache is restarted or emptied, the full load arrives at a database that has never carried it. A component that was introduced as an optimization has become a dependency whose loss takes the service down.

Both hazards are managed by deciding, before choosing any technology, exactly what the cache is permitted to do.

### A cache entry is derived state

For an authoritative value $S(k)$, a cache entry is better modeled as metadata plus a value, not merely a byte string:

~~~text
CacheEntry {
    key_schema_version
    payload_schema_version
    source_version          # row version, event offset, object generation, or ETag
    generated_at            # when the value was read or computed
    fresh_until
    stale_until             # optional availability window
    value | NOT_FOUND
}
~~~

The useful invariants are:

1. **Authority:** loss of the entire cache does not lose authoritative data.
2. **Key determinism:** equivalent requests map to the same key; requests with different authorization or result semantics do not.
3. **Version safety:** old serializers, deployments, and invalidations cannot silently overwrite a newer source version.
4. **Bounded reuse:** a response is served only while its age and version satisfy the endpoint's freshness contract.
5. **Miss safety:** the origin remains protected when the cache is empty or unavailable.
6. **Observability:** every response can be classified as fresh hit, stale hit, negative hit, miss, bypass, or error.

If the first invariant is false (for example, acknowledged writes live only in Redis), the component is a database or durable write buffer. It needs durability, recovery, and consistency analysis beyond ordinary caching.

### Contract worksheet

Record a contract per cacheable object or query class:

| Decision | Example question | Evidence required |
|---|---|---|
| Source of truth | Which committed version is authoritative? | Database transaction, object generation, or log offset |
| Eligibility | Which requests may share a value? | Tenant, locale, permissions, query shape |
| Freshness | How old may a successful response be? | Product or safety requirement, not a guessed TTL |
| Failure behavior | Serve stale, bypass, reject, or degrade? | Failure-mode review and origin capacity |
| Load ownership | Application, cache library, proxy, or CDN? | One named owner for miss and refresh logic |
| Admission | Which objects deserve memory? | Reuse-distance or request-trace measurement |
| Eviction | What may be discarded first? | Miss cost, size, frequency, and recency |
| Invalidation | TTL, delete, event, generation, or revalidation? | [Invalidation race analysis](02-cache-invalidation.md) |
| Cold start | How much origin traffic appears at zero hit rate? | Load test and rollout budget |
| Privacy | Can two principals observe the same entry? | Cache-key and response-header review |

A statement such as “profiles use Redis for one hour” is not a contract. It omits source ownership, authorization, propagation, miss behavior, and the effect of a cache failure.

---

## Read and Write Policies

### Cache-aside versus read-through

Both policies normally have the same state transition:

~~~text
ABSENT --load authoritative value--> FRESH --expiry/invalidation--> ABSENT
~~~

They differ in ownership:

- **Cache-aside:** application code checks the cache, loads the origin on a miss, and fills the entry.
- **Read-through:** a cache library or service owns the loader and exposes one read interface.

Read-through centralizes timeouts, coalescing, serialization, and metrics. It does not make a stale value correct, and a remote read-through service can become an additional availability dependency.

A safe read path is explicit about outcomes:

~~~text
read(key, deadline):
    if request is not cache-eligible:
        return origin.read(deadline), BYPASS

    entry = cache.get(key, cache_budget)
    if entry is fresh and schema-compatible:
        return entry.value, FRESH_HIT
    if entry is NOT_FOUND and still fresh:
        return not_found, NEGATIVE_HIT

    value, source_version = protected_origin_load(key, remaining_deadline)
    best_effort_fill_if_newer(key, value, source_version)
    return value, MISS
~~~

The phrase **protected origin load** is deliberate. A raw fallback during a cache outage can turn a cache incident into a database incident. [Stampede, Cold Start, and Warming](04-cache-stampede.md) covers coalescing, concurrency budgets, stale serving, and warming.

### Write policy semantics

| Policy | Acknowledged authority | Cache action | Principal risk |
|---|---|---|---|
| Write-around | Database commit | Delete or let expire | Miss immediately after a write |
| Populate-after-commit | Database commit | Set committed value | Cache-set failure or reordered fills |
| Write-through adapter | Usually database commit | Adapter writes both systems | Still a dual write unless one transaction owns both |
| Write-behind | Durable cache or queue | Persist later | Data loss, replay, backlog, and ordering |
| Invalidate from log | Database commit log | Consumer deletes/refreshes | Propagation lag and consumer failure |

**Write-through is not a consistency guarantee.** If the database commits and the cache write fails, readers may see an older entry. If the cache is written first and the database transaction rolls back, readers may see a value that never committed. A correct design still needs ordering, retry, invalidation, or version validation.

For ordinary derived caches, the most auditable default is:

1. commit the database transaction;
2. durably record or derive an invalidation event;
3. delete the cached projection;
4. let a protected reader repopulate it.

The preference for deleting over updating surprises people, since writing the new value into the cache seems both simpler and faster. The trouble is concurrency. Suppose two requests update the same record almost simultaneously. The first commits value A to the database, and the second commits value B a moment later, so the database ends at B. Each then writes its value to the cache, and nothing guarantees that those two cache writes arrive in the same order as the commits. If the second request's cache write lands first and the first request's lands after it, the cache holds A while the database holds B, and it will go on holding A until the entry expires. A delete has no such problem, because deletes carry no value: whichever order they arrive in, the entry is gone, and the next reader loads whatever the database currently holds.

Updating in place can still be worth doing to avoid the miss, but only when the updater has the committed value together with its source version, and the cache is able to reject a write carrying an older version than the one it already holds.

### Write-behind changes the system boundary

Returning success before the authoritative database accepts a write means the buffer is now authoritative for some interval. The minimum design includes:

- a durable log before acknowledgement;
- idempotency keys and deterministic replay;
- per-key ordering or conflict rules;
- bounded backlog and producer backpressure;
- recovery point and recovery time objectives;
- reconciliation between buffered and persisted state;
- an explicit response when the buffer cannot accept durable writes.

An in-memory dirty-key set is not write-behind durability. It is acknowledged data-loss risk.

### Negative caching

Caching an authoritative “not found” result protects the origin from repeated misses, typo traffic, and enumeration attacks. Use a distinct sentinel rather than overloading null.

The negative key must include the same tenant and authorization dimensions as the positive key. Its TTL is usually shorter because creation can make the result stale. Creation must invalidate the negative entry. Do not negative-cache transient upstream errors as absence.

### A delayed fill after invalidation

[Meta’s cache consistency team](https://engineering.fb.com/2022/06/08/core-infra/cache-made-consistent/) describes a race in which eviction removes the version needed to reject an older reply. Their monitoring service, Polaris, checks what clients can read at several intervals after an invalidation. That separates a short propagation delay from a value that remains wrong. Consider the same race on a seat map.

At 10:00:00 a cache miss reads section A at revision 41. At 10:00:01 checkout commits revision 42 and an invalidation removes A. At 10:00:02 the delayed fill writes 41 into the empty slot with a fresh 60-second TTL. The purge succeeded. A dashboard measuring only invalidation latency stays green.

For a seat map that can tolerate conflicts, let checkout reject stale selections and measure rejections per displayed revision. For a promise that an observed invalidation can never be undone, keep a per-section minimum revision. Atomically advance that floor and evict older values. A fill must atomically compare against both the floor and any resident revision before installing its value. A separate read followed by a write recreates the race.

Keep the floor independent of the cached payload. After losing that metadata, fence old fills with a new cache generation and bootstrap from the authority before accepting fills again. A delayed replica can otherwise supply revision 41 even to a brand-new request.

At 40,000 reads/s and 2,000 spare origin reads/s, the hit rate must exceed 95% for headroom without coalescing. A 90% hit rate doubles the spare budget. Pause fills, issue the purge, evict the value, then release the old response. Check both the revision served and the peak origin rate during recovery.

---

## Place Each Cache Tier Deliberately

### A request may cross several coherence domains

~~~mermaid
flowchart LR
    B["Browser cache"] --> E["CDN / edge"]
    E --> P["Reverse proxy / origin shield"]
    P --> A["Application"]
    A --> L1["L1: process memory"]
    L1 --> L2["L2: distributed cache"]
    L2 --> O[("Authoritative origin")]
~~~

These are not interchangeable copies:

| Tier | Scope | Best fit | Main correctness hazard |
|---|---|---|---|
| Browser | One user agent | Immutable assets, private revalidation | Cannot centrally enumerate or purge every client |
| CDN/edge | Many users per point of presence | Public objects and responses | Cache-key mistakes can cross users or locales |
| Reverse proxy/origin shield | Region or service | Request collapsing, stale-on-error | Hidden reuse of personalized responses |
| L1 process cache | One process | Extremely hot, read-mostly objects | Every process is an independent stale copy |
| L2 distributed cache | Service or region | Shared hot working set | Node loss, hot shards, topology changes |
| Database buffer pool | Database instance | Pages and indexes | Managed by the engine, not application invalidation |

Add a tier only when a measured latency, bandwidth, or origin-load problem remains after the preceding tier. Every tier adds another failure mode, key definition, metric, and invalidation path.

### HTTP cache semantics are part of system design

For HTTP responses:

- **no-store** tells caches not to store the response.
- **no-cache** permits storage but requires validation before reuse.
- **private** prevents storage by shared caches; a browser may still cache it.
- **public** explicitly permits shared caching when other rules allow it.
- **max-age** controls freshness for recipients; **s-maxage** can override it for shared caches.
- **ETag** and **Last-Modified** support conditional validation.
- **Vary** adds selected request headers to the cache key and can multiply variants.
- **immutable** is appropriate for content-addressed or versioned resources whose URL changes with content.

Treat authenticated and cookie-bearing responses as private unless a reviewed design explicitly makes them shareable. A CDN cache key must include every request property that can change the representation (tenant, locale, encoding, selected query parameters, and sometimes authorization class), while excluding tracking noise that only destroys hit rate.

Content-addressed assets avoid invalidation:

~~~text
/app.7f3a91.js
Cache-Control: public, max-age=31536000, immutable
~~~

Mutable APIs should usually use validation or short bounded freshness rather than pretending their URL is immutable.

### L1 plus L2

L1 removes a network hop; L2 shares capacity across instances. Their contract should be asymmetric:

- L1 is small, short-lived, and expendable.
- L2 holds the regional working set.
- An L2 hit may populate L1 only with the original source timestamp and version.
- L1 must not reset the age of an already-old L2 value.
- L1 invalidation uses a replayable mechanism or a TTL safety bound; transient pub/sub alone is not sufficient.
- Process memory is multiplied by fleet size. A 500 MB L1 on 200 instances consumes 100 GB and increases garbage-collector or allocator pressure.

Server-assisted tracking, when supported by the client and cache, can target invalidations more precisely. Its disconnect behavior must be understood: local entries generally need flushing or revalidation when tracking continuity is lost.

### Freshness does not reset at every tier

Suppose an edge stores a response for 60 seconds, refills from a proxy holding a 5-minute-old copy, and then resets its own timer. The user can see data older than the apparent edge TTL.

Carry **generated_at**, **source_version**, HTTP **Age**, or an equivalent origin timestamp through every tier. Compute remaining freshness from the authoritative generation time:

~~~text
remaining_freshness = freshness_budget - (now - generated_at)
~~~

Do not grant a fresh TTL to a value merely because it moved between caches. [Cache Invalidation and Coherence](02-cache-invalidation.md) derives the full coherence budget.

---

## Hit Rate, Latency, and Origin Load

### Conditional hit rates

In a hierarchy, report the hit rate at each tier **conditioned on reaching that tier**. If $h_i$ is the conditional hit rate at tier $i$, then:

$$
P(\text{origin}) = \prod_{i=1}^{n}(1-h_i)
$$

and:

$$
h_{\text{effective}} = 1 - P(\text{origin})
$$

Example: L1 hits 80% of application reads and L2 hits 90% of the reads that miss L1.

~~~text
effective hit rate = 1 - (1 - 0.80)(1 - 0.90) = 98%
20,000 requests/s -> 400 origin reads/s
~~~

Calling both tiers “90% hit rate” without saying whether rates are conditional leads to double-counting.

### Expected latency

Let $l_i$ be the lookup cost at tier $i$, $m_i$ the probability of missing every preceding tier, and $L_o$ the origin service time. A first-order model is:

$$
E[L] = \sum_{i=1}^{n} m_i l_i + P(\text{origin})L_o
$$

Averages are insufficient when a miss consumes a database connection, fans out to several services, or creates a large payload. Model p95/p99 hit and miss latency separately and include deadline propagation.

A cache can reduce average latency while worsening tail latency if cache timeouts are long enough that requests pay both the failed cache lookup and the full origin lookup.

### Useful hit rate

Count a hit as useful only if it:

- returns a schema-compatible value;
- meets the freshness and authorization contract;
- avoids work at the protected origin;
- finishes within the cache latency budget.

Track these separately:

~~~text
fresh_hit
stale_hit
negative_hit
miss_absent
miss_expired
miss_evicted
miss_schema
miss_error
bypass
~~~

A high raw hit rate can hide stale responses, oversized objects, or a cache that is slower than the origin for cheap queries. Byte hit rate and avoided-origin-work rate are often more informative than object hit rate.

### Cold-cache envelope

For request rate $\lambda$ and effective hit rate $h$:

$$
\lambda_{\text{origin}} = \lambda(1-h) + \lambda_{\text{refresh}}
$$

The formula has a consequence that is easy to state and routinely underestimated. Origin load is proportional to the miss rate, and at high hit rates the miss rate is a small number that changes by large factors. A cache hitting 99 percent of requests sends one percent to the origin. If its hit rate falls to 98 percent, which would hardly register on a dashboard, the origin's load doubles. If the cache is emptied, the origin's load rises a hundredfold. The better a cache performs, the more violently the system behind it reacts to any degradation, and a database provisioned comfortably for the steady-state trickle has no chance against the full flow.

The design must therefore be safe at the lowest hit rate expected during restart, failover, resharding, or deploy, and steady state is the least interesting case. If zero-hit traffic exceeds origin capacity, the service needs admission control, staged traffic, pre-warming, stale serving, or a smaller cacheable surface.

---

## Economic Model

### Break-even equation

Evaluate a cache against the work it avoids:

~~~text
monthly benefit =
    avoided origin CPU and I/O
  + avoided database replicas or provisioned headroom
  + avoided network/egress work
  + latency or conversion value
  - cache compute and memory
  - replication and cross-zone traffic
  - invalidation and telemetry infrastructure
  - operational and incident cost
~~~

Do not paste a cloud instance price into a timeless design rule. Measure the marginal cost curve of the actual origin and cache in the deployment region.

A cache is justified when the cache's total operating cost is lower than the value of avoided origin work **and** its failure modes fit the service objective.

### Miss-ratio curve, not folklore

The working set is not “20% of the database.” Derive a miss-ratio curve from representative access traces:

1. canonicalize requests into proposed cache keys;
2. replay at least a full business cycle, including peaks;
3. compute reuse distance or simulate candidate admission/eviction policies;
4. plot miss rate against bytes, not only item count;
5. repeat for tenant, region, and endpoint because one aggregate hides skew;
6. test scans, launches, and failover traffic separately.

Choose the knee of the measured curve. A power-law workload may have a small valuable hot set; a uniform or scan-heavy workload may not.

### Capacity equation

A practical memory estimate is:

$$
M = N \times (B_k + B_v + B_m) \times F_a \times F_h \times R
$$

where:

- $N$ is admitted entries in the target working set;
- $B_k$, $B_v$, and $B_m$ are measured key, value, and metadata bytes;
- $F_a$ covers allocator and fragmentation overhead;
- $F_h$ is growth and failure headroom;
- $R$ is the physical copy count, including replicas.

Example:

~~~text
8,000,000 entries
48 B key + 512 B value + 80 B measured metadata = 640 B/entry
logical data = 5.12 GB
allocator factor 1.25, headroom 1.30, two physical copies

required memory = 5.12 * 1.25 * 1.30 * 2 = 16.64 GB
~~~

Validate with production-shaped serialized values and the cache's own memory-accounting command. Include replication/AOF buffers, fork copy-on-write exposure, client buffers, operating-system memory, and failover headroom where applicable.

### Admission and eviction are different decisions

- **Admission** asks whether a new object deserves cache space.
- **Eviction** chooses what to discard when space is needed.
- **Expiration** decides when freshness ends.

| Workload | Useful policy direction | Failure to test |
|---|---|---|
| Recency-heavy | LRU or segmented LRU | One scan evicts the hot set |
| Stable popularity | LFU or frequency-aware admission | Old popularity survives a regime change |
| Mixed recency/frequency | TinyLFU-style admission plus recency window | Sketch aging and burst behavior |
| Uniform random | Small or no cache | Memory buys little reuse |
| Objects with different costs | Cost/size-aware admission | Large cheap objects evict small expensive ones |

The first row describes the classic weakness of least-recently-used eviction. LRU keeps whatever was touched most recently, on the assumption that recent use predicts future use. A batch job or a crawler that reads every record once defeats that assumption completely: each record it touches becomes the most recently used, and by the time the scan finishes it has pushed out the entire hot set in favor of records that will never be read again. Frequency-based policies resist this, since one access does not make an item popular, and they have the opposite weakness of holding on to items that were popular last week. The policies in the third row combine the two. They keep a compact probabilistic estimate of how often each key has been requested, and when the cache is full they admit a new item only if its estimated frequency exceeds that of the item it would displace. A record seen once by a scan loses that comparison against an established hot key and is never admitted.

Redis's LRU and LFU policies are approximations. A **volatile** eviction policy considers only keys with expiration; non-expiring keys can consume the memory and leave no useful eviction candidates. For a pure derived cache, an all-keys policy is usually easier to reason about. For mixed durable and cache data, split workloads rather than depending on TTL discipline to create safety.

---

## Key and Value Design

### Key schema

A key should encode all semantic dimensions and no accidental ones:

~~~text
service:tenant:entity:key-schema-version:identity-or-query-hash
catalog:t-42:product:v3:sku-123
search:t-42:results:v7:sha256(canonical-query)
~~~

Requirements:

- use a stable, language-independent hash when hashing composite keys;
- canonicalize query parameters before hashing;
- include tenant, locale, permission class, model/index generation, and feature variant when they affect the result;
- never put secrets or unnecessary personal data in observable keys;
- bound key length and reject unbounded user-controlled cardinality;
- document ownership so two services do not mutate the same namespace.

A schema generation changes reachability without scanning and deleting old keys. Old generations still consume memory until expiry, so set a TTL and monitor orphaned bytes.

### Payload schema

Store enough metadata to reject unsafe reuse:

~~~text
{
  "payload_schema": 4,
  "source_version": 981274,
  "generated_at_ms": 1784389200123,
  "fresh_until_ms": 1784389230123,
  "stale_until_ms": 1784389530123,
  "value": ...
}
~~~

During rolling deploys, readers must either understand both old and new payloads or use different key generations. Deserialization failures are misses, not request crashes. Compression saves memory and network bytes but consumes CPU and can make small objects slower; choose it from measured payload distributions.

### Do not cache authorization decisions blindly

A response cache and an authorization system have different failure consequences. If a permission revocation must take effect immediately, validate a current authorization version or bypass the cache. Never share a personalized object solely because the URL matches. Include the principal or a reviewed authorization cohort in the key, and avoid caching sensitive responses in shared HTTP caches.

---

## Rollout and Verification

### Safe introduction

1. **Baseline:** measure origin QPS, service time, dependency fan-out, and capacity without the cache.
2. **Shadow keying:** compute proposed keys and sizes without serving cached values; detect cardinality and privacy mistakes.
3. **Dark fill:** populate a small isolated cache and derive the miss-ratio curve.
4. **Canary reads:** serve a small cohort while shadow-reading the origin and comparing source versions or payload digests.
5. **Failure tests:** inject timeout, empty cache, eviction pressure, malformed payload, and unavailable cache.
6. **Traffic ramp:** increase only while useful hit rate, origin load, freshness, and tail latency meet gates.
7. **Kill switch:** retain a bounded, protected bypass path and a way to disable fills independently of reads.

Never validate a cache only with a warm benchmark. Run the miss path and recovery path at production concurrency.

### Required telemetry

Per tier, key class, tenant, and region:

- request rate and conditional useful hit rate;
- hit, miss, bypass, stale, and error latency distributions;
- miss reason and origin work caused;
- entry age and source-version lag at serve time;
- logical bytes, resident bytes, fragmentation, and allocator pressure;
- admissions, expirations, evictions, rejected writes, and oversized items;
- hot-key and hot-shard contribution;
- serialization errors and key-generation distribution;
- cache spend and avoided-origin cost.

Use sampling for per-key telemetry; logging every key can create a new cost and privacy incident.

### Decision checklist

- [ ] Cache is derived from a named authoritative source.
- [ ] Freshness, stale serving, and negative caching are product decisions.
- [ ] Key semantics include tenant and authorization boundaries.
- [ ] Read and write races have version-aware handling.
- [ ] Effective hit rate and origin load are calculated across all tiers.
- [ ] Capacity comes from measured values and a miss-ratio curve.
- [ ] The cold-cache envelope fits origin or admission-control capacity.
- [ ] Cache timeouts consume only a small part of the request deadline.
- [ ] Rollout includes shadow comparison and an independently tested kill switch.
- [ ] Metrics distinguish useful hits from stale, incompatible, or slow hits.

## Key Takeaways

1. **A cache is a projection, not an owner.** The design is finished only when the contract names the authoritative system, the eligible reads, key and value versioning, the maximum acceptable age, miss and stale-hit behavior, cold-cache origin load, and the measurements that justify the cache.
2. **Policy names do not create atomicity.** Cache-aside and read-through decide who performs a load; write-through, write-around, and write-behind decide where writes flow. None of them makes an independent cache commit with the database.
3. **State hit rate as a conditional composition.** L1 hitting 80% of reads and L2 hitting 90% of what L1 misses gives 98% effective coverage and 400 origin reads per second at 20,000 requests per second; two numbers both labeled “90%” hide whether they are conditional.
4. **Size the origin from misses plus refresh.** Origin load is lambda times (1 - h) plus the refresh rate, so warming adds work rather than replacing it, and p95 miss cost needs its own model because one miss can hold a connection or fan out to several services.
5. **Working set comes from a trace, not a percentage.** Derive a miss-ratio curve per tenant, region, and endpoint; a single aggregate hides skew, and “20% of the database” is not evidence.
6. **Charge entries for their real footprint.** A 48 B key, a 512 B value, and 80 B of measured metadata cost 640 B per entry, and a 500 MB process-local L1 across 200 instances is 100 GB plus allocator pressure.
7. **Rollout is a sequence of gates.** Baseline without the cache, shadow keying, dark fill, canary reads that compare source versions or payload digests, injected failure tests, a gated ramp, and a kill switch that disables fills independently of reads.

---

## References

- [RFC 9111: HTTP Caching](https://www.rfc-editor.org/rfc/rfc9111.html)
- [RFC 5861: stale-while-revalidate and stale-if-error](https://www.rfc-editor.org/rfc/rfc5861.html)
- [Redis key eviction](https://redis.io/docs/latest/develop/reference/eviction/)
- [Redis server-assisted client-side caching](https://redis.io/docs/latest/develop/reference/client-side-caching/)
- [Caffeine: eviction and admission efficiency](https://github.com/ben-manes/caffeine/wiki/Efficiency)
- [Scaling Memcache at Facebook, NSDI 2013](https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/nishtala)

---

## Related Chapters

- [Cache Invalidation and Coherence](02-cache-invalidation.md): the write half of a promise this chapter is only allowed to state
- [Distributed Cache Internals](03-distributed-caching.md): where the tiers stop being process-local and acquire their own failure domain
- [Cache Stampede, Cold Start, and Warming](04-cache-stampede.md): what a miss costs when every client misses at the same moment
- [CDN Architecture](../06-scaling/04-cdn-architecture.md): the same economics at internet scale, with egress replacing origin load as the constraint
- [Embedding Tables and Sparse Model Infrastructure](../16-ml-systems/17-embedding-tables-sparse-models.md): parameters become a working set, so hit rate, admission, and miss cost decide serving feasibility

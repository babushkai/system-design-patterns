<div align="center">

<a href="https://design.babushkai.com/"><img src="public/favicon-book.svg" width="52" height="52" alt=""></a>

<h1>System Design Patterns</h1>

<p><strong>An architecture fieldbook for distributed, data, ML, and AI systems.</strong></p>

<p>Every chapter reads as a production contract: the invariant, the arithmetic behind it,<br>and the evidence that defends it.</p>

<p>
  <a href="https://design.babushkai.com/"><img alt="Read online" src="https://img.shields.io/badge/read-online-8a5a3b?style=flat-square"></a>
  <a href="https://github.com/babushkai/system-design-patterns/releases/latest"><img alt="PDF and EPUB" src="https://img.shields.io/github/v/release/babushkai/system-design-patterns?style=flat-square&label=pdf%20%C2%B7%20epub&color=8a5a3b"></a>
  <img alt="25 parts, 221 chapters" src="https://img.shields.io/badge/25%20parts-221%20chapters-4a3a30?style=flat-square">
  <a href="https://design.babushkai.com/ja/"><img alt="English and Japanese" src="https://img.shields.io/badge/English-%E6%97%A5%E6%9C%AC%E8%AA%9E-4a3a30?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-4a3a30?style=flat-square"></a>
</p>

<br>

<a href="https://design.babushkai.com/">
  <img
    src=".github/assets/fieldbook-demo.webp"
    width="880"
    alt="The fieldbook's landing page: a cloth-bound volume leans toward the pointer, opens in place into a two-page spread, turns a page by its corner, jumps from the contents to Part 6, and closes again."
  >
</a>

<p><sub>The volume on the landing page opens in place. Drag a page corner, use the arrow keys, or jump from the contents.</sub></p>

<p>
  <a href="https://design.babushkai.com/"><strong>Read the fieldbook</strong></a>
  &nbsp;&middot;&nbsp;
  <a href="https://github.com/babushkai/system-design-patterns/releases/latest">Download PDF or EPUB</a>
  &nbsp;&middot;&nbsp;
  <a href="https://design.babushkai.com/ja/">日本語版</a>
  &nbsp;&middot;&nbsp;
  <a href="#table-of-contents">Contents</a>
</p>

</div>

<br>

## Principles

| | Principle | In practice |
|---|---|---|
| I | **Contracts before components** | Start with invariants and observable promises, then choose the parts that keep them. |
| II | **Depth over breadth** | Follow each mechanism through overload, failure, recovery, and migration. |
| III | **Single-owner chapters** | Each concept lives in one chapter; neighbors link to it instead of repeating it. |
| IV | **Framework-agnostic reasoning** | Products appear as evidence, never as the architecture. |
| V | **Quantitative honesty** | Reported figures are sourced; illustrative numbers are labelled as such. |
| VI | **Verifiable decisions** | Failure traces, observability, rollout, and tests come with every design. |

Every claim in the fieldbook carries one of three evidence labels:

| Label | Meaning |
|---|---|
| **Documented** | A cited primary source states the behavior for its named version or publication scope. |
| **Inference** | The conclusion follows from stated mechanisms and assumptions; it is not attributed to an undisclosed deployment. |
| **Reference design** | A reusable architecture proposed by this book; thresholds and worked numbers remain illustrative until measured. |

## How to Read This Fieldbook

The parts are grouped by role, not by difficulty. Pick an entry point, then follow links: every chapter is written to be read alone, with the terms it needs either defined in place or linked. The link graph is part of the build, so it cannot rot quietly: every chapter ends with a curated Related Chapters list that states why each neighbor follows from the page you just read, and no chapter ships that nothing else points to.

| Parts | Role | How to read them |
|---|---|---|
| 1-7: [Foundations](01-foundations/01-acid-transactions.md) through [Real-Time](07-real-time/01-polling.md) | Mechanisms that every later chapter assumes | Read in order once, then keep as reference |
| 8-9: [Case Studies](08-case-studies/01-twitter.md), [Whitepapers](09-whitepapers/01-mapreduce.md) | Evidence for the mechanisms above | Read beside the mechanism chapter that names the system, not as a tour of companies; the pairing tables below give those neighbors |
| 10-15: [Security](10-security/01-authentication-fundamentals.md) through [Deployment](15-deployment/01-deployment-strategies.md) | Complete subsystems with their own failure models | Any order; each is one design surface |
| 16-19: [ML](16-ml-systems/01-ml-system-fundamentals.md), [LLM](17-llm-systems/01-agent-fundamentals.md), [Workflow](18-workflow-job-systems/01-workflow-system-fundamentals.md), and [Agent Engineering](19-compound-engineering/01-compound-engineering-fundamentals.md) | Applied domains built on Parts 1-6 | Start with Part 1, then take a track |
| 20: [Production Readiness](20-production-readiness/01-design-documents-and-decision-records.md) | The layer that turns a working design into an approved, verified, lawful one | Read when a design needs sign-off, a dependency needs an owner, or an audit needs evidence |
| 21: [Reference Designs](21-reference-designs/01-url-shortener.md) | Complete designs for recurring problems, assembled from the mechanism chapters | Read after the mechanisms a design names; each one closes with the review questions to ask of your own version |
| 22: [Always-On Agents](22-always-on-agents/01-always-on-agent-fundamentals.md) | Agents that hold a mandate for months and wake on events, timers, and schedules with nobody watching | Read after Parts 17 and 18; it assumes the agent loop and durable execution |
| 23: [LLM Architecture and Mathematical Foundations](23-llm-architecture/01-linear-algebra.md) | How token representations, attention, experts and alternative architectures carry information | Trace one decoder from input features to logits and calculate the state it retains |
| 24: [LLM Training and Post-Training](24-llm-training/01-pretraining.md) | How data, optimization, feedback and numerical precision shape a model | Plan a run, inspect one update and diagnose a loss spike before choosing a recovery |
| 25: [Inference Engines and Runtime Optimization](25-inference-runtime/01-inference-request.md) | How a request consumes compute, cache capacity and network bandwidth | Follow one request, then test optimizations under realistic arrivals and deadlines |

### Reading one chapter

Every chapter opens the same way, so you can stop as early as the question allows:

1. **TL;DR** - The verdict and the contract in two paragraphs. Usually enough to decide whether this chapter is yours.
2. **Primary Evidence and Scope** (where present) - Which source establishes each claim and where that source stops applying. Read it before repeating a number.
3. **Mechanism sections** - Behavior under load, contention, partial failure, and migration, with the arithmetic behind the claims.
4. **Failure traces and verification** - What breaks, what the evidence looks like in production, and how to prove a fix worked.
5. **Decision framework and Key Takeaways** (where present) - The part worth pasting into a design review.
6. **References** - Primary sources for the chapter, not a bibliography of anything adjacent.
7. **Related Chapters** - Three to eight neighbors, each with one line on why it follows from this one. Read it before opening a new tab.

Chapters own one concept each. Where two designs meet, the boundary is stated in both directions rather than repeated, so read the linked chapter instead of guessing where the other half lives.

[Follow a late payment for the last seat](21-reference-designs/05-ticketing-inventory-reservation.md#when-payment-arrives-after-the-hold-expires) to see how a lost response and a second reservation change the decision to issue a ticket or refund a charge.

### Reading tracks

For the LLM chapters, pick the question closest to your work. If you're new to the subject, begin with a slow reply. Try each exercise before reading the solution.

| Question | Read in this order | Decision you can practice |
|---|---|---|
| Why is the reply slow? | [Prefill and decode](25-inference-runtime/01-inference-request.md) → [KV cache](25-inference-runtime/02-kv-cache.md) → [Performance](25-inference-runtime/06-inference-performance.md) | Decide whether to ship an engine that generates more tokens but misses more deadlines. |
| What did the model see? | [Tokens](23-llm-architecture/03-tokenization-embeddings.md) → [Transformer block](23-llm-architecture/02-transformer-internals.md) → [Attention](23-llm-architecture/04-modern-attention.md) → [Long context](23-llm-architecture/05-long-context.md) | Find where a model lost the evidence for an answer. |
| What did the model learn? | [Pretraining](24-llm-training/01-pretraining.md) → [Data](24-llm-training/02-training-data.md) → [Stability](24-llm-training/08-training-stability.md) → [Post-training](24-llm-training/05-preference-optimization-rl.md) | Budget a run, investigate a loss spike and choose the feedback for the next update. |

For a design review, follow the constraint you found. A [Gram matrix](23-llm-architecture/01-linear-algebra.md) can reveal what compression discarded. A [reasoning model](24-llm-training/06-reasoning-models.md) may generate the right answer and still return the wrong one. A [delivery agent](17-llm-systems/13-agent-evaluation-infrastructure.md) can meet its deadline and still fail the customer.

<details>
<summary><strong>Show the other seventeen tracks</strong></summary>

- **Data correctness** - [ACID Transactions](01-foundations/01-acid-transactions.md) and [Isolation Levels](01-foundations/02-isolation-levels.md), then [Consistency Models](01-foundations/04-consistency-models.md), the three [replication](02-distributed-databases/01-single-leader-replication.md) chapters, [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md), and [Consensus Algorithms](02-distributed-databases/08-consensus-algorithms.md). Finish in [Storage Engines](03-storage-engines/01-b-trees.md) to see where durability actually lands.
- **Traffic that survives its own success** - [Capacity Planning](01-foundations/10-capacity-planning.md), then [Load Balancing](06-scaling/01-load-balancing.md), [Rate Limiting](06-scaling/05-rate-limiting.md), [Circuit Breakers](06-scaling/06-circuit-breakers.md), [Backpressure](06-scaling/07-backpressure.md), [Retries & Hedging](06-scaling/10-retries-timeouts-hedging.md), and [Cell-Based Architecture](06-scaling/11-cell-based-architecture.md).
- **Multi-region and edge** - [DNS & Connections](06-scaling/13-dns-and-connection-management.md), [Network Transport Internals](06-scaling/14-network-transport-internals.md), [Multi-Region Architecture](06-scaling/09-multi-region-architecture.md), [CDN Architecture](06-scaling/04-cdn-architecture.md), and [Disaster Recovery](15-deployment/05-disaster-recovery.md).
- **Moving data without lying** - [Message Queue Architecture](05-messaging/01-message-queues.md), [Message Ordering](05-messaging/03-message-ordering.md), [Delivery & Effect Boundaries](05-messaging/04-delivery-guarantees.md), [Outbox, Inbox & CDC](05-messaging/07-outbox-pattern.md), then [Batch Execution](13-data-pipelines/01-batch-processing.md), [Stream Execution](13-data-pipelines/02-stream-processing.md), [Lakehouse Table Formats](13-data-pipelines/05-lakehouse-table-formats.md), and [Analytical Query Engines](13-data-pipelines/03-analytical-query-engines.md).
- **Owning it in production** - [Tracing & Telemetry Pipelines](11-observability/01-distributed-tracing.md), [Metrics Systems](11-observability/02-metrics-monitoring.md), [Production Logging](11-observability/03-logging.md), [Alert Evaluation](11-observability/04-alerting.md), [SLOs & Error-Budget Control](11-observability/05-slos-error-budgets.md), and [Incident Command](11-observability/07-incident-management.md), plus [Progressive Delivery](15-deployment/01-deployment-strategies.md) and [Database Migrations](15-deployment/03-database-migrations.md).
- **Identity and trust** - [Authentication Systems](10-security/01-authentication-fundamentals.md), [OAuth 2.0 and OpenID Connect](10-security/02-oauth2-openid-connect.md), [JOSE and JWT Verification](10-security/03-jwt-tokens.md), [API Threat Boundaries](10-security/04-api-security.md), [Cryptographic Key Architecture](10-security/06-encryption.md), and [Authorization at Scale](10-security/07-authorization-patterns.md), with [DDoS Defense Architecture](10-security/09-ddos-defense.md) for traffic whose only purpose is exhaustion.
- **Work that outlives the request** - [Workflow Fundamentals](18-workflow-job-systems/01-workflow-system-fundamentals.md), [Background Jobs & Workers](18-workflow-job-systems/02-background-jobs-worker-pools.md), [Durable Execution](18-workflow-job-systems/04-durable-execution-workflow-engines.md), [Effect Commit Protocols](18-workflow-job-systems/06-retry-idempotency-compensation.md), and [Leases, Heartbeats & Recovery](18-workflow-job-systems/08-leases-heartbeats-recovery.md).
- **AI systems** - [ML System Fundamentals](16-ml-systems/01-ml-system-fundamentals.md), [Feature Stores](16-ml-systems/02-feature-stores.md), [Model Serving](16-ml-systems/03-model-serving.md), and [Offline Evaluation](16-ml-systems/12-offline-evaluation-metrics.md), then [LLM Infrastructure](17-llm-systems/05-llm-infrastructure.md), [GPU Inference Internals](17-llm-systems/11-gpu-inference-internals.md), [RAG Patterns](17-llm-systems/04-rag-patterns.md), and [LLM Evaluation](17-llm-systems/10-llm-evaluation.md).
- **Reads that stay fast and honest** - [Cache Strategies & Economics](04-caching/01-cache-strategies.md) and [Invalidation & Coherence](04-caching/02-cache-invalidation.md) decide how much staleness you are selling, then [Distributed Cache Internals](04-caching/03-distributed-caching.md) and [Stampede, Cold Start & Warming](04-caching/04-cache-stampede.md) show what happens when the cache leaves, with [CDN Architecture](06-scaling/04-cdn-architecture.md) for the same argument one layer out.
- **Real-time delivery and collaboration** - [Client Delivery Transports](07-real-time/01-polling.md) picks how a client learns that something changed, [Publish-Subscribe Architecture](05-messaging/02-pub-sub.md) and [Presence](07-real-time/06-presence.md) carry the fan-out, [WebRTC](07-real-time/05-webrtc.md) covers peer media, and [Collaborative Sync & CRDTs](07-real-time/07-crdts-collaborative-editing.md) with [Conflict Resolution](02-distributed-databases/04-conflict-resolution.md) settle two people typing at once.
- **Service boundaries and API contracts** - [Service Boundaries & Decomposition](12-service-mesh/05-service-boundaries.md) decides whether a boundary should exist and what it may own, [Discovery & Control-Plane State](12-service-mesh/01-service-discovery.md), [Mesh Data & Control Planes](12-service-mesh/03-sidecar-pattern.md), and [Edge Gateway & API Mediation](12-service-mesh/02-api-gateway.md) decide where cross-cutting policy lives, then [API Design & Evolution](12-service-mesh/04-api-design-patterns.md), [API Threat Boundaries](10-security/04-api-security.md), and [Zero-Trust Workload Architecture](10-security/05-zero-trust-architecture.md) decide what each hop is allowed to assume.
- **Retrieval and ranking** - [Index Architecture & Internals](14-search-systems/01-inverted-indexes.md) and [Lexical Query Execution](14-search-systems/02-full-text-search.md) build the lexical path, [Vector Retrieval Systems](14-search-systems/03-vector-search.md) builds the semantic one, [Geospatial Indexing](14-search-systems/05-geospatial-indexing.md) answers what is near a point, then [Ranking & Evaluation](14-search-systems/04-ranking-algorithms.md) and [Typeahead & Autocomplete](14-search-systems/06-typeahead-autocomplete.md) turn scores into a product, with [RAG Patterns](17-llm-systems/04-rag-patterns.md) and [Recommendation Systems](16-ml-systems/07-recommendation-systems.md) as the two consumers.
- **Operating a delivery agent** - [Harness Engineering](17-llm-systems/09-harness-engineering.md) limits which booking a worker can change. [Agent Inference](17-llm-systems/12-agent-inference.md) compares three ways to meet the deadline. [Agent Evaluation Infrastructure](17-llm-systems/13-agent-evaluation-infrastructure.md) tests whether the faster policy is safe to release.
- **Engineering systems for coding agents** - [Platform Fundamentals](19-compound-engineering/01-compound-engineering-fundamentals.md), [Tool & Runtime Contracts](19-compound-engineering/02-coding-agent-tool-design.md), and [Context & Policy Plane](19-compound-engineering/03-agent-context-engineering.md) build the platform, then [Repository Architecture](19-compound-engineering/04-ai-native-software-architecture.md), [Verification & Governance](19-compound-engineering/05-quality-engineering-with-ai-agents.md), and [Parallel Development](19-compound-engineering/06-compound-development-workflows.md) make it survive a fleet of agents, on top of [Agent Fundamentals](17-llm-systems/01-agent-fundamentals.md) and [Harness Engineering](17-llm-systems/09-harness-engineering.md).
- **Measuring at scale** - [Metrics Systems](11-observability/02-metrics-monitoring.md) defines what is recorded, [Time-Series Storage Engines](03-storage-engines/09-time-series-storage.md) shows why cardinality rather than volume is the limit, [Probabilistic Sketches](03-storage-engines/10-probabilistic-sketches.md) keeps counts and percentiles mergeable, and [Analytical Query Engines](13-data-pipelines/03-analytical-query-engines.md) takes the per-entity questions a metrics store should refuse.
- **Reference designs for recurring problems** - [URL Shortener](21-reference-designs/01-url-shortener.md) for identifier allocation and cache-bounded revocation, [Notification Delivery Platform](21-reference-designs/02-notification-delivery.md) for consent and irreversible sends, [Web Crawler](21-reference-designs/03-web-crawler.md) for scheduling under politeness, [Ad Click Aggregation](21-reference-designs/04-ad-click-aggregation.md) for event-time counts that are billed, [Ticketing & Inventory Reservation](21-reference-designs/05-ticketing-inventory-reservation.md) for holds under contention, and [Order Matching Engine](21-reference-designs/06-order-matching-engine.md) for a deterministic single-writer core.
- **From design review to signed-off production** - [Design Documents & ADRs](20-production-readiness/01-design-documents-and-decision-records.md) and [Architecture Review & Governance](20-production-readiness/02-architecture-review-and-governance.md) put the decision on paper and give it a forum, [Third-Party & Supply Chain](20-production-readiness/03-third-party-dependencies-and-supply-chain.md) prices the failure modes that decision inherits, [Verification Strategy](20-production-readiness/04-verification-strategy-for-distributed-systems.md) proves it survives interleavings and injected faults, and [Data Retention & Compliance](20-production-readiness/05-data-retention-and-compliance-engineering.md) keeps it lawful after launch, on top of [Resilience Testing & Fault Injection](11-observability/09-resilience-testing-and-fault-injection.md) and [Progressive Delivery](15-deployment/01-deployment-strategies.md), which supply the two verifiers no pre-production environment can replicate.

</details>

### Papers next to mechanisms

The whitepaper chapters are analyses of what a paper actually established, so they are most useful paired with the chapter that uses the design. Read the mechanism first when you need a decision; read the paper first when you want to know where the vocabulary came from.

<details>
<summary><strong>Show the paper pairings</strong></summary>

| Paper | Mechanism chapters it grounds |
|---|---|
| [MapReduce](09-whitepapers/01-mapreduce.md) | [Batch Execution](13-data-pipelines/01-batch-processing.md) |
| [Dynamo](09-whitepapers/02-dynamo.md) | [Leaderless Replication](02-distributed-databases/03-leaderless-replication.md), [Conflict Resolution](02-distributed-databases/04-conflict-resolution.md) |
| [Bigtable](09-whitepapers/03-bigtable.md) | [LSM Trees](03-storage-engines/02-lsm-trees.md), [Column Storage](03-storage-engines/06-column-storage.md) |
| [Spanner](09-whitepapers/04-spanner.md) | [Distributed Time](01-foundations/05-distributed-time.md), [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md) |
| [TAO](09-whitepapers/05-tao.md) | [Secondary Indexes](02-distributed-databases/06-secondary-indexes.md), [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md) |
| [Kafka](09-whitepapers/06-kafka.md) | [Message Ordering](05-messaging/03-message-ordering.md), [Delivery & Effect Boundaries](05-messaging/04-delivery-guarantees.md) |
| [Raft](09-whitepapers/07-raft.md) | [Consensus Algorithms](02-distributed-databases/08-consensus-algorithms.md), [Leader Election](02-distributed-databases/09-leader-election.md) |
| [Chubby](09-whitepapers/08-chubby.md) | [Distributed Locks](01-foundations/09-distributed-locks.md), [Leader Election](02-distributed-databases/09-leader-election.md) |
| [Aurora](09-whitepapers/09-aurora.md) | [Write-Ahead Logging](03-storage-engines/04-write-ahead-logging.md), [Single-Leader Replication](02-distributed-databases/01-single-leader-replication.md) |
| [CockroachDB](09-whitepapers/10-cockroachdb.md) | [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md), [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md) |
| [Zanzibar](09-whitepapers/11-zanzibar.md) | [Authorization at Scale](10-security/07-authorization-patterns.md) |
| [Monarch](09-whitepapers/12-monarch.md) | [Metrics Systems & Monitoring](11-observability/02-metrics-monitoring.md), [Tracing & Telemetry Pipelines](11-observability/01-distributed-tracing.md) |
| [FoundationDB](09-whitepapers/13-foundationdb.md) | [Consensus Algorithms](02-distributed-databases/08-consensus-algorithms.md), [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md) |
| [DynamoDB (2022)](09-whitepapers/14-dynamodb-2022.md) | [Database Sharding](06-scaling/03-database-sharding.md), [Secondary Indexes](02-distributed-databases/06-secondary-indexes.md) |
| [The Transformer](09-whitepapers/15-attention-transformers.md) | [Transformer Internals](23-llm-architecture/02-transformer-internals.md), [Modern Attention Mechanisms](23-llm-architecture/04-modern-attention.md), [GPU Inference Internals](17-llm-systems/11-gpu-inference-internals.md), [LLM Infrastructure](17-llm-systems/05-llm-infrastructure.md) |

</details>

### Products next to mechanisms

Each case study starts from a product you can use today and works back to the mechanism that decided its shape. Read the mechanism chapter first when the design question is already yours; read the case study first when you want to see what the constraint looks like at real scale.

<details>
<summary><strong>Show the product pairings</strong></summary>

| Product | Mechanism chapters it stresses |
|---|---|
| [Twitter/X](08-case-studies/01-twitter.md) | [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md), [Backpressure](06-scaling/07-backpressure.md), [Outbox, Inbox & CDC](05-messaging/07-outbox-pattern.md) |
| [Instagram](08-case-studies/02-instagram.md) | [CDN Architecture](06-scaling/04-cdn-architecture.md), [Stampede, Cold Start & Warming](04-caching/04-cache-stampede.md), [Object Storage & Commit Protocols](03-storage-engines/08-object-storage.md) |
| [Uber](08-case-studies/03-uber.md) | [Distributed Time](01-foundations/05-distributed-time.md), [Secondary Indexes](02-distributed-databases/06-secondary-indexes.md), [Message Ordering](05-messaging/03-message-ordering.md) |
| [Netflix](08-case-studies/04-netflix.md) | [Cell-Based Architecture](06-scaling/11-cell-based-architecture.md), [Durable Execution](18-workflow-job-systems/04-durable-execution-workflow-engines.md), [Recommendation Systems](16-ml-systems/07-recommendation-systems.md) |
| [Slack](08-case-studies/05-slack.md) | [Delivery & Effect Boundaries](05-messaging/04-delivery-guarantees.md), [Client Delivery Transports](07-real-time/01-polling.md), [Lexical Query Execution](14-search-systems/02-full-text-search.md) |
| [Stripe](08-case-studies/06-stripe.md) | [Idempotency](01-foundations/08-idempotency.md), [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md), [SLOs & Error-Budget Control](11-observability/05-slos-error-budgets.md) |
| [Dropbox](08-case-studies/07-dropbox.md) | [Object Storage & Commit Protocols](03-storage-engines/08-object-storage.md), [Collaborative Sync & CRDTs](07-real-time/07-crdts-collaborative-editing.md), [Disaster Recovery & Reconstruction](15-deployment/05-disaster-recovery.md) |
| [Discord](08-case-studies/08-discord.md) | [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md), [Presence](07-real-time/06-presence.md), [LSM Trees](03-storage-engines/02-lsm-trees.md) |
| [Google Maps](08-case-studies/09-google-maps.md) | [Typeahead & Autocomplete](14-search-systems/06-typeahead-autocomplete.md), [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md), [Dataset Management & Versioning](16-ml-systems/11-dataset-management-versioning.md) |
| [WhatsApp](08-case-studies/10-whatsapp.md) | [Cryptographic Key Architecture](10-security/06-encryption.md), [Client Delivery Transports](07-real-time/01-polling.md), [Network Transport Internals](06-scaling/14-network-transport-internals.md) |
| [Figma](08-case-studies/11-figma.md) | [Conflict Resolution](02-distributed-databases/04-conflict-resolution.md), [Collaborative Sync & CRDTs](07-real-time/07-crdts-collaborative-editing.md), [Write-Ahead Logging](03-storage-engines/04-write-ahead-logging.md) |
| [Cloudflare](08-case-studies/12-cloudflare.md) | [Multi-Region Architecture](06-scaling/09-multi-region-architecture.md), [Multi-Tenant Isolation & Lifecycle](06-scaling/12-multi-tenancy.md), [SLOs & Error-Budget Control](11-observability/05-slos-error-budgets.md) |
| [LLM Inference Platforms](08-case-studies/13-llm-inference-platforms.md) | [Inference Engine Architecture](25-inference-runtime/04-inference-engines.md), [Inference Performance Engineering](25-inference-runtime/06-inference-performance.md), [GPU Inference Internals](17-llm-systems/11-gpu-inference-internals.md), [LLM Infrastructure](17-llm-systems/05-llm-infrastructure.md), [FinOps & Cost Engineering](11-observability/06-finops-cost-engineering.md) |
| [OpenAI Skydive](08-case-studies/14-openai-skydive.md) | [WebRTC Media Systems](07-real-time/05-webrtc.md), [Agent Inference](17-llm-systems/12-agent-inference.md), [Effect Commit Protocols for Workflows](18-workflow-job-systems/06-retry-idempotency-compensation.md) |

</details>

## Table of Contents

<details open>
<summary><strong>25 parts, 221 chapters</strong></summary>

<!-- BOOK_TOC:START -->

### Part 1: Foundations
- [ACID Transactions](01-foundations/01-acid-transactions.md)
- [Isolation Levels](01-foundations/02-isolation-levels.md)
- [CAP Theorem](01-foundations/03-cap-theorem.md)
- [Consistency Models](01-foundations/04-consistency-models.md)
- [Distributed Time](01-foundations/05-distributed-time.md)
- [Failure Semantics, Detection, and Recovery Boundaries](01-foundations/06-failure-modes.md)
- [Idempotency and Operation Identity](01-foundations/08-idempotency.md)
- [Distributed Locks and Leases](01-foundations/09-distributed-locks.md)
- [Capacity Planning and Back-of-the-Envelope Estimation](01-foundations/10-capacity-planning.md)

### Part 2: Distributed Databases
- [Single-Leader Replication](02-distributed-databases/01-single-leader-replication.md)
- [Multi-Leader Replication](02-distributed-databases/02-multi-leader-replication.md)
- [Leaderless Replication](02-distributed-databases/03-leaderless-replication.md)
- [Conflict Resolution](02-distributed-databases/04-conflict-resolution.md)
- [Partitioning Strategies](02-distributed-databases/05-partitioning-strategies.md)
- [Secondary Indexes in Distributed Databases](02-distributed-databases/06-secondary-indexes.md)
- [Distributed Transactions](02-distributed-databases/07-distributed-transactions.md)
- [Consensus Algorithms](02-distributed-databases/08-consensus-algorithms.md)
- [Leader Election](02-distributed-databases/09-leader-election.md)
- [Workload-Driven Data Modeling and Derived Projections](02-distributed-databases/10-data-modeling.md)

### Part 3: Storage Engines
- [B-Trees](03-storage-engines/01-b-trees.md)
- [LSM Trees](03-storage-engines/02-lsm-trees.md)
- [SSTables and Compaction](03-storage-engines/03-sstables-compaction.md)
- [Write-Ahead Logging (WAL)](03-storage-engines/04-write-ahead-logging.md)
- [Bloom Filters](03-storage-engines/05-bloom-filters.md)
- [Column-Oriented Storage](03-storage-engines/06-column-storage.md)
- [Data Encoding](03-storage-engines/07-data-encoding.md)
- [Object Storage Architecture and Commit Protocols](03-storage-engines/08-object-storage.md)
- [Time-Series Storage Engines](03-storage-engines/09-time-series-storage.md)
- [Probabilistic Sketches](03-storage-engines/10-probabilistic-sketches.md)

### Part 4: Caching
- [Cache Semantics and Economics](04-caching/01-cache-strategies.md)
- [Cache Invalidation and Coherence](04-caching/02-cache-invalidation.md)
- [Distributed Cache Internals](04-caching/03-distributed-caching.md)
- [Cache Stampede, Cold Start, and Warming](04-caching/04-cache-stampede.md)

### Part 5: Messaging
- [Message Queue Architecture](05-messaging/01-message-queues.md)
- [Publish-Subscribe Architecture](05-messaging/02-pub-sub.md)
- [Message Ordering](05-messaging/03-message-ordering.md)
- [Delivery Guarantees and Effect Boundaries](05-messaging/04-delivery-guarantees.md)
- [Event Sourcing and Domain Logs](05-messaging/05-event-sourcing.md)
- [CQRS and Projection Architecture](05-messaging/06-cqrs.md)
- [Transactional Outbox, Inbox, and CDC Publication](05-messaging/07-outbox-pattern.md)
- [Poison-Message Quarantine and Redrive](05-messaging/08-dead-letter-queues.md)

### Part 6: Scaling
- [Load Balancing](06-scaling/01-load-balancing.md)
- [Horizontal vs Vertical Scaling](06-scaling/02-horizontal-vertical.md)
- [Database Sharding](06-scaling/03-database-sharding.md)
- [CDN Architecture](06-scaling/04-cdn-architecture.md)
- [Rate Limiting: Admission Policy and Distributed Budgets](06-scaling/05-rate-limiting.md)
- [Circuit Breakers: Dependency State and Concurrency Control](06-scaling/06-circuit-breakers.md)
- [Backpressure: Bounded Buffers, Flow Control, and Load Shedding](06-scaling/07-backpressure.md)
- [Auto-Scaling: Delayed Feedback, Headroom, and Safe Scale-Down](06-scaling/08-auto-scaling.md)
- [Multi-Region Architecture: Authority, Routing, and Failover](06-scaling/09-multi-region-architecture.md)
- [Retries, Timeouts, and Hedging: Deadline and Attempt Budgets](06-scaling/10-retries-timeouts-hedging.md)
- [Cell-Based Architecture and Shuffle Sharding](06-scaling/11-cell-based-architecture.md)
- [Multi-Tenant Isolation and Tenant Lifecycle Architecture](06-scaling/12-multi-tenancy.md)
- [DNS and Connection Management](06-scaling/13-dns-and-connection-management.md)
- [Network Transport Internals](06-scaling/14-network-transport-internals.md)

### Part 7: Real-Time Systems
- [Client Delivery Transports](07-real-time/01-polling.md)
- [WebRTC Media Systems](07-real-time/05-webrtc.md)
- [Presence as Derived Multi-Session State](07-real-time/06-presence.md)
- [Collaborative Document Replication and CRDT Sync Engines](07-real-time/07-crdts-collaborative-editing.md)

### Part 8: Case Studies
- [Twitter/X Timelines: Evidence, Inference, and Reference Design](08-case-studies/01-twitter.md)
- [Instagram: Evidence, Inference, and a Media-System Reference Design](08-case-studies/02-instagram.md)
- [Uber: Evidence, Inference, and a Real-Time Marketplace Reference Design](08-case-studies/03-uber.md)
- [Netflix: Evidence, Inference, and a Streaming Reference Design](08-case-studies/04-netflix.md)
- [Slack: Evidence, Inference, and a Durable Real-Time Messaging Reference Design](08-case-studies/05-slack.md)
- [Stripe: Designing a Correct Payment State Machine](08-case-studies/06-stripe.md)
- [Dropbox: Convergent File Sync over Immutable Content](08-case-studies/07-dropbox.md)
- [Discord: Hot-Key Isolation for Text, Presence, and Voice](08-case-studies/08-discord.md)
- [Google Maps: Versioned Geospatial Data, Tiles, Routing, and ETA](08-case-studies/09-google-maps.md)
- [WhatsApp: End-to-End Encrypted Multi-Device Messaging](08-case-studies/10-whatsapp.md)
- [Figma System Design](08-case-studies/11-figma.md)
- [Cloudflare System Design](08-case-studies/12-cloudflare.md)
- [LLM Inference Platforms: Serving Tokens at Planetary Scale](08-case-studies/13-llm-inference-platforms.md)
- [OpenAI Skydive: Near-Real-Time Computer Use](08-case-studies/14-openai-skydive.md)

### Part 9: Whitepapers
- [MapReduce (OSDI 2004): Evidence-First Paper Analysis](09-whitepapers/01-mapreduce.md)
- [Dynamo (SOSP 2007): Evidence-First Paper Analysis](09-whitepapers/02-dynamo.md)
- [Bigtable (OSDI 2006): Evidence-First Paper Analysis](09-whitepapers/03-bigtable.md)
- [Spanner (OSDI 2012): Evidence-First Paper Analysis](09-whitepapers/04-spanner.md)
- [TAO (USENIX ATC 2013): Evidence-First Paper Analysis](09-whitepapers/05-tao.md)
- [Kafka (NetDB 2011): Evidence-First Paper Analysis](09-whitepapers/06-kafka.md)
- [Raft (USENIX ATC 2014): Evidence-First Paper Analysis](09-whitepapers/07-raft.md)
- [Chubby (OSDI 2006): Evidence-First Paper Analysis](09-whitepapers/08-chubby.md)
- [Amazon Aurora (SIGMOD 2017): Evidence-First Paper Analysis](09-whitepapers/09-aurora.md)
- [CockroachDB (SIGMOD 2020): Evidence-First Paper Analysis](09-whitepapers/10-cockroachdb.md)
- [Zanzibar: Google's Consistent, Global Authorization System](09-whitepapers/11-zanzibar.md)
- [Monarch: Google's Planet-Scale In-Memory Time Series Database](09-whitepapers/12-monarch.md)
- [FoundationDB: A Distributed, Unbundled, Transactional Key-Value Store](09-whitepapers/13-foundationdb.md)
- [Amazon DynamoDB (2022): Predictability as the Product](09-whitepapers/14-dynamodb-2022.md)
- [Attention Is All You Need: The Transformer](09-whitepapers/15-attention-transformers.md)

### Part 10: Security
- [Authentication Systems](10-security/01-authentication-fundamentals.md)
- [OAuth 2.0 and OpenID Connect](10-security/02-oauth2-openid-connect.md)
- [JOSE and JSON Web Token Verification](10-security/03-jwt-tokens.md)
- [API Threat Boundaries and Abuse Resistance](10-security/04-api-security.md)
- [Zero-Trust Service and Workload Architecture](10-security/05-zero-trust-architecture.md)
- [Cryptographic Key and Data-Protection Architecture](10-security/06-encryption.md)
- [Authorization at Scale](10-security/07-authorization-patterns.md)
- [Threat Modeling and Abuse Case Engineering](10-security/08-threat-modeling-and-abuse-cases.md)
- [DDoS Defense Architecture](10-security/09-ddos-defense.md)
- [Passkeys and Phishing-Resistant Authentication](10-security/10-passkeys-and-phishing-resistant-authentication.md)
- [OAuth 2.1 and High-Assurance Authorization Profiles](10-security/11-oauth-security-profiles.md)
- [Workload and Agent Identity Delegation](10-security/12-workload-and-agent-identity.md)
- [Identity Lifecycle and Continuous Access Evaluation](10-security/13-identity-lifecycle-and-continuous-access.md)
- [Verifiable Credentials and Selective Disclosure](10-security/14-verifiable-credentials-and-selective-disclosure.md)

### Part 11: Observability and Operations
- [Distributed Tracing and Telemetry Pipelines](11-observability/01-distributed-tracing.md)
- [Metrics Systems and Monitoring](11-observability/02-metrics-monitoring.md)
- [Production Logging Architecture](11-observability/03-logging.md)
- [Alert Evaluation and Notification](11-observability/04-alerting.md)
- [SLOs and Error-Budget Control](11-observability/05-slos-error-budgets.md)
- [FinOps and Cost Engineering](11-observability/06-finops-cost-engineering.md)
- [Incident Command and Learning](11-observability/07-incident-management.md)
- [Performance Engineering and Profiling](11-observability/08-performance-engineering-and-profiling.md)
- [Resilience Testing and Fault Injection](11-observability/09-resilience-testing-and-fault-injection.md)

### Part 12: Service Connectivity and APIs
- [Service Discovery and Control-Plane State](12-service-mesh/01-service-discovery.md)
- [Edge Gateway and API Mediation](12-service-mesh/02-api-gateway.md)
- [Service Mesh Data and Control Planes](12-service-mesh/03-sidecar-pattern.md)
- [API Design and Evolution](12-service-mesh/04-api-design-patterns.md)
- [Service Boundaries and Decomposition: Where to Cut and When Not To](12-service-mesh/05-service-boundaries.md)

### Part 13: Data Pipelines
- [Batch Execution: DAGs, Shuffle, and Safe Reprocessing](13-data-pipelines/01-batch-processing.md)
- [Stream Execution: Time, State, Recovery, and Backpressure](13-data-pipelines/02-stream-processing.md)
- [Analytical Query Engines](13-data-pipelines/03-analytical-query-engines.md)
- [Change Data Capture: Snapshot, Tail, Apply, and Repair](13-data-pipelines/04-change-data-capture.md)
- [Lakehouse Table Formats: Snapshots, Commits, and Maintenance](13-data-pipelines/05-lakehouse-table-formats.md)

### Part 14: Search Systems
- [Search Index Architecture and Internals](14-search-systems/01-inverted-indexes.md)
- [Lexical Query Execution](14-search-systems/02-full-text-search.md)
- [Vector Retrieval Systems](14-search-systems/03-vector-search.md)
- [Ranking and Evaluation Systems](14-search-systems/04-ranking-algorithms.md)
- [Geospatial Indexing](14-search-systems/05-geospatial-indexing.md)
- [Typeahead and Autocomplete](14-search-systems/06-typeahead-autocomplete.md)

### Part 15: Deployment
- [Progressive Delivery and Deployment Strategies](15-deployment/01-deployment-strategies.md)
- [Feature-Flag Control Planes](15-deployment/02-feature-flags.md)
- [Database Schema Migrations](15-deployment/03-database-migrations.md)
- [Software Delivery Control Planes and GitOps Reconciliation](15-deployment/04-cicd-gitops.md)
- [Disaster Recovery and Data Reconstruction](15-deployment/05-disaster-recovery.md)
- [Service and Platform Migration](15-deployment/06-migration-strategies.md)
- [Compute Platform and Scheduling Architecture](15-deployment/07-compute-platform-scheduling.md)

### Part 16: ML Systems
- [ML System Fundamentals](16-ml-systems/01-ml-system-fundamentals.md)
- [Feature Stores](16-ml-systems/02-feature-stores.md)
- [Model Serving](16-ml-systems/03-model-serving.md)
- [Model Monitoring](16-ml-systems/04-model-monitoring.md)
- [Training Pipelines](16-ml-systems/05-training-pipelines.md)
- [Model Deployment and Rollouts](16-ml-systems/06-model-deployment-rollouts.md)
- [Recommendation Systems](16-ml-systems/07-recommendation-systems.md)
- [Online Experiments](16-ml-systems/08-online-experiments.md)
- [ML Risk and Governance](16-ml-systems/09-ml-risk-governance.md)
- [Label and Ground-Truth Systems](16-ml-systems/10-label-ground-truth-systems.md)
- [Dataset Management and Versioning](16-ml-systems/11-dataset-management-versioning.md)
- [Offline Evaluation and Metric Design](16-ml-systems/12-offline-evaluation-metrics.md)
- [Model Registry and ML Metadata](16-ml-systems/13-model-registry-metadata.md)
- [ML Capacity and Cost Planning](16-ml-systems/14-ml-capacity-cost-planning.md)
- [Distributed Training Internals](16-ml-systems/15-distributed-training-internals.md)
- [Continual Learning and Model Freshness](16-ml-systems/16-continual-learning-model-freshness.md)
- [Embedding Tables and Sparse Model Infrastructure](16-ml-systems/17-embedding-tables-sparse-models.md)

### Part 17: LLM Systems
- [LLM Agent Fundamentals](17-llm-systems/01-agent-fundamentals.md)
- [Agent Orchestration Patterns](17-llm-systems/02-orchestration-patterns.md)
- [Multi-Agent Systems](17-llm-systems/03-multi-agent-systems.md)
- [Retrieval-Augmented Generation Systems](17-llm-systems/04-rag-patterns.md)
- [LLM Infrastructure](17-llm-systems/05-llm-infrastructure.md)
- [Prompt Engineering](17-llm-systems/06-prompt-engineering.md)
- [Fine-Tuning Patterns](17-llm-systems/07-fine-tuning-patterns.md)
- [Context Management](17-llm-systems/08-context-management.md)
- [Harness Engineering](17-llm-systems/09-harness-engineering.md)
- [LLM Evaluation and Observability](17-llm-systems/10-llm-evaluation.md)
- [GPU Inference Internals](17-llm-systems/11-gpu-inference-internals.md)
- [Agent Inference: Serving Multi-Step LLM Workloads](17-llm-systems/12-agent-inference.md)
- [Agent Evaluation Infrastructure](17-llm-systems/13-agent-evaluation-infrastructure.md)

### Part 18: Workflow & Job Systems
- [Workflow System Fundamentals](18-workflow-job-systems/01-workflow-system-fundamentals.md)
- [Background Jobs and Worker Pools](18-workflow-job-systems/02-background-jobs-worker-pools.md)
- [Distributed Scheduling and Timer Services](18-workflow-job-systems/03-distributed-cron-scheduling.md)
- [Durable Execution and Workflow Engines](18-workflow-job-systems/04-durable-execution-workflow-engines.md)
- [DAG Orchestration](18-workflow-job-systems/05-dag-orchestration.md)
- [Effect Commit Protocols for Workflows](18-workflow-job-systems/06-retry-idempotency-compensation.md)
- [Priority, Fairness, and Backpressure](18-workflow-job-systems/07-priority-fairness-backpressure.md)
- [Leases, Heartbeats, and Recovery](18-workflow-job-systems/08-leases-heartbeats-recovery.md)
- [Workflow Observability and Replay](18-workflow-job-systems/09-workflow-observability-replay.md)

### Part 19: Engineering Systems for Coding Agents
- [Coding Agent Platform Fundamentals](19-compound-engineering/01-compound-engineering-fundamentals.md)
- [Tool and Runtime Contracts for Coding Agents](19-compound-engineering/02-coding-agent-tool-design.md)
- [Repository Context and Policy Plane](19-compound-engineering/03-agent-context-engineering.md)
- [Repository Architecture for Safe Agentic Change](19-compound-engineering/04-ai-native-software-architecture.md)
- [Verification and Governance for Agentic Change](19-compound-engineering/05-quality-engineering-with-ai-agents.md)
- [Parallel Development and Integration](19-compound-engineering/06-compound-development-workflows.md)

### Part 20: Production Readiness and Governance
- [Design Documents and Architecture Decision Records](20-production-readiness/01-design-documents-and-decision-records.md)
- [Architecture Review and Technical Governance](20-production-readiness/02-architecture-review-and-governance.md)
- [Third-Party Dependency and Supply Chain Architecture](20-production-readiness/03-third-party-dependencies-and-supply-chain.md)
- [Verification Strategy for Distributed Systems](20-production-readiness/04-verification-strategy-for-distributed-systems.md)
- [Data Retention and Compliance Engineering](20-production-readiness/05-data-retention-and-compliance-engineering.md)

### Part 21: Reference Designs
- [URL Shortener: Identifier Allocation and the Redirect Path](21-reference-designs/01-url-shortener.md)
- [Notification Delivery Platform: Preferences, Fan-Out, and Provider Semantics](21-reference-designs/02-notification-delivery.md)
- [Web Crawler: Frontier, Politeness, and Freshness](21-reference-designs/03-web-crawler.md)
- [Ad Click Aggregation: Event Time, Deduplication, and Reconciliation](21-reference-designs/04-ad-click-aggregation.md)
- [Ticketing and Inventory Reservation: Holds, Contention, and Fair Admission](21-reference-designs/05-ticketing-inventory-reservation.md)
- [Order Matching Engine: Sequencing, Determinism, and Replay](21-reference-designs/06-order-matching-engine.md)
- [Reactions and Leaderboards](21-reference-designs/07-reactions-and-leaderboards.md)

### Part 22: Always-On Agents
- [Always-On Agents: The Standing Process Model](22-always-on-agents/01-always-on-agent-fundamentals.md)
- [Wake Sources, Mailboxes, and Scheduling](22-always-on-agents/02-wake-triggers-scheduling.md)
- [The Session Log and Durable Runtime](22-always-on-agents/03-session-log-durable-runtime.md)
- [Memory Lifecycle for Standing Agents](22-always-on-agents/04-memory-lifecycle.md)
- [Standing Authority and Containment](22-always-on-agents/05-standing-authority-containment.md)
- [Attention, Evaluation, and Operations](22-always-on-agents/06-attention-evaluation-operations.md)

### Part 23: LLM Architecture and Mathematical Foundations
- [Linear Algebra for LLMs](23-llm-architecture/01-linear-algebra.md)
- [Transformer Internals](23-llm-architecture/02-transformer-internals.md)
- [Tokenization and Embeddings](23-llm-architecture/03-tokenization-embeddings.md)
- [Modern Attention Mechanisms](23-llm-architecture/04-modern-attention.md)
- [Long-Context Models](23-llm-architecture/05-long-context.md)
- [Mixture of Experts](23-llm-architecture/06-mixture-of-experts.md)
- [Multimodal Language Models](23-llm-architecture/07-multimodal-models.md)
- [State Space and Diffusion Language Models](23-llm-architecture/08-alternative-architectures.md)

### Part 24: LLM Training and Post-Training
- [Pretraining at Scale](24-llm-training/01-pretraining.md)
- [LLM Training Data Engineering](24-llm-training/02-training-data.md)
- [Optimizers for Language Models](24-llm-training/03-optimizers.md)
- [Training Efficiency and Numerical Stability](24-llm-training/04-training-efficiency.md)
- [Preference Optimization and Reinforcement Learning](24-llm-training/05-preference-optimization-rl.md)
- [Training Reasoning Models](24-llm-training/06-reasoning-models.md)
- [Adapter Training and Model Merging](24-llm-training/07-adapters-and-merging.md)
- [Diagnosing Training Instability](24-llm-training/08-training-stability.md)

### Part 25: Inference Engines and Runtime Optimization
- [Anatomy of an Inference Request](25-inference-runtime/01-inference-request.md)
- [KV Cache Internals](25-inference-runtime/02-kv-cache.md)
- [GPU Kernels for Attention](25-inference-runtime/03-gpu-kernels.md)
- [Inference Engine Architecture](25-inference-runtime/04-inference-engines.md)
- [Advanced Decoding](25-inference-runtime/05-advanced-decoding.md)
- [Inference Performance Engineering](25-inference-runtime/06-inference-performance.md)
- [Quantization for Inference](25-inference-runtime/07-model-quantization.md)
- [Distributed Inference and KV Transfer](25-inference-runtime/08-distributed-inference.md)

<!-- BOOK_TOC:END -->

</details>

## Notation

| Symbol | Meaning |
|--------|---------|
| N | Total nodes/replicas |
| W | Write quorum size |
| R | Read quorum size |
| f | Failures tolerated |

## References

The books, papers, engineering blogs, and lectures the fieldbook draws on, beyond the per-chapter references.

<details>
<summary><strong>Show the full reading list</strong></summary>

### Books

| Book | Author | Topics |
|------|--------|--------|
| [Designing Data-Intensive Applications](https://dataintensive.net/) | Martin Kleppmann | Replication, partitioning, transactions, distributed systems |
| [System Design Interview Vol. 1](https://www.amazon.com/System-Design-Interview-insiders-Second/dp/B08CMF2CQF) | Alex Xu | Rate limiting, consistent hashing, key-value stores |
| [System Design Interview Vol. 2](https://www.amazon.com/System-Design-Interview-Insiders-Guide/dp/1736049119) | Alex Xu | Real-world systems, proximity services, stock exchange |
| [Database Internals](https://www.databass.dev/) | Alex Petrov | B-trees, LSM trees, storage engines, distributed databases |
| [Understanding Distributed Systems](https://understandingdistributed.systems/) | Roberto Vitillo | Networking, coordination, scalability, resiliency |
| [Building Microservices](https://www.oreilly.com/library/view/building-microservices-2nd/9781492034018/) | Sam Newman | Service decomposition, integration, deployment |

### Original Papers

#### Distributed Systems Foundations

- [Time, Clocks, and the Ordering of Events](https://lamport.azurewebsites.net/pubs/time-clocks.pdf) - Lamport, 1978
- [Impossibility of Distributed Consensus with One Faulty Process (FLP)](https://groups.csail.mit.edu/tds/papers/Lynch/jacm85.pdf) - Fischer, Lynch, Paterson, 1985
- [The Part-Time Parliament (Paxos)](https://lamport.azurewebsites.net/pubs/lamport-paxos.pdf) - Lamport, 1998
- [Paxos Made Simple](https://lamport.azurewebsites.net/pubs/paxos-simple.pdf) - Lamport, 2001

#### Storage & Databases

- [The Google File System](https://static.googleusercontent.com/media/research.google.com/en//archive/gfs-sosp2003.pdf) - Ghemawat et al., 2003
- [MapReduce: Simplified Data Processing on Large Clusters](https://static.googleusercontent.com/media/research.google.com/en//archive/mapreduce-osdi04.pdf) - Dean & Ghemawat, 2004
- [Bigtable: A Distributed Storage System for Structured Data](https://static.googleusercontent.com/media/research.google.com/en//archive/bigtable-osdi06.pdf) - Chang et al., 2006
- [Dynamo: Amazon's Highly Available Key-value Store](https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf) - DeCandia et al., 2007
- [Spanner: Google's Globally-Distributed Database](https://static.googleusercontent.com/media/research.google.com/en//archive/spanner-osdi2012.pdf) - Corbett et al., 2012
- [Amazon Aurora: Design Considerations for High Throughput Cloud-Native Relational Databases](https://web.stanford.edu/class/cs245/readings/aurora.pdf) - Verbitski et al., 2017

#### Consensus & Coordination

- [The Chubby Lock Service for Loosely-Coupled Distributed Systems](https://static.googleusercontent.com/media/research.google.com/en//archive/chubby-osdi06.pdf) - Burrows, 2006
- [ZooKeeper: Wait-free coordination for Internet-scale systems](https://www.usenix.org/legacy/event/atc10/tech/full_papers/Hunt.pdf) - Hunt et al., 2010
- [In Search of an Understandable Consensus Algorithm (Raft)](https://raft.github.io/raft.pdf) - Ongaro & Ousterhout, 2014

#### Messaging & Streaming

- [Kafka: a Distributed Messaging System for Log Processing](http://notes.stephenholiday.com/Kafka.pdf) - Kreps et al., 2011
- [The Log: What every software engineer should know about real-time data's unifying abstraction](https://engineering.linkedin.com/distributed-systems/log-what-every-software-engineer-should-know-about-real-time-datas-unifying) - Jay Kreps, 2013

#### Social & Web Scale

- [TAO: Facebook's Distributed Data Store for the Social Graph](https://www.usenix.org/system/files/conference/atc13/atc13-bronson.pdf) - Bronson et al., 2013
- [Scaling Memcache at Facebook](https://www.usenix.org/system/files/conference/nsdi13/nsdi13-final170_update.pdf) - Nishtala et al., 2013
- [F4: Facebook's Warm BLOB Storage System](https://www.usenix.org/system/files/conference/osdi14/osdi14-paper-muralidhar.pdf) - Muralidhar et al., 2014

#### NewSQL

- [CockroachDB: The Resilient Geo-Distributed SQL Database](https://dl.acm.org/doi/pdf/10.1145/3318464.3386134) - Taft et al., 2020
- [TiDB: A Raft-based HTAP Database](https://www.vldb.org/pvldb/vol13/p3072-huang.pdf) - Huang et al., 2020

### Engineering Blogs

| Company | Notable Posts |
|---------|---------------|
| [Netflix Tech Blog](https://netflixtechblog.com/) | Microservices, chaos engineering, streaming |
| [Uber Engineering](https://www.uber.com/blog/engineering/) | Real-time systems, geospatial, scaling |
| [Meta Engineering](https://engineering.fb.com/) | TAO, distributed systems, ML infrastructure |
| [Stripe Engineering](https://stripe.com/blog/engineering) | API design, idempotency, payments |
| [Cloudflare Blog](https://blog.cloudflare.com/) | Edge computing, DNS, DDoS mitigation |
| [Discord Engineering](https://discord.com/blog/engineering-posts) | Real-time messaging, voice, scaling |
| [Slack Engineering](https://slack.engineering/) | Messaging architecture, search, reliability |
| [Dropbox Tech Blog](https://dropbox.tech/) | Sync, storage, infrastructure |
| [Pinterest Engineering](https://medium.com/pinterest-engineering) | Recommendations, search, scaling |
| [LinkedIn Engineering](https://engineering.linkedin.com/blog) | Kafka, data infrastructure, ML |
| [Twitter Engineering](https://blog.twitter.com/engineering) | Timeline, real-time, graph processing |
| [Spotify Engineering](https://engineering.atspotify.com/) | Streaming, personalization, microservices |
| [GitHub Engineering](https://github.blog/category/engineering/) | Git internals, availability, scaling |
| [Shopify Engineering](https://shopify.engineering/) | E-commerce, flash sales, payments |

### Online Resources

| Resource | Description |
|----------|-------------|
| [High Scalability](http://highscalability.com/) | Architecture case studies |
| [The Morning Paper](https://blog.acolyer.org/) | CS paper summaries (archived) |
| [Papers We Love](https://paperswelove.org/) | Community for reading CS papers |
| [Distributed Systems Reading List](https://dancres.github.io/Pages/) | Curated paper collection |
| [System Design Primer](https://github.com/donnemartin/system-design-primer) | Popular GitHub resource |
| [ByteByteGo](https://bytebytego.com/) | Visual system design explanations |
| [Awesome Distributed Systems](https://github.com/theanalyst/awesome-distributed-systems) | Curated resources list |

### Video Lectures

| Course | Institution | Topics |
|--------|-------------|--------|
| [MIT 6.824: Distributed Systems](https://pdos.csail.mit.edu/6.824/) | MIT | MapReduce, Raft, Spanner, distributed transactions |
| [CMU 15-445: Database Systems](https://15445.courses.cs.cmu.edu/) | CMU | Storage, indexing, query processing, concurrency |
| [CMU 15-721: Advanced Database Systems](https://15721.courses.cs.cmu.edu/) | CMU | In-memory databases, query optimization |
| [Stanford CS244B: Distributed Systems](https://www.scs.stanford.edu/20sp-cs244b/) | Stanford | Consensus, replication, distributed storage |

### Additional Books

#### Architecture & Design Patterns

| Book | Author | Topics |
|------|--------|--------|
| [Clean Architecture](https://www.oreilly.com/library/view/clean-architecture-a/9780134494272/) | Robert C. Martin | Dependency rule, boundaries, components, frameworks |
| [Patterns of Enterprise Application Architecture](https://martinfowler.com/books/eaa.html) | Martin Fowler | Domain logic, data source, web presentation patterns |
| [Domain-Driven Design](https://www.domainlanguage.com/ddd/) | Eric Evans | Bounded contexts, aggregates, ubiquitous language |
| [Implementing Domain-Driven Design](https://www.oreilly.com/library/view/implementing-domain-driven-design/9780133039900/) | Vaughn Vernon | Practical DDD patterns and techniques |
| [Release It!](https://pragprog.com/titles/mnee2/release-it-second-edition/) | Michael Nygard | Stability patterns, capacity, networking |
| [Software Architecture: The Hard Parts](https://www.oreilly.com/library/view/software-architecture-the/9781492086888/) | Ford, Richards, Sadalage, Dehghani | Trade-off analysis, modularity, decomposition |
| [Fundamentals of Software Architecture](https://www.oreilly.com/library/view/fundamentals-of-software/9781492043447/) | Mark Richards, Neal Ford | Architecture styles, characteristics, decisions |
| [A Philosophy of Software Design](https://web.stanford.edu/~ouster/cgi-bin/book.php) | John Ousterhout | Complexity, modules, abstractions, comments |

#### Distributed Systems & Reliability

| Book | Author | Topics |
|------|--------|--------|
| [Site Reliability Engineering](https://sre.google/sre-book/table-of-contents/) | Google | SLOs, error budgets, toil, monitoring, on-call |
| [The Site Reliability Workbook](https://sre.google/workbook/table-of-contents/) | Google | Practical SRE implementation |
| [Distributed Systems](https://www.distributed-systems.net/index.php/books/ds4/) | Tanenbaum & Van Steen | Processes, communication, naming, coordination |
| [Designing Distributed Systems](https://www.oreilly.com/library/view/designing-distributed-systems/9781491983638/) | Brendan Burns | Patterns for scalable, reliable services |
| [Database Reliability Engineering](https://www.oreilly.com/library/view/database-reliability-engineering/9781491925935/) | Campbell & Majors | Database operations, infrastructure, recovery |
| [Web Scalability for Startup Engineers](https://www.oreilly.com/library/view/web-scalability-for/9780071843669/) | Artur Ejsmont | Practical scaling strategies |

#### Data & Streaming

| Book | Author | Topics |
|------|--------|--------|
| [Streaming Systems](https://www.oreilly.com/library/view/streaming-systems/9781491983867/) | Akidau, Chernyak, Lax | Watermarks, windows, triggers, exactly-once |
| [Kafka: The Definitive Guide](https://www.oreilly.com/library/view/kafka-the-definitive/9781492043072/) | Shapira, Palino, et al. | Kafka internals, producers, consumers, operations |
| [Making Sense of Stream Processing](https://www.oreilly.com/library/view/making-sense-of/9781492042563/) | Martin Kleppmann | Event sourcing, change capture, stream processing |
| [Data Mesh](https://www.oreilly.com/library/view/data-mesh/9781492092384/) | Zhamak Dehghani | Decentralized data architecture |
| [The Data Warehouse Toolkit](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/books/) | Ralph Kimball | Dimensional modeling, ETL, BI |

#### Performance & Optimization

| Book | Author | Topics |
|------|--------|--------|
| [Systems Performance](https://www.brendangregg.com/systems-performance-2nd-edition-book.html) | Brendan Gregg | Linux, observability, methodologies, tools |
| [BPF Performance Tools](https://www.brendangregg.com/bpf-performance-tools-book.html) | Brendan Gregg | Linux BPF observability and tracing |
| [High Performance MySQL](https://www.oreilly.com/library/view/high-performance-mysql/9781492080503/) | Silvia Botros, Jeremy Tinley | Query optimization, replication, scaling |
| [High Performance Browser Networking](https://hpbn.co/) | Ilya Grigorik | TCP, UDP, TLS, HTTP/2, WebSocket, WebRTC |

### More Papers

#### Consistency & Transactions

- [Linearizability: A Correctness Condition for Concurrent Objects](https://cs.brown.edu/~mph/HerlihyW90/p463-herlihy.pdf) - Herlihy & Wing, 1990
- [A Critique of ANSI SQL Isolation Levels](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-95-51.pdf) - Berenson et al., 1995
- [Large-scale Incremental Processing Using Distributed Transactions and Notifications (Percolator)](https://research.google/pubs/pub36726/) - Peng & Dabek, 2010
- [Calvin: Fast Distributed Transactions for Partitioned Database Systems](http://cs.yale.edu/homes/thomson/publications/calvin-sigmod12.pdf) - Thomson et al., 2012
- [Highly Available Transactions: Virtues and Limitations](https://www.vldb.org/pvldb/vol7/p181-bailis.pdf) - Bailis et al., 2013
- [Serializable Snapshot Isolation in PostgreSQL](https://drkp.net/papers/ssi-vldb12.pdf) - Ports & Grittner, 2012

#### Distributed Data Structures

- [Consistent Hashing and Random Trees](https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf) - Karger et al., 1997
- [CRUSH: Controlled, Scalable, Decentralized Placement of Replicated Data](https://ceph.io/assets/pdfs/weil-crush-sc06.pdf) - Weil et al., 2006
- [A Comprehensive Study of Convergent and Commutative Replicated Data Types (CRDTs)](https://hal.inria.fr/inria-00555588/document) - Shapiro et al., 2011
- [The Phi Accrual Failure Detector](https://www.cs.cornell.edu/projects/Quicksilver/public_pdfs/SRDS04.pdf) - Hayashibara et al., 2004

#### Search & Indexing

- [The Anatomy of a Large-Scale Hypertextual Web Search Engine](http://infolab.stanford.edu/~backrub/google.html) - Brin & Page, 1998
- [Web Search for a Planet: The Google Cluster Architecture](https://static.googleusercontent.com/media/research.google.com/en//archive/googlecluster-ieee.pdf) - Barroso et al., 2003
- [Elasticsearch: The Definitive Guide (online)](https://www.elastic.co/guide/en/elasticsearch/guide/current/index.html) - Clinton Gormley, Zachary Tong

#### Machine Learning Systems

- [Scaling Distributed Machine Learning with the Parameter Server](https://www.cs.cmu.edu/~muli/file/parameter_server_osdi14.pdf) - Li et al., 2014
- [TensorFlow: A System for Large-Scale Machine Learning](https://www.usenix.org/system/files/conference/osdi16/osdi16-abadi.pdf) - Abadi et al., 2016
- [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) - Sculley et al., 2015
- [TFX: A TensorFlow-Based Production-Scale Machine Learning Platform](https://dl.acm.org/doi/10.1145/3097983.3098021) - Baylor et al., 2017
- [Data Validation for Machine Learning](https://mlsys.org/Conferences/2019/doc/2019/167.pdf) - Breck et al., 2019
- [TensorFlow Serving: Flexible, High-Performance ML Serving](https://arxiv.org/abs/1712.06139) - Olston et al., 2017
- [Deep Neural Networks for YouTube Recommendations](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf) - Covington et al., 2016
- [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792) - Cheng et al., 2016
- [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/) - Yi et al., 2019
- [Diversity-Promoting Recommendation with Determinantal Point Processes](https://arxiv.org/abs/1603.07645) - Chen et al., 2018
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) - Rajbhandari et al., 2019
- [Trustworthy Online Controlled Experiments](https://www.cambridge.org/core/books/trustworthy-online-controlled-experiments/6A3B263E7114E81B95669A95B219C1D8) - Kohavi et al., 2020
- [Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED)](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) - Deng et al., 2013
- [Overlapping Experiment Infrastructure: More, Better, Faster Experimentation](https://research.google/pubs/overlapping-experiment-infrastructure-more-better-faster-experimentation/) - Tang et al., 2010
- [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) - Mitchell et al., 2019
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) - Gebru et al., 2018
- [A Unified Approach to Interpreting Model Predictions (SHAP)](https://arxiv.org/abs/1705.07874) - Lundberg & Lee, 2017
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) - NIST, 2023

#### Container & Orchestration

- [Borg, Omega, and Kubernetes](https://queue.acm.org/detail.cfm?id=2898444) - Burns et al., 2016
- [Large-scale cluster management at Google with Borg](https://research.google/pubs/pub43438/) - Verma et al., 2015
- [Mesos: A Platform for Fine-Grained Resource Sharing in the Data Center](https://people.eecs.berkeley.edu/~alig/papers/mesos.pdf) - Hindman et al., 2011

</details>

## License

Released under the [MIT License](LICENSE).

<br>

<div align="center">
<sub><a href="https://design.babushkai.com/">design.babushkai.com</a> &nbsp;&middot;&nbsp; Built with VitePress &nbsp;&middot;&nbsp; Corrections and pull requests welcome</sub>
</div>

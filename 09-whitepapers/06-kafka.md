# Kafka (NetDB 2011): Evidence-First Paper Analysis

## TL;DR

The 2011 Kafka paper describes a much smaller system than modern Kafka: brokers store **partitioned append-only files**, consumers pull by byte offset, and retention is independent of acknowledgements. Replication, durable producer acknowledgements, idempotent production, transactions, and KRaft were outside the published design.

## Publication Identity and Historical Boundary

Kafka began at LinkedIn as a way of moving very large volumes of activity data, such as page views and searches, from the services that produced it to the many systems that wanted it. Existing message brokers were designed around individual messages, tracking the delivery of each one to each consumer, and that bookkeeping made them far too slow for the volumes involved.

Kafka's central decision was to treat the stream as a log: an append-only file to which messages are written in order and from which nothing is removed when a message is read. The broker does not track what each consumer has received. A consumer simply remembers its own position in the log, a single number, and reads forward from it. That one change has several consequences. Writing and reading are both sequential, which is what disks and operating-system caches handle best. A consumer can rewind and read old data again, since nothing was deleted. And any number of independent consumers can read the same log at their own pace without affecting the broker or each other. The paper describes the original system of 2011, which lacked the replication and transactional features added later, and should be read with that in mind.

- **Paper:** *Kafka: a Distributed Messaging System for Log Processing*
- **Authors:** Jay Kreps, Neha Narkhede, and Jun Rao, LinkedIn
- **Venue and version:** NetDB workshop, 2011
- **System described:** LinkedIn's first production Kafka architecture, benchmarked against ActiveMQ 5.4 and RabbitMQ 2.4

Modern Kafka guarantees are not used as evidence for the 2011 paper; later replication appears separately below.

For present-day pattern language, see [Message Queues](../05-messaging/01-message-queues.md), [Message Ordering](../05-messaging/03-message-ordering.md), and [Delivery Guarantees](../05-messaging/04-delivery-guarantees.md).

## Problem and Workload

LinkedIn needed to collect large volumes of operational and activity events from online services, feed both near-real-time consumers and Hadoop/data-warehouse loading, retain data for replay, and add consumers without multiplying producer integrations.

Traditional enterprise messaging systems carried features and state that this workload did not always need: per-message delivery tracking, rich headers, broker-managed subscriber cursors, and deletion tied to consumption. Kafka narrowed the problem:

- messages belong to topics;
- a topic has independent ordered partitions;
- producers append batches;
- consumers pull sequential ranges using offsets;
- a consumer group divides partitions among its members;
- time/size retention, not successful delivery, controls deletion.

That is closer to a distributed commit log than a work queue. It enables replay and multiple independent consumers, but ordering stops at a partition and consumers own progress semantics.

## Durable State and Core Invariants

In the paper, each topic partition is an ever-growing logical log represented by segment files. A message ID is its **byte offset** in the partition, not a broker-assigned opaque UUID. The offset lets a consumer request “messages beginning here” without the broker maintaining per-consumer delivery records.

Three invariants follow:

1. A broker appends to the end of a partition and never reorders existing bytes.
2. Within one consumer group, one consumer owns a partition at a time, so that partition's records are delivered in log order to one processing stream.
3. Consumer progress is separate from log retention. Rewinding the offset replays data; a slow consumer does not force immediate retention of every message unless configured retention still covers it.

There is no total order across partitions. If business events require a single order, their partitioning key must route them to one partition, concentrating that ordered stream's throughput and availability on one broker in the original design.

## Storage and Transfer Path

The broker writes messages to ordinary append-only files and relies on the operating system page cache rather than maintaining a second application cache. Old segments can be removed as coarse files according to retention, avoiding per-message deletion and free-list management.

The paper emphasizes end-to-end batching:

- producers send a message set in one request;
- brokers append that set contiguously;
- consumers fetch a large byte range;
- Linux `sendfile` transfers page-cache data to the socket without copying it through a user-space buffer.

Sequential I/O, page-cache reuse, fewer system calls, and a compact record format reinforce one another. “Disk-backed” therefore does not mean every consumer read waits for a physical disk: recent log tails are often already in the page cache.

Producers choose a partition, either randomly for balance or by a semantic key so related records share order. The 2011 broker does not transparently split one partition; the chosen partition count is both the parallelism ceiling for a consumer group and an operational placement decision.

## Consumer Coordination and Delivery Semantics

Brokers and consumers register in ZooKeeper. A consumer-group member observes membership or broker changes, sorts consumers and available partitions, and deterministically claims its share. Algorithm 1 writes ownership and reads each partition's stored offset from ZooKeeper.

The decentralized rebalance can race: two consumers may attempt ownership concurrently and retry after conflict. It also pauses or moves partitions when group membership changes. The paper favors this client-side coordination to keep brokers stateless with respect to consumers.

Delivery semantics depend on when the consumer stores its offset relative to processing:

- save before processing: a crash can skip work;
- process before saving: a crash can replay records, producing duplicates;
- atomically store output and source offset in the same destination transaction: the destination can make replay exactly-once relative to itself.

The LinkedIn Hadoop loader used the third pattern by committing data and offsets together in HDFS only after a successful MapReduce task. The broker itself did not provide transactions. The paper explicitly says applications that care about duplicates need offset-based or business-key deduplication.

## Failure Behavior in the Published System

Each record carries a CRC. On broker recovery, Kafka scans and removes records with inconsistent CRCs, protecting against partial writes and detected corruption.

The larger limitation is stark: **the 2011 implementation has no built-in replication**. If a broker fails, its unconsumed partitions are unavailable. If its storage is permanently damaged, those messages are lost. Section 6 lists replication as future work.

Producer durability is also weak in the benchmarked path. The producer did not wait for a broker acknowledgement; the paper says this raises throughput but provides no guarantee that every published message reached the broker. Asynchronous broker flush means even receipt and process failure do not necessarily imply durable media persistence.

ZooKeeper preserves group metadata, but it does not replicate log bytes. A healthy coordination service cannot recover a destroyed partition.

These facts are why it is incorrect to attach modern `acks=all`, ISR, idempotent-producer, or transaction guarantees to the NetDB results.

## Experimental Evidence and Fair Interpretation

Section 5 used two Linux machines, each with eight 2 GHz cores, 16 GB RAM, six disks in RAID 10, and a 1 Gbit link. One machine ran the broker; the other ran a single producer or consumer. Brokers asynchronously flushed their persistence stores. This is a single-broker throughput experiment, not a distributed-failure benchmark.

### Producer experiment

Each system received 10 million messages of 200 bytes. Kafka used batch sizes 1 and 50; the authors could not configure comparable producer batching in ActiveMQ or RabbitMQ and assumed batch size 1 for them.

- Kafka averaged 50,000 messages/s at batch 1.
- Kafka averaged 400,000 messages/s at batch 50, nearly saturating the 1 Gbit link.
- The paper reports at least twice RabbitMQ's throughput and orders of magnitude above ActiveMQ in that setup.

The comparison is not feature-equivalent. Kafka's producer did not wait for acknowledgements, while the competing products offered more messaging features. The paper itself says the purpose is to demonstrate the potential of specialization, not prove the other systems inferior.

The record-format result is similarly bounded: the measured overhead was 9 bytes per Kafka message versus 144 bytes for ActiveMQ, making ActiveMQ use 70% more space for this 200-byte, 10-million-message dataset. Header requirements and indexing explain much of the difference.

### Consumer experiment

A single consumer fetched 10 million messages. Fetches requested up to 1,000 messages or about 200 KB; all records fit in memory/page cache. Kafka averaged 22,000 messages/s, more than four times ActiveMQ and RabbitMQ in the reported run. The authors attribute the result to compact records, no broker-side per-message delivery updates, and `sendfile`.

Because everything was cache-resident, the experiment does not establish cold-storage throughput, multi-consumer scaling, replication cost, tail latency, or recovery time.

### Production snapshot

At publication, LinkedIn reported hundreds of gigabytes and close to one billion messages/day, with roughly 10-second average end-to-end latency into the offline-analysis pipeline without much tuning. This describes that deployment and pipeline, not a Kafka latency guarantee.

## Limits and Assumptions

- One partition is the ordering and consumer-parallelism unit; skewed partition keys create hot brokers.
- The paper's producer path may lose messages before broker receipt or durable flush.
- No broker replication means machine loss can become data loss.
- Consumer-side offsets make replay powerful but move duplicate/skip correctness to the application.
- ZooKeeper-based group coordination can rebalance and temporarily stop partition processing.
- Time-based retention assumes consumers recover before required data expires.
- The benchmark favors Kafka's narrow feature set and does not match durability semantics.

## What Later Kafka Changed

The 2011 paper predates three distinct authorities in modern Kafka. Ask what must change next before interpreting a healthy status light.

| Decision | Authority | Evidence during an incident |
|---|---|---|
| Which broker leads partition P? | [KRaft controller quorum](https://kafka.apache.org/41/operations/kraft/) and its metadata log | Compare the elected controller, committed metadata and the leader epoch observed by brokers. A controller election need not move P. |
| Which prefix of P has replicated? | Partition leader and in-sync replicas | Compare the leader's log end with the high watermark. A controller quorum never acknowledges each payload. Transaction visibility can lag this replicated prefix. |
| Which member reads P next, and where does it resume? | [Consumer group coordinator](https://kafka.apache.org/42/implementation/distribution/), assignment protocol and committed offsets | Check member assignments and the next offset for this group. A rebalance can move P between consumers while its broker leader stays put. |

In a test cluster, replace one consumer, then separately move a partition leader. Record group assignment, broker leadership and the first offset processed after each change. These two incidents can produce the same lag graph while requiring different repairs.

### A committed record and a missing effect

In [modern Kafka](https://kafka.apache.org/41/design/design/), a producer gets a successful acknowledgement for record 89. A broker fails. A new consumer takes over at offset 90, yet the order represented by 89 never reaches the warehouse. Which evidence would distinguish a lost record from a skipped one?

| Boundary | Evidence to collect | What it establishes |
|---|---|---|
| Partition replication | Producer acknowledgement mode, in-sync replicas at the write, leader changes and the surviving log | With [acks=all](https://kafka.apache.org/41/configuration/producer-configs/) the in-sync set acknowledges. The configured replication factor alone cannot tell you which copies were current. |
| Consumer ownership | Group generation, assignment history and committed next offset | A new owner starting at 90 normally skips 89. Committing 90 says nothing about a warehouse transaction. |
| External effect | Warehouse receipt keyed by event ID | A matching receipt can resolve a lost reply. An absent receipt calls for reconciliation before replay. |

Reproduce the incident by pausing the handler for 89 after polling it. Commit the poll position, force a rebalance and inspect the new owner's first fetch. Then repeat with progress limited to the first unfinished record. In the second run, 89 returns. A later record that already finished may return too, so commit its receipt with its warehouse update.

A Kafka transaction can couple consumed offsets to output records in Kafka. It cannot include this separate warehouse commit. Moving log segments to cheaper storage changes the cost and latency of replay without repairing a cursor that skips work.

## Design Review Questions

1. What entity requires ordering, and can all its events safely share one partition?
2. When may a producer acknowledge: process receipt, page cache, local fsync, or replicated commit?
3. Where is consumer progress stored relative to the side effect it represents?
4. How long can a consumer be down before retention destroys required replay data?
5. What happens to availability and durability when a partition leader or disk fails?
6. Are benchmark comparisons matched for acknowledgements, flush, replication, batch size, and cache state?
7. Is partition count sufficient for growth without making coordination and recovery excessive?

## References

- [Kreps, Narkhede, and Rao, *Kafka: a Distributed Messaging System for Log Processing* (NetDB 2011), archived paper PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/09/Kafka.pdf)
- [Apache Kafka project archive of the 2011 NetDB material](https://cwiki.apache.org/confluence/download/attachments/27822226/Kafka-netdb-06-2011.pdf)
- [Apache Kafka, official high-level replication design](https://cwiki.apache.org/confluence/spaces/KAFKA/pages/27840158/Kafka%2BReplication)
- [Apache Kafka, official detailed replication design](https://cwiki.apache.org/confluence/spaces/KAFKA/pages/27844516/kafka%2BDetailed%2BReplication%2BDesign%2BV3)

---

## Related Chapters

- [Message Queue Architecture](../05-messaging/01-message-queues.md): the queue model this design replaced with a log, and what that changed for consumers
- [Message Ordering](../05-messaging/03-message-ordering.md): a partition as the ordering domain, still the most misread sentence in the paper
- [Delivery Guarantees and Effect Boundaries](../05-messaging/04-delivery-guarantees.md): where exactly-once was negotiated into a system designed around at-least-once
- [Stream Execution](../13-data-pipelines/02-stream-processing.md): the consumers that turned a log into a processing substrate with state and watermarks

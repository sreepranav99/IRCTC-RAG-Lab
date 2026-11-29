# NebulaCloud Distributed Storage Architecture: NebulaStore Core

## 1. Architectural Overview
NebulaStore is a globally distributed, multi-master object and blob storage fabric built on top of a shared-nothing cluster architecture. It is designed to guarantee high availability (99.999% SLA) and linear horizontal scaling across multi-region cloud availability zones.

```
+-------------------------------------------------------------+
|                      NebulaStore Gateway                    |
|             (HTTP/3, gRPC, S3-Compatible Layer)            |
+-------------------------------------------------------------+
                               |
               +---------------+---------------+
               |                               |
        +-------------+                 +-------------+
        | Read Router |                 | Write Router|
        +-------------+                 +-------------+
               |                               |
      +--------+--------+             +--------+--------+
      |        |        |             |        |        |
    Shard 1 Shard 2  Shard 3        Shard 1 Shard 2  Shard 3
      |        |        |             |        |        |
   +-----------------------+       +-----------------------+
   |   Multi-Paxos Log     |       | Erasure Coding (8+4)  |
   +-----------------------+       +-----------------------+
```

## 2. Distributed Consensus: Enhanced Multi-Paxos
NebulaStore utilizes an optimized variant of the Multi-Paxos consensus algorithm termed **NebulaPaxos-v3**. 

* **Leader Election:** Leaders are elected with an adaptive heartbeat interval of 350ms. If no leader heartbeat is received within 1200ms, a follower triggers an election ballot.
* **Lease Mechanism:** Read leases last for 5000ms. Reads served by the leaseholder do not incur round-trip quorum latencies.
* **Quorum Sizing:** For a cluster of $2F + 1$ storage nodes, a write quorum requires confirmation from at least $F + 1$ replicas. In a standard 7-node zone, write quorum requires 4 nodes ($N=7, F=3$).
* **Replication Lag Threshold:** If replica replication lag exceeds 1500ms, the node is automatically marked as `DEGRADED_SYNC` and excluded from read-lease serving.

## 3. Storage Tiering & Erasure Coding
NebulaStore avoids full replication for cold and warm data by implementing **Reed-Solomon Erasure Coding (8+4)**:
* Each 64MB object chunk is split into 8 data blocks and 4 parity blocks.
* The system can tolerate the simultaneous loss of up to 4 arbitrary storage nodes without data loss or downtime.
* Rebuild throughput is capped at 450 MB/s per storage node to prevent network starvation of active client read/write workloads.

## 4. In-Memory Vector & Metadata Caching
Metadata lookups are accelerated by an integrated L1 cache (**NebulaMemCache**):
* Caching engine utilizes a modified Clock-Pro cache eviction policy.
* Cache hit latency: 0.12ms at p95, 0.45ms at p99.
* Write-through invalidation is broadcast via a dedicated UDP multicast bus (`239.255.10.1:9092`).

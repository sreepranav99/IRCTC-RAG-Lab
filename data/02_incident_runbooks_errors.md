# NebulaCloud SRE Incident Response Runbook & Error Code Catalog

## 1. Critical Storage Errors

### ERR_STORAGE_IO_409: Concurrent Lease Conflict
* **Severity:** Sev-2
* **Symptom:** Client receives HTTP 409 Conflict with message `"Lease reservation collision detected across replica nodes."`
* **Root Cause:** Split-brain mitigation triggered when two storage daemons both attempt to claim the leader lease during a transient network partition.
* **Remediation Steps:**
  1. Verify the current leaseholder using the CLI:
     ```bash
     nebulactl cluster leases inspect --zone us-east-2a --timeout 5s
     ```
  2. If two active leaders exist, execute a forced fence on the zombie node:
     ```bash
     nebulactl node fence --node-id node-sec-8841 --drain-inflight=true
     ```
  3. Restart the storage daemon on the fenced node:
     ```bash
     systemctl restart nebulastore-daemon.service
     ```
  4. Ensure quorum synchronization stabilizes:
     ```bash
     nebulactl health check --cluster-id cl-prod-east
     ```

### ERR_METADATA_OOM_137: Daemon Process Killed by Out-Of-Memory
* **Severity:** Sev-1
* **Symptom:** Kernel `dmesg` reports `Out of memory: Killed process 4192 (nebulamem-svc) total-vm:67108864kB, anon-rss:62914560kB`.
* **Root Cause:** Memory leak in vector metadata cache index compaction when processing over 50,000 upserts/sec.
* **Remediation:**
  1. Increase container memory limit from 64Gi to 128Gi in `cluster-spec.yaml`:
     ```yaml
     resources:
       limits:
         memory: "128Gi"
     ```
  2. Apply the dynamic compaction throttle flag:
     ```bash
     nebulactl config set --global cache.compaction.max_concurrency=4
     ```

## 2. Network & Latency Errors

### ERR_NETWORK_EGRESS_504: Inter-Region Transit Timeout
* **Severity:** Sev-3
* **Condition:** Occurs when cross-region replication latency between `us-east-1` and `eu-west-1` exceeds 850ms for more than 3 consecutive lease intervals.
* **Action:** Failover replication traffic to backup transit provider via:
  ```bash
  nebulactl network route failover --from us-east-1 --to eu-west-1 --provider backhaul-transit-b
  ```

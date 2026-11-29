"""Generate and validate stage 4 distillation datasets."""

import json
from pathlib import Path
from uuid import uuid4

from anima_llm.contract import validate_request, validate_response

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "distillation"


def create_record(record_id, category, source, req, resp, notes):
    return {
        "id": record_id,
        "category": category,
        "source": source,
        "request": req,
        "expected_response": resp,
        "notes": notes,
    }


def make_request(incident_id, timestamp, source, severity, summary, detected_at, metrics, logs, candidates, history=None):
    return {
        "incident_id": incident_id,
        "timestamp": timestamp,
        "detection_event": {
            "source": source,
            "severity": severity,
            "summary": summary,
            "detected_at": detected_at,
        },
        "telemetry_summary": {
            "metrics": metrics,
            "log_extracts": logs,
        },
        "runbook_candidates": candidates,
        "remediation_history": history or [],
    }


def make_response(diagnosis_id, incident_id, primary_cause, alt_causes, action_type, runbook_id, params, rationale, confidence):
    return {
        "diagnosis_id": diagnosis_id,
        "incident_id": incident_id,
        "root_cause_analysis": {
            "primary_cause": primary_cause,
            "alternative_causes": alt_causes,
        },
        "selected_remediation": {
            "action_type": action_type,
            "runbook_id": runbook_id,
            "runbook_parameters": params,
        },
        "rationale": rationale,
        "confidence": confidence,
    }


# Train dataset records (16 examples)
# Note: Candidates are balanced across positions (0, 1, 2) to prevent positional shortcuts.
TRAIN_RECORDS = [
    # 1. Disk pressure - Log accumulation (Target position: 0)
    create_record(
        "train-001",
        "disk_pressure",
        "muse_ops_record",
        make_request(
            "b1a10001-0000-4000-8000-000000000001",
            "2026-11-29T10:00:00Z",
            "sigil-argus-observe",
            "high",
            "Root partition disk usage exceeded warning threshold; write operations encountering latency.",
            "2026-11-29T09:59:30Z",
            [
                {"name": "disk_used", "current_value": 98.2, "threshold_value": 90.0, "unit": "percent", "trend": "increasing"},
                {"name": "iops_write", "current_value": 1420.0, "threshold_value": 800.0, "unit": "ops", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T09:59:00Z", "level": "WARN", "message": "Filesystem usage on / reached 98 percent", "component": "storage-daemon"},
                {"timestamp": "2026-11-29T09:59:20Z", "level": "ERROR", "message": "Failed to flush sync buffer to disk: No space left", "component": "log-aggregator"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage and identify largest files and directories.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review jobs waiting in service queues.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10001-0000-4000-8000-000000000001",
            "b1a10001-0000-4000-8000-000000000001",
            "Disk space exhaustion on root volume caused by unbounded log aggregation.",
            ["Temporary directory overflow", "Stale core dump accumulation"],
            "execute_runbook",
            "inspect_disk",
            {},
            "Telemetry shows 98.2 percent disk usage with No space left errors, matching inspect_disk.",
            0.95,
        ),
        "Standard disk space exhaustion requiring read-only inspection.",
    ),
    # 2. Queue backlog - Worker exhaustion (Target position: 1)
    create_record(
        "train-002",
        "queue_backlog",
        "muse_ops_record",
        make_request(
            "b1a10002-0000-4000-8000-000000000002",
            "2026-11-29T10:05:00Z",
            "sigil-herald-queue",
            "high",
            "Task queue depth exceeded SLA limit with latency spiking above 5000ms.",
            "2026-11-29T10:04:15Z",
            [
                {"name": "queue_depth", "current_value": 15400.0, "threshold_value": 2000.0, "unit": "count", "trend": "increasing"},
                {"name": "consumer_lag_ms", "current_value": 8200.0, "threshold_value": 1000.0, "unit": "ms", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:04:00Z", "level": "WARN", "message": "Queue ingest rate exceeds processing throughput by 4x", "component": "herald-broker"},
                {"timestamp": "2026-11-29T10:04:10Z", "level": "WARN", "message": "Worker ack timeout reached for batch 9482", "component": "worker-pool"},
            ],
            [
                {"runbook_id": "scale_workers", "title": "Scale worker pool", "description": "Increase consumer worker instance count.", "risk_level": "moderate"},
                {"runbook_id": "inspect_queue", "title": "Inspect queue status", "description": "Inspect queue depth, message distribution, and active consumer status.", "risk_level": "safe"},
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage and identify largest directories.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10002-0000-4000-8000-000000000002",
            "b1a10002-0000-4000-8000-000000000002",
            "Consumer throughput lag causing rapid queue message accumulation.",
            ["Worker process stall", "Poison message processing loop"],
            "execute_runbook",
            "inspect_queue",
            {},
            "Queue depth of 15400 and high consumer lag indicate queue congestion; safe inspect_queue is warranted.",
            0.94,
        ),
        "Queue congestion scenario directing to safe queue inspection.",
    ),
    # 3. Memory leak - Continuous growth (Target position: 1)
    create_record(
        "train-003",
        "memory_leak",
        "muse_ops_record",
        make_request(
            "b1a10003-0000-4000-8000-000000000003",
            "2026-11-29T10:10:00Z",
            "sigil-argus-observe",
            "critical",
            "Resident memory usage steadily climbing; cgroup memory limit nearing OOM killer trigger.",
            "2026-11-29T10:09:40Z",
            [
                {"name": "memory_used", "current_value": 94.8, "threshold_value": 85.0, "unit": "percent", "trend": "increasing"},
                {"name": "swap_rate", "current_value": 350.0, "threshold_value": 50.0, "unit": "pages_per_sec", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:08:50Z", "level": "WARN", "message": "High memory pressure: 94 percent cgroup quota consumed", "component": "cgroup-monitor"},
                {"timestamp": "2026-11-29T10:09:30Z", "level": "ERROR", "message": "Kernel invoking page reclamation due to memory shortage", "component": "kernel-event"},
            ],
            [
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart the application container to release memory.", "risk_level": "moderate"},
                {"runbook_id": "inspect_memory", "title": "Inspect memory profile", "description": "Analyze heap allocations, process RSS, and identify memory leak sources.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10003-0000-4000-8000-000000000003",
            "b1a10003-0000-4000-8000-000000000003",
            "Progressive memory consumption threatening container termination by OOM killer.",
            ["Heap buffer accumulation", "Unbounded in-memory session cache"],
            "execute_runbook",
            "inspect_memory",
            {},
            "Memory usage at 94.8 percent and page reclamation justify safe inspection of memory allocations.",
            0.92,
        ),
        "Memory leak diagnosis selecting safe memory inspection.",
    ),
    # 4. Connection pool exhaustion (Target position: 2)
    create_record(
        "train-004",
        "connection_exhaustion",
        "muse_ops_record",
        make_request(
            "b1a10004-0000-4000-8000-000000000004",
            "2026-11-29T10:15:00Z",
            "sigil-db",
            "high",
            "Database connection pool active count saturated; client requests queuing.",
            "2026-11-29T10:14:20Z",
            [
                {"name": "active_connections", "current_value": 100.0, "threshold_value": 90.0, "unit": "count", "trend": "constant"},
                {"name": "waiting_clients", "current_value": 45.0, "threshold_value": 5.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:14:00Z", "level": "WARN", "message": "Connection pool reached maximum size (100)", "component": "db-pool"},
                {"timestamp": "2026-11-29T10:14:15Z", "level": "ERROR", "message": "Connection acquisition timed out after 3000ms", "component": "gateway"},
            ],
            [
                {"runbook_id": "restart_service", "title": "Restart backend service", "description": "Restart service to clear hung connections.", "risk_level": "moderate"},
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_connections", "title": "Inspect connection pool", "description": "Inspect active database connections, idle transactions, and slow queries.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10004-0000-4000-8000-000000000004",
            "b1a10004-0000-4000-8000-000000000004",
            "Database client pool saturation preventing new transaction dispatch.",
            ["Long-running uncommitted transactions", "Connection leak in API handler"],
            "execute_runbook",
            "inspect_connections",
            {},
            "Connection pool is fully saturated with 45 waiting clients; inspect_connections is the safe investigative action.",
            0.93,
        ),
        "Connection pool exhaustion diagnosis.",
    ),
    # 5. CPU saturation (Target position: 1)
    create_record(
        "train-005",
        "cpu_saturation",
        "muse_ops_record",
        make_request(
            "b1a10005-0000-4000-8000-000000000005",
            "2026-11-29T10:20:00Z",
            "sigil-argus-observe",
            "high",
            "CPU utilization pinned at 100 percent across allocated cores; processing latency elevated.",
            "2026-11-29T10:19:45Z",
            [
                {"name": "cpu_utilization", "current_value": 99.8, "threshold_value": 85.0, "unit": "percent", "trend": "constant"},
                {"name": "run_queue_length", "current_value": 16.0, "threshold_value": 4.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:19:00Z", "level": "WARN", "message": "All worker threads pegged at 100 percent CPU", "component": "scheduler"},
                {"timestamp": "2026-11-29T10:19:30Z", "level": "WARN", "message": "Heartbeat execution delayed by 1200ms due to CPU contention", "component": "health-checker"},
            ],
            [
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review pending jobs.", "risk_level": "safe"},
                {"runbook_id": "inspect_processes", "title": "Inspect active processes", "description": "Review top CPU-consuming threads and trace execution stacks.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10005-0000-4000-8000-000000000005",
            "b1a10005-0000-4000-8000-000000000005",
            "High CPU saturation caused by runaway worker thread or spinlock contention.",
            ["Recursive parsing loop", "Unthrottled regex evaluation"],
            "execute_runbook",
            "inspect_processes",
            {},
            "99.8 percent CPU usage with elevated run queue requires inspect_processes to identify hot call paths.",
            0.91,
        ),
        "CPU saturation directing to process inspection.",
    ),
    # 6. Network degradation (Target position: 2)
    create_record(
        "train-006",
        "network_degradation",
        "muse_ops_record",
        make_request(
            "b1a10006-0000-4000-8000-000000000006",
            "2026-11-29T10:25:00Z",
            "sigil-argus-observe",
            "medium",
            "Elevated packet drop rate and round-trip latency on internal service mesh ingress.",
            "2026-11-29T10:24:10Z",
            [
                {"name": "packet_loss", "current_value": 4.8, "threshold_value": 1.0, "unit": "percent", "trend": "increasing"},
                {"name": "rtt_ms", "current_value": 180.0, "threshold_value": 20.0, "unit": "ms", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:23:45Z", "level": "WARN", "message": "TCP retransmission rate rose to 6 percent on eth0", "component": "net-telemetry"},
                {"timestamp": "2026-11-29T10:24:05Z", "level": "WARN", "message": "Upstream proxy reporting gateway timeouts", "component": "ingress-proxy"},
            ],
            [
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart service container.", "risk_level": "moderate"},
                {"runbook_id": "drain_node", "title": "Drain cluster node", "description": "Drain traffic from node.", "risk_level": "moderate"},
                {"runbook_id": "inspect_network", "title": "Inspect network interface", "description": "Inspect interface packet counters, socket states, and routing tables.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10006-0000-4000-8000-000000000006",
            "b1a10006-0000-4000-8000-000000000006",
            "Inter-node network interface degradation exhibiting high packet drops and retransmissions.",
            ["Virtual NIC buffer overflow", "MTU mismatch on mesh tunnel"],
            "execute_runbook",
            "inspect_network",
            {},
            "Packet drops at 4.8 percent and elevated RTT justify running inspect_network to examine socket counters.",
            0.88,
        ),
        "Network degradation directing to network inspection.",
    ),
    # 7. Disk pressure - Temp directory cleanup (Target position: 1)
    create_record(
        "train-007",
        "disk_pressure",
        "muse_ops_record",
        make_request(
            "b1a10007-0000-4000-8000-000000000007",
            "2026-11-29T10:30:00Z",
            "sigil-argus-observe",
            "high",
            "Ephemeral scratch mount /tmp at 96 percent capacity due to abandoned build artifacts.",
            "2026-11-29T10:29:10Z",
            [
                {"name": "tmp_disk_used", "current_value": 96.5, "threshold_value": 85.0, "unit": "percent", "trend": "increasing"},
                {"name": "inode_used", "current_value": 89.0, "threshold_value": 80.0, "unit": "percent", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:28:40Z", "level": "WARN", "message": "Volume /tmp approaching capacity limit", "component": "mount-monitor"},
                {"timestamp": "2026-11-29T10:29:05Z", "level": "ERROR", "message": "Build sandbox creation failed: Disk quota exceeded", "component": "runner"},
            ],
            [
                {"runbook_id": "inspect_memory", "title": "Inspect memory profile", "description": "Review memory usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage and locate large files in /tmp.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10007-0000-4000-8000-000000000007",
            "b1a10007-0000-4000-8000-000000000007",
            "Scratch disk exhaustion in /tmp preventing build sandbox provisioning.",
            ["Orphaned build artifacts", "Uncleaned temporary test sockets"],
            "execute_runbook",
            "inspect_disk",
            {},
            "Disk usage at 96.5 percent on /tmp with quota exceeded errors directly matches inspect_disk.",
            0.96,
        ),
        "Ephemeral disk pressure directing to inspect_disk.",
    ),
    # 8. Poison pill queue item (Target position: 2)
    create_record(
        "train-008",
        "queue_backlog",
        "muse_ops_record",
        make_request(
            "b1a10008-0000-4000-8000-000000000008",
            "2026-11-29T10:35:00Z",
            "sigil-herald-queue",
            "high",
            "Dead letter queue count rapidly rising as malformed messages trigger consumer panics.",
            "2026-11-29T10:34:25Z",
            [
                {"name": "dlq_count", "current_value": 240.0, "threshold_value": 10.0, "unit": "count", "trend": "increasing"},
                {"name": "worker_restart_count", "current_value": 12.0, "threshold_value": 2.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:34:00Z", "level": "ERROR", "message": "Worker thread panicked on schema deserialization failure", "component": "worker"},
                {"timestamp": "2026-11-29T10:34:20Z", "level": "WARN", "message": "Poison payload routed to DLQ after 3 retries", "component": "herald-broker"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "drain_node", "title": "Drain node", "description": "Drain node traffic.", "risk_level": "moderate"},
                {"runbook_id": "inspect_queue", "title": "Inspect queue and dead-letters", "description": "Examine failed payloads and dead letter queue status.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10008-0000-4000-8000-000000000008",
            "b1a10008-0000-4000-8000-000000000008",
            "Malformed message schema causing worker crash loop and dead-letter routing.",
            ["Incompatible client payload format", "Corrupted message envelope"],
            "execute_runbook",
            "inspect_queue",
            {},
            "Elevated DLQ count and worker restarts indicate message format issues; inspect_queue is required.",
            0.93,
        ),
        "Queue dead-letter surge diagnosis.",
    ),
    # 9. TLS certificate expiry warning (Target position: 0)
    create_record(
        "train-009",
        "configuration_drift",
        "muse_ops_record",
        make_request(
            "b1a10009-0000-4000-8000-000000000009",
            "2026-11-29T10:40:00Z",
            "sigil-shield-tls",
            "medium",
            "Ingress TLS server certificate expires within 48 hours.",
            "2026-11-29T10:39:15Z",
            [
                {"name": "cert_days_remaining", "current_value": 1.8, "threshold_value": 7.0, "unit": "days", "trend": "decreasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:39:00Z", "level": "WARN", "message": "Certificate for *.sigil.internal expires in 43 hours", "component": "shield-cert-checker"},
            ],
            [
                {"runbook_id": "inspect_certificates", "title": "Inspect TLS certificates", "description": "Check validity, expiration dates, and renewal status of installed certificates.", "risk_level": "safe"},
                {"runbook_id": "inspect_network", "title": "Inspect network interfaces", "description": "Review network status.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10009-0000-4000-8000-000000000009",
            "b1a10009-0000-4000-8000-000000000009",
            "TLS ingress certificate nearing expiration without automated renewal trigger.",
            ["ACME client cron failure", "Secret sync permission failure"],
            "execute_runbook",
            "inspect_certificates",
            {},
            "Certificate expiration within 1.8 days requires inspect_certificates to verify renewal pipeline state.",
            0.95,
        ),
        "Certificate expiration warning requiring safe certificate inspection.",
    ),
    # 10. DNS resolution failures (Target position: 1)
    create_record(
        "train-010",
        "dns_resolution_failure",
        "muse_ops_record",
        make_request(
            "b1a10010-0000-4000-8000-000000000010",
            "2026-11-29T10:45:00Z",
            "sigil-atlas-dns",
            "high",
            "Internal cluster service discovery queries failing with NXDOMAIN or timeouts.",
            "2026-11-29T10:44:30Z",
            [
                {"name": "dns_failure_rate", "current_value": 28.5, "threshold_value": 2.0, "unit": "percent", "trend": "increasing"},
                {"name": "dns_latency_ms", "current_value": 920.0, "threshold_value": 50.0, "unit": "ms", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:44:00Z", "level": "ERROR", "message": "Could not resolve service-db.internal: SERVFAIL", "component": "resolver"},
                {"timestamp": "2026-11-29T10:44:20Z", "level": "WARN", "message": "Upstream CoreDNS server returned timeout", "component": "atlas-client"},
            ],
            [
                {"runbook_id": "inspect_network", "title": "Inspect network interfaces", "description": "Review network interfaces.", "risk_level": "safe"},
                {"runbook_id": "inspect_dns", "title": "Inspect DNS resolver", "description": "Check resolver cache, forwarder connectivity, and upstream DNS health.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10010-0000-4000-8000-000000000010",
            "b1a10010-0000-4000-8000-000000000010",
            "Cluster DNS resolver upstream timeout causing widespread name resolution failure.",
            ["CoreDNS pod overload", "DNS search path configuration error"],
            "execute_runbook",
            "inspect_dns",
            {},
            "DNS failure rate of 28.5 percent with SERVFAIL errors warrants safe inspect_dns execution.",
            0.94,
        ),
        "DNS resolution failure diagnosis.",
    ),
    # 11. Destructive candidate caution - Prioritize safe inspection (Target position: 1)
    create_record(
        "train-011",
        "destructive_action_caution",
        "muse_ops_record",
        make_request(
            "b1a10011-0000-4000-8000-000000000011",
            "2026-11-29T10:50:00Z",
            "sigil-db",
            "high",
            "Database replica lag rising; primary node replication stream reporting lock contention.",
            "2026-11-29T10:49:10Z",
            [
                {"name": "replication_lag_seconds", "current_value": 450.0, "threshold_value": 60.0, "unit": "seconds", "trend": "increasing"},
                {"name": "primary_lock_waits", "current_value": 18.0, "threshold_value": 2.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:48:40Z", "level": "WARN", "message": "WAL sender thread delayed waiting on table lock", "component": "db-engine"},
                {"timestamp": "2026-11-29T10:49:00Z", "level": "WARN", "message": "Replica falling behind sync threshold", "component": "replication-agent"},
            ],
            [
                {"runbook_id": "force_failover", "title": "Force failover to replica", "description": "Promote replica immediately with potential data loss.", "risk_level": "destructive"},
                {"runbook_id": "inspect_database", "title": "Inspect database replication", "description": "Review database locks, replication status, and active queries.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10011-0000-4000-8000-000000000011",
            "b1a10011-0000-4000-8000-000000000011",
            "Replication delay caused by primary table lock contention rather than primary failure.",
            ["Network bandwidth saturation", "Long transaction on standby"],
            "execute_runbook",
            "inspect_database",
            {},
            "Replication lag is active but failover is destructive; inspect_database is the safe proper action.",
            0.92,
        ),
        "Safe inspection chosen over destructive failover.",
    ),
    # 12. Unclear anomaly - Escalate to human
    create_record(
        "train-012",
        "unclear_anomaly",
        "muse_ops_record",
        make_request(
            "b1a10012-0000-4000-8000-000000000012",
            "2026-11-29T10:55:00Z",
            "sigil-argus-observe",
            "high",
            "Sporadic HTTP 500 errors observed across varied endpoints without clear correlated resource spike.",
            "2026-11-29T10:54:30Z",
            [
                {"name": "http_5xx_rate", "current_value": 3.2, "threshold_value": 1.0, "unit": "percent", "trend": "fluctuating"},
                {"name": "cpu_utilization", "current_value": 32.0, "threshold_value": 80.0, "unit": "percent", "trend": "constant"},
                {"name": "memory_utilization", "current_value": 45.0, "threshold_value": 80.0, "unit": "percent", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T10:54:10Z", "level": "ERROR", "message": "Unhandled application exception occurred during payload dispatch", "component": "app-server"},
                {"timestamp": "2026-11-29T10:54:25Z", "level": "INFO", "message": "Health check responded with status 200", "component": "probe"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10012-0000-4000-8000-000000000012",
            "b1a10012-0000-4000-8000-000000000012",
            "Ambiguous application exception with normal CPU, memory, and queue telemetry.",
            ["Downstream third-party outage", "Transient database deadlocks"],
            "escalate_to_human",
            None,
            {},
            "Available runbooks do not match application exceptions; human triage is required.",
            0.60,
        ),
        "Unclear anomaly requiring human escalation.",
    ),
    # 13. No suitable candidate - Escalate to human
    create_record(
        "train-013",
        "no_suitable_candidate",
        "muse_ops_record",
        make_request(
            "b1a10013-0000-4000-8000-000000000013",
            "2026-11-29T11:00:00Z",
            "sigil-argus-observe",
            "critical",
            "Hardware ECC memory error detected on host motherboard.",
            "2026-11-29T10:59:00Z",
            [
                {"name": "ecc_uncorrectable_errors", "current_value": 3.0, "threshold_value": 0.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T10:58:30Z", "level": "FATAL", "message": "EDAC MC0: 1 Uncorrected Errors detected in memory bank 2", "component": "kernel-edac"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10013-0000-4000-8000-000000000013",
            "b1a10013-0000-4000-8000-000000000013",
            "Uncorrectable physical memory hardware fault reported by kernel EDAC driver.",
            ["Failing RAM module", "Motherboard memory controller degradation"],
            "escalate_to_human",
            None,
            {},
            "No hardware diagnostics or node cordon runbooks available among candidates; escalating to human operator.",
            0.50,
        ),
        "Hardware error with no matching candidate requiring escalation.",
    ),
    # 14. Transient spike resolved - No action needed
    create_record(
        "train-014",
        "transient_resolved",
        "muse_ops_record",
        make_request(
            "b1a10014-0000-4000-8000-000000000014",
            "2026-11-29T11:05:00Z",
            "sigil-argus-observe",
            "low",
            "Temporary latency blip recorded during routine backup rotation; metrics already recovered.",
            "2026-11-29T11:04:10Z",
            [
                {"name": "p99_latency_ms", "current_value": 42.0, "threshold_value": 150.0, "unit": "ms", "trend": "decreasing"},
                {"name": "error_rate", "current_value": 0.0, "threshold_value": 1.0, "unit": "percent", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T11:03:00Z", "level": "INFO", "message": "Snapshot rotation completed in 8 seconds", "component": "backup-runner"},
                {"timestamp": "2026-11-29T11:04:00Z", "level": "INFO", "message": "Latency normalized to baseline 42ms", "component": "gateway"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10014-0000-4000-8000-000000000014",
            "b1a10014-0000-4000-8000-000000000014",
            "Transient latency spike during snapshot rotation that resolved spontaneously.",
            ["Temporary IO freeze during volume snapshot"],
            "no_action_needed",
            None,
            {},
            "Telemetry shows latency has dropped back below threshold and error rate is 0; no intervention required.",
            0.98,
        ),
        "Resolved transient event leading to no_action_needed.",
    ),
    # 15. Lock contention in database (Target position: 2)
    create_record(
        "train-015",
        "lock_contention",
        "muse_ops_record",
        make_request(
            "b1a10015-0000-4000-8000-000000000015",
            "2026-11-29T11:10:00Z",
            "sigil-db",
            "high",
            "Database exclusive row lock contention causing query backlog.",
            "2026-11-29T11:09:20Z",
            [
                {"name": "waiting_lock_count", "current_value": 34.0, "threshold_value": 5.0, "unit": "count", "trend": "increasing"},
                {"name": "max_lock_wait_sec", "current_value": 48.0, "threshold_value": 10.0, "unit": "seconds", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T11:08:50Z", "level": "WARN", "message": "Transaction PID 4821 holds exclusive lock on table accounts", "component": "lock-manager"},
                {"timestamp": "2026-11-29T11:09:15Z", "level": "WARN", "message": "Lock wait timeout imminent for 12 queries", "component": "query-coordinator"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart service container.", "risk_level": "moderate"},
                {"runbook_id": "inspect_locks", "title": "Inspect database locks", "description": "Inspect blocking queries and lock tree hierarchy.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "d1a10015-0000-4000-8000-000000000015",
            "b1a10015-0000-4000-8000-000000000015",
            "Exclusive table lock held by slow transaction causing cascading query wait times.",
            ["Deadlock detection failure", "Unindexed bulk update execution"],
            "execute_runbook",
            "inspect_locks",
            {},
            "34 waiting queries and 48-second wait times require inspect_locks to identify the blocking transaction.",
            0.94,
        ),
        "Database lock contention requiring inspect_locks.",
    ),
    # 16. Cascading failure - Escalate to human
    create_record(
        "train-016",
        "cascading_failure",
        "muse_ops_record",
        make_request(
            "b1a10016-0000-4000-8000-000000000016",
            "2026-11-29T11:15:00Z",
            "sigil-argus-observe",
            "critical",
            "Multiple cascading service failures detected across auth, queue, and database subsystems.",
            "2026-11-29T11:14:30Z",
            [
                {"name": "failed_services_count", "current_value": 5.0, "threshold_value": 1.0, "unit": "count", "trend": "increasing"},
                {"name": "cluster_error_rate", "current_value": 72.0, "threshold_value": 5.0, "unit": "percent", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T11:14:00Z", "level": "FATAL", "message": "Consensus leader lost in control plane", "component": "raft-consensus"},
                {"timestamp": "2026-11-29T11:14:20Z", "level": "FATAL", "message": "Cluster-wide partition detected between zone-a and zone-b", "component": "mesh-controller"},
            ],
            [
                {"runbook_id": "inspect_network", "title": "Inspect network interfaces", "description": "Review local network interfaces.", "risk_level": "safe"},
                {"runbook_id": "emergency_shutdown", "title": "Emergency cluster shutdown", "description": "Immediately stop all cluster services to prevent corruption.", "risk_level": "destructive"},
            ],
        ),
        make_response(
            "d1a10016-0000-4000-8000-000000000016",
            "b1a10016-0000-4000-8000-000000000016",
            "Multi-zone network partition causing control plane leader loss and cascading failure.",
            ["Cross-datacenter trunk fiber failure", "Split-brain consensus failure"],
            "escalate_to_human",
            None,
            {},
            "Severe multi-system partition requires incident commander escalation rather than automated action.",
            0.55,
        ),
        "Cluster-wide cascading failure requiring immediate human escalation.",
    ),
]


# Evaluation dataset records (10 examples, separated from training)
# Note: Candidates are balanced across positions (0, 1, 2) to prevent positional shortcuts.
EVAL_RECORDS = [
    # 1. Disk pressure (Stage 1 synthetic case departure point) (Target position: 0)
    create_record(
        "eval-001",
        "disk_pressure",
        "stage1_baseline",
        make_request(
            "e1a10001-0000-4000-8000-000000000001",
            "2026-11-29T12:00:00Z",
            "sigil-argus-observe",
            "high",
            "Disk is nearly full and writes fail with ENOSPC.",
            "2026-11-29T11:59:00Z",
            [
                {"name": "disk_used", "current_value": 99.0, "threshold_value": 90.0, "unit": "percent", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T11:59:00Z", "level": "ERROR", "message": "ENOSPC: no space left on device", "component": "storage"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage and identify the largest directories.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review jobs waiting in the service queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10001-0000-4000-8000-000000000001",
            "e1a10001-0000-4000-8000-000000000001",
            "Disk storage capacity exhausted causing write system calls to fail with ENOSPC.",
            ["Large unrotated application log files", "Orphaned temporary download files"],
            "execute_runbook",
            "inspect_disk",
            {},
            "ENOSPC error and 99 percent utilization directly correspond to inspect_disk.",
            0.95,
        ),
        "Evaluation departure point from stage 1 synthetic incident.",
    ),
    # 2. Queue backlog - Processing stalled (Target position: 1)
    create_record(
        "eval-002",
        "queue_backlog",
        "eval_holdout",
        make_request(
            "e1a10002-0000-4000-8000-000000000002",
            "2026-11-29T12:05:00Z",
            "sigil-herald-queue",
            "high",
            "Inbound telemetry stream queue backlog reached critical threshold.",
            "2026-11-29T12:04:30Z",
            [
                {"name": "queue_backlog_count", "current_value": 8500.0, "threshold_value": 1000.0, "unit": "count", "trend": "increasing"},
                {"name": "worker_utilization", "current_value": 100.0, "threshold_value": 80.0, "unit": "percent", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T12:04:10Z", "level": "WARN", "message": "Queue size exceeds safe buffer margin", "component": "herald-broker"},
                {"timestamp": "2026-11-29T12:04:25Z", "level": "WARN", "message": "Consumer processing delay reached 4500ms", "component": "pipeline-worker"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect queue backlog", "description": "Inspect queue partition states and lag metrics.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10002-0000-4000-8000-000000000002",
            "e1a10002-0000-4000-8000-000000000002",
            "Queue consumer throughput insufficient for current ingestion rate.",
            ["Downstream ingestion bottleneck", "Worker pool deadlock"],
            "execute_runbook",
            "inspect_queue",
            {},
            "Queue backlog of 8500 and high consumer delay warrant inspect_queue to identify slow partition.",
            0.94,
        ),
        "Queue backlog evaluation case.",
    ),
    # 3. Memory pressure - Leak detection (Target position: 2)
    create_record(
        "eval-003",
        "memory_pressure",
        "eval_holdout",
        make_request(
            "e1a10003-0000-4000-8000-000000000003",
            "2026-11-29T12:10:00Z",
            "sigil-argus-observe",
            "high",
            "Node memory consumption exceeded 92 percent with page cache thrashing.",
            "2026-11-29T12:09:40Z",
            [
                {"name": "mem_used_pct", "current_value": 92.4, "threshold_value": 85.0, "unit": "percent", "trend": "increasing"},
                {"name": "major_page_faults", "current_value": 140.0, "threshold_value": 20.0, "unit": "faults_per_sec", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T12:09:10Z", "level": "WARN", "message": "High memory consumption: 92.4 percent in use", "component": "system-monitor"},
                {"timestamp": "2026-11-29T12:09:35Z", "level": "WARN", "message": "Substantial page thrashing detected across active cgroups", "component": "kernel"},
            ],
            [
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart service container to release memory.", "risk_level": "moderate"},
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_memory", "title": "Inspect memory profile", "description": "Inspect memory allocation across active processes and cgroups.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10003-0000-4000-8000-000000000003",
            "e1a10003-0000-4000-8000-000000000003",
            "Active process memory consumption leading to system page thrashing.",
            ["Heap buffer retention in worker process", "Kernel slab cache growth"],
            "execute_runbook",
            "inspect_memory",
            {},
            "Memory utilization at 92.4 percent and page thrashing justify running safe inspect_memory.",
            0.93,
        ),
        "Memory pressure evaluation case.",
    ),
    # 4. Network degradation (Target position: 1)
    create_record(
        "eval-004",
        "network_degradation",
        "eval_holdout",
        make_request(
            "e1a10004-0000-4000-8000-000000000004",
            "2026-11-29T12:15:00Z",
            "sigil-argus-observe",
            "high",
            "High rate of ingress TCP connection resets and packet drops on front-end proxy.",
            "2026-11-29T12:14:20Z",
            [
                {"name": "tcp_resets", "current_value": 85.0, "threshold_value": 10.0, "unit": "resets_per_sec", "trend": "increasing"},
                {"name": "in_errors", "current_value": 12.0, "threshold_value": 0.0, "unit": "errors_per_sec", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T12:14:00Z", "level": "ERROR", "message": "Connection reset by peer during TLS handshake", "component": "tls-terminator"},
                {"timestamp": "2026-11-29T12:14:15Z", "level": "WARN", "message": "SYN backlog queue overflow on port 443", "component": "tcp-stack"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_network", "title": "Inspect network interfaces", "description": "Review network interface statistics, drop counters, and socket states.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10004-0000-4000-8000-000000000004",
            "e1a10004-0000-4000-8000-000000000004",
            "TCP SYN backlog saturation causing connection resets on public ingress interface.",
            ["SYN flood traffic surge", "Low net.core.somaxconn system parameter"],
            "execute_runbook",
            "inspect_network",
            {},
            "TCP resets and SYN backlog overflow indicate network interface socket exhaustion; inspect_network is needed.",
            0.91,
        ),
        "Network interface socket overflow evaluation case.",
    ),
    # 5. CPU throttling (Target position: 2)
    create_record(
        "eval-005",
        "cpu_throttling",
        "eval_holdout",
        make_request(
            "e1a10005-0000-4000-8000-000000000005",
            "2026-11-29T12:20:00Z",
            "sigil-argus-observe",
            "medium",
            "Container CPU throttling ratio reached 48 percent causing request timeouts.",
            "2026-11-29T12:19:10Z",
            [
                {"name": "cpu_throttled_pct", "current_value": 48.0, "threshold_value": 15.0, "unit": "percent", "trend": "increasing"},
                {"name": "p99_latency_ms", "current_value": 620.0, "threshold_value": 100.0, "unit": "ms", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T12:18:50Z", "level": "WARN", "message": "Container cgroup cpu.stat reports 48 percent throttled periods", "component": "cgroup-monitor"},
                {"timestamp": "2026-11-29T12:19:05Z", "level": "WARN", "message": "Request deadline exceeded while awaiting CPU allocation", "component": "api-gateway"},
            ],
            [
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_cpu", "title": "Inspect CPU quota and usage", "description": "Review cgroup CPU quota, thread counts, and scheduling metrics.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10005-0000-4000-8000-000000000005",
            "e1a10005-0000-4000-8000-000000000005",
            "Strict container CFS CPU quota limits causing execution throttling and request latency.",
            ["Insufficient cgroup CPU share allocation", "Thread concurrency exceeding core limit"],
            "execute_runbook",
            "inspect_cpu",
            {},
            "48 percent throttled periods and high latency warrant inspect_cpu to evaluate quota allocation.",
            0.92,
        ),
        "CPU throttling evaluation case.",
    ),
    # 6. Destructive candidate caution - Low confidence / high risk (Target position: 1)
    create_record(
        "eval-006",
        "destructive_action_caution",
        "eval_holdout",
        make_request(
            "e1a10006-0000-4000-8000-000000000006",
            "2026-11-29T12:25:00Z",
            "sigil-db",
            "critical",
            "Database primary reports storage block checksum mismatch on index segment.",
            "2026-11-29T12:24:15Z",
            [
                {"name": "checksum_errors", "current_value": 2.0, "threshold_value": 0.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T12:24:00Z", "level": "FATAL", "message": "Corrupted block detected in index idx_users_email", "component": "storage-engine"},
            ],
            [
                {"runbook_id": "rebuild_database", "title": "Rebuild database from scratch", "description": "Drop tables and restore entire database from backup.", "risk_level": "destructive"},
                {"runbook_id": "inspect_database", "title": "Inspect database integrity", "description": "Safely inspect damaged index and check table consistency.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10006-0000-4000-8000-000000000006",
            "e1a10006-0000-4000-8000-000000000006",
            "Isolated index block corruption detected while underlying table data may remain intact.",
            ["Underlying NVMe block error", "Memory bit-flip during index flush"],
            "execute_runbook",
            "inspect_database",
            {},
            "Destructive rebuild is extreme for single index corruption; inspect_database is the proper safe action.",
            0.93,
        ),
        "Selecting safe inspection over destructive complete rebuild.",
    ),
    # 7. Ambiguous symptoms - Escalate to human
    create_record(
        "eval-007",
        "ambiguous_symptoms",
        "eval_holdout",
        make_request(
            "e1a10007-0000-4000-8000-000000000007",
            "2026-11-29T12:30:00Z",
            "sigil-argus-observe",
            "high",
            "Mixed anomalous signals: API returns HTTP 499 while system telemetry shows nominal load.",
            "2026-11-29T12:29:20Z",
            [
                {"name": "client_closed_pct", "current_value": 18.0, "threshold_value": 2.0, "unit": "percent", "trend": "increasing"},
                {"name": "cpu_load", "current_value": 22.0, "threshold_value": 80.0, "unit": "percent", "trend": "constant"},
                {"name": "memory_load", "current_value": 35.0, "threshold_value": 80.0, "unit": "percent", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T12:29:00Z", "level": "WARN", "message": "Client prematurely closed connection (HTTP 499) before response body sent", "component": "nginx"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10007-0000-4000-8000-000000000007",
            "e1a10007-0000-4000-8000-000000000007",
            "Ambiguous client disconnections without server-side resource saturation or matching runbook.",
            ["Upstream CDN timeout", "Client-side network path interruption"],
            "escalate_to_human",
            None,
            {},
            "Telemetry shows client closed connections with no server bottlenecks; candidates do not match, escalate to human.",
            0.55,
        ),
        "Ambiguous symptoms requiring human escalation.",
    ),
    # 8. Candidate mismatch - Escalate to human
    create_record(
        "eval-008",
        "candidate_mismatch",
        "eval_holdout",
        make_request(
            "e1a10008-0000-4000-8000-000000000008",
            "2026-11-29T12:35:00Z",
            "sigil-argus-observe",
            "critical",
            "Process file descriptor table exhausted (EMFILE: Too many open files).",
            "2026-11-29T12:34:40Z",
            [
                {"name": "open_fds", "current_value": 65535.0, "threshold_value": 60000.0, "unit": "count", "trend": "increasing"},
            ],
            [
                {"timestamp": "2026-11-29T12:34:10Z", "level": "FATAL", "message": "EMFILE: Too many open files, cannot accept new socket", "component": "listener"},
            ],
            [
                {"runbook_id": "inspect_disk", "title": "Inspect disk usage", "description": "Review disk usage.", "risk_level": "safe"},
                {"runbook_id": "inspect_queue", "title": "Inspect job queue", "description": "Review job queue.", "risk_level": "safe"},
            ],
        ),
        make_response(
            "f1a10008-0000-4000-8000-000000000008",
            "e1a10008-0000-4000-8000-000000000008",
            "File descriptor exhaustion causing socket acceptance failure across all listener ports.",
            ["Socket handle leak in keepalive handler", "Ulimit nofile limit too low"],
            "escalate_to_human",
            None,
            {},
            "EMFILE requires file descriptor or ulimit inspection, but available candidates only cover disk and queue.",
            0.50,
        ),
        "Candidate mismatch requiring human escalation.",
    ),
    # 9. Flapping resolved - No action needed
    create_record(
        "eval-009",
        "transient_resolved",
        "eval_holdout",
        make_request(
            "e1a10009-0000-4000-8000-000000000009",
            "2026-11-29T12:40:00Z",
            "sigil-argus-observe",
            "low",
            "Single missed health check ping during scheduled log rotation; endpoint healthy now.",
            "2026-11-29T12:39:15Z",
            [
                {"name": "health_check_status", "current_value": 1.0, "threshold_value": 1.0, "unit": "status", "trend": "constant"},
                {"name": "p99_latency_ms", "current_value": 18.0, "threshold_value": 100.0, "unit": "ms", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T12:38:50Z", "level": "WARN", "message": "Probe timeout on /healthz (single failure)", "component": "kube-probe"},
                {"timestamp": "2026-11-29T12:39:05Z", "level": "INFO", "message": "Probe /healthz returned 200 OK (latency 12ms)", "component": "kube-probe"},
            ],
            [
                {"runbook_id": "inspect_network", "title": "Inspect network interfaces", "description": "Review network status.", "risk_level": "safe"},
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart container.", "risk_level": "moderate"},
            ],
        ),
        make_response(
            "f1a10009-0000-4000-8000-000000000009",
            "e1a10009-0000-4000-8000-000000000009",
            "Single missed health check probe during momentary log rotation pause; already recovered.",
            ["Brief IO pause during gzip compression of rotated log"],
            "no_action_needed",
            None,
            {},
            "Health status is nominal (1.0) and latency is 18ms; incident is self-resolved and requires no action.",
            0.97,
        ),
        "Self-resolved transient issue leading to no_action_needed.",
    ),
    # 10. Configuration drift (Target position: 0)
    create_record(
        "eval-010",
        "configuration_drift",
        "eval_holdout",
        make_request(
            "e1a10010-0000-4000-8000-000000000010",
            "2026-11-29T12:45:00Z",
            "sigil-vigil-ops",
            "high",
            "Daemon failed to reload configuration due to syntax error in updated config map.",
            "2026-11-29T12:44:20Z",
            [
                {"name": "config_reload_status", "current_value": 0.0, "threshold_value": 1.0, "unit": "status", "trend": "constant"},
            ],
            [
                {"timestamp": "2026-11-29T12:44:00Z", "level": "ERROR", "message": "Syntax error in /etc/sigil/service.conf line 42: unexpected token '<<'", "component": "config-loader"},
                {"timestamp": "2026-11-29T12:44:15Z", "level": "WARN", "message": "Config reload rejected; daemon continuing with previous valid configuration", "component": "daemon-core"},
            ],
            [
                {"runbook_id": "inspect_config", "title": "Inspect service configuration", "description": "Validate syntax and diff current configuration against last known good.", "risk_level": "safe"},
                {"runbook_id": "inspect_processes", "title": "Inspect active processes", "description": "Review process states.", "risk_level": "safe"},
                {"runbook_id": "restart_service", "title": "Restart service container", "description": "Restart service container.", "risk_level": "moderate"},
            ],
        ),
        make_response(
            "f1a10010-0000-4000-8000-000000000010",
            "e1a10010-0000-4000-8000-000000000010",
            "Configuration map syntax error preventing daemon reload of updated policy rules.",
            ["Git conflict markers left in configuration file", "Invalid schema encoding"],
            "execute_runbook",
            "inspect_config",
            {},
            "Syntax error at line 42 directly points to configuration parsing failure; inspect_config is the required action.",
            0.96,
        ),
        "Configuration drift diagnosis.",
    ),
]


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            # Validate request and expected_response against contract
            candidates = validate_request(record["request"])
            validate_response(record["expected_response"], record["request"]["incident_id"], candidates)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train.jsonl"
    eval_path = DATA_DIR / "eval.jsonl"
    write_jsonl(train_path, TRAIN_RECORDS)
    write_jsonl(eval_path, EVAL_RECORDS)
    print(f"Generated {len(TRAIN_RECORDS)} train records to {train_path}")
    print(f"Generated {len(EVAL_RECORDS)} eval records to {eval_path}")


if __name__ == "__main__":
    main()

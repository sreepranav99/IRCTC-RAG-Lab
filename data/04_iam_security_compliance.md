# NebulaCloud Identity, Access Management (IAM) & Compliance Standards

## 1. Predefined IAM Roles and Permissions

NebulaCloud utilizes role-based access control (RBAC) with fine-grained capability tokens.

| Role Identifier | Assigned Purpose | Granted Permissions | Forbidden Actions |
| :--- | :--- | :--- | :--- |
| `roles/nebula.storageAdmin` | Full administrative control of storage infrastructure | `nebula.buckets.*`, `nebula.objects.*`, `nebula.leases.override` | `nebula.billing.modify` |
| `roles/nebula.objectViewer` | Read-only access to bucket contents | `nebula.objects.get`, `nebula.objects.list` | `nebula.objects.put`, `nebula.objects.delete` |
| `roles/nebula.securityAuditor`| Read access to audit logs, compliance evidence, and IAM bindings | `nebula.auditLogs.read`, `nebula.iam.getPolicy` | Any write or bucket data access |
| `roles/nebula.finopsManager` | View and edit billing budgets, pricing tiers, and lifecycle rules | `nebula.billing.get`, `nebula.billing.update`, `nebula.lifecycle.set` | Direct object inspection or download |

## 2. Encryption and Key Management Architecture
* **Encryption at Rest:** All payloads written to NebulaStore are encrypted by default using **AES-256 in GCM mode** (Galois/Counter Mode) with 128-bit authentication tags.
* **Customer-Managed Encryption Keys (CMEK):** Keys must be rotated every 90 days. NebulaCloud interfaces with external HSMs via PKCS#11 over TLS 1.3.
* **Encryption in Transit:** Strict TLS 1.3 requirement with cipher suite `TLS_AES_256_GCM_SHA384`. Any connection attempt using TLS 1.1, TLS 1.0, or SSLv3 is instantly terminated at the edge proxy with TCP RST.

## 3. Regulatory Compliance & Data Retention
* **Certifications:** SOC 2 Type II, ISO/IEC 27001:2022, FedRAMP High Authorization, and HIPAA BAA compliance.
* **WORM Compliance (Object Lock):** Implements SEC Rule 17a-4(f) compliant Write Once, Read Many (WORM) storage. Once a retention lock is applied in `COMPLIANCE` mode, no user—including the root cluster administrator or billing owner—can delete the object until the retention epoch expires.
* **Default Audit Log Retention:** 365 days in hot storage, automatically transitioning to Cold Archive for a mandatory 7-year legal hold period.

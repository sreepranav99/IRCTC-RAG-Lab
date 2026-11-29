# NebulaCloud FinOps, Tiered Pricing & Resource Quotas

## 1. Storage Class Pricing Matrix

| Storage Tier | Min Storage Duration | Storage Cost ($/GB/month) | Read Request Cost ($/10k req) | Write Request Cost ($/10k req) | Retrieval Fee ($/GB) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hot Standard** | None | $0.0210 | $0.004 | $0.050 | $0.000 |
| **Cool Infrequent** | 30 days | $0.0125 | $0.010 | $0.065 | $0.010 |
| **Cold Archive** | 90 days | $0.0040 | $0.050 | $0.120 | $0.030 |
| **Glacier Deep** | 180 days | $0.0009 | $0.250 | $0.200 | $0.055 |

*Note: Early deletion penalty applies if objects in Cold Archive or Glacier Deep are deleted or modified before the minimum storage duration.*

## 2. Network Data Egress Fee Schedule

All inbound data ingress is 100% free across all regions and endpoints. Egress fees are billed monthly per account based on cumulative volume:

* **First 10 TB / month:** Free tier allowance ($0.00 / GB).
* **10 TB to 50 TB / month:** $0.085 per GB.
* **50 TB to 150 TB / month:** $0.065 per GB.
* **Over 150 TB / month:** $0.045 per GB (or customized committed-use discount contract).
* **Inter-Availability Zone (Cross-AZ) Traffic within same Region:** $0.010 per GB (bidirectional).

## 3. Account Quotas and Bursting Policies

* **Standard Account API Rate Limit:** 10,000 requests per second (RPS) per bucket.
* **Burst Capacity:** Automatically permits bursts up to 25,000 RPS for a maximum window of 180 seconds.
* **Maximum Object Size:** 5 TB (single object upload limited to 5 GB; larger objects require Multipart Upload API with chunk size between 5 MB and 500 MB).
* **Maximum Buckets Per Project:** 200 standard buckets (can be expanded to 1,000 upon submitting enterprise quota ticket `FQ-8810`).

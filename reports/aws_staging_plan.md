# OrderPulse — AWS Staging Readiness & Deployment Plan

> **Deployment Status:** **NOT DEPLOYED** — No AWS resources, IAM roles, databases, or billable infrastructure were provisioned. This document provides validated staging templates and cost estimates for explicit approval before deploying. Region assumed: **`ap-south-1` (Mumbai)** (closest to Indian food-delivery latency profile).

## 1. Reference Templates Prepared

- [ecs-task-definition.json](../deploy/aws/ecs-task-definition.json) — ECS Fargate task definition referencing Secrets Manager ARNs (zero inline credentials), `/v1/health/ready` healthcheck, `stopTimeout: 30s`, CloudWatch `awslogs`.
- [iam-least-privilege-policy.json](../deploy/aws/iam-least-privilege-policy.json) — Least-privilege IAM policy scoped exclusively to `orderpulse/staging/*` secrets, KMS Decrypt via Secrets Manager, `/ecs/orderpulse-staging:*` logs, and `OrderPulse/Staging` metrics.
- [cloudwatch-alarms.json](../deploy/aws/cloudwatch-alarms.json) — 6 staging alarms (`5xx`, `P95 > 3.5 s`, RDS CPU, RDS free storage `< 5 GiB`, ElastiCache memory, outbox backlog `> 25`).
- Existing Docker hardening: [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [deploy/docker-compose.staging.yml](../deploy/docker-compose.staging.yml), [deploy/.env.staging.example](../deploy/.env.staging.example).

## 2. Compute Comparison: EC2 vs ECS Fargate

| Dimension | Option A: ECS Fargate (Recommended for staging) | Option B: Single EC2 (`t4g.medium` + Docker Compose) |
| :--- | :--- | :--- |
| Operations overhead | Low — zero OS patching, native rolling deploys, ALB integration | Medium — host patching, systemd/Compose supervision |
| Isolation & scaling | Independent services (`api`, `outbox`, `worker`, `dashboard`, one-shot `migrate` task) | Single failure domain; vertical scaling only |
| Cost (staging, 24×7) | Higher (`~\$45–\$80/mo` compute alone if running 24×7) | **Lower (`~\$27/mo` ARM64 `t4g.medium`)** |
| Best fit | Production-like staging parity & HA testing | Ultra-low-budget capstone/demo staging (`\$30–\$40/mo` total) |

*(Note: Fargate services can scale to `0` tasks outside review hours via EventBridge Scheduler to cut staging compute costs by `~65%`.)*

## 3. Data & Messaging Options

| Layer | Managed Option (Recommended Staging) | Budget Self-Hosted Option |
| :--- | :--- | :--- |
| **PostgreSQL 17** | **RDS `db.t4g.micro`** (`20 GiB` gp3, single-AZ staging, automated 7-day backups + PITR, private subnet only) | PostgreSQL 17 container on EC2 EBS volume + nightly `pg_dump -Fc` to S3 (`SSE-KMS`) |
| **Redis 7** | **ElastiCache `cache.t4g.micro`** (Redis 7 OSS, TLS in-transit + AUTH token, private subnet) | Redis 7 container on private Docker network with AOF persistence |

## 4. Security, Secrets, HTTPS & Networking

- **VPC topology:** Public subnets hold ONLY the ALB (or Caddy/Nginx reverse proxy on EC2); ECS tasks, RDS, and ElastiCache live in private subnets with security-group least privilege (`api -> rds:5432`, `api/outbox/worker -> redis:6379`). Zero public DB/Redis exposure.
- **Secrets Manager:** Store `DATABASE_URL`, `REDIS_URL`, `API_AUTH_TOKEN` (32+ random bytes, never `orderpulse-local-dev-token` — blocked when `APP_ENV=production`), and optional LLM provider key under `orderpulse/staging/*` encrypted with a dedicated customer-managed KMS key.
- **IAM least-privilege:** Separate **execution role** (pull ECR + inject secrets + write logs) from **task role** (read scoped secrets/emit metrics). Never attach `AdministratorAccess`.
- **HTTPS:** ACM TLS certificate on Application Load Balancer redirecting HTTP `80 → 443`, TLS 1.2/1.3 policy (`ELBSecurityPolicy-TLS13-1-2-2021-06`). Set `TRUSTED_API_BASE=https://<staging-domain>`.
- **Notifications:** Keep `NOTIFICATION_ADAPTER=local_recording` in staging so zero real customer SMS/emails are ever sent.

## 5. Observability, Health Checks, Migrations, Backups & Rollback

- **Logging & monitoring:** JSON structured logs (already PII-masked via `mask_pii()`!) streamed to `/ecs/orderpulse-staging` (`30`-day retention). Scrape `/metrics` via ADOT/AMP or publish key gauges (`OutboxPendingCount`, `DlqCount`) to `OrderPulse/Staging`.
- **Health & readiness probes:**
  - ALB target group health check: `GET /v1/health/ready` (`200` on DB healthy — `200 degraded` if optional Redis temporarily drops; `503` on required DB failure).
  - Container liveness / restart: `GET /v1/health/live`.
- **Automated migrations:** Run a one-shot ECS task (`command: ["orderpulse", "db", "migrate"]`) in the CI/CD pipeline **before** updating API/outbox/worker services (checksum-verified, advisory-locked `001 → 002 → 003`).
- **Backups:** RDS automated daily snapshots (`7`-day retention) + manual pre-deploy snapshot (`aws rds create-db-snapshot`) + monthly `pg_restore` drill into a temporary RDS instance.
- **Deployment rollback:**
  1. ECS rolling deploys automatically halt and roll back when circuit breaker sees repeated `/v1/health/ready` failures.
  2. Manual instant rollback: `aws ecs update-service --cluster orderpulse-staging --service orderpulse-api --task-definition orderpulse-staging:<PREVIOUS_REV>`.
  3. Schema caveat: additive migrations (`001`–`003`) are forward-compatible with previous revisions; destructive future schema drops require restoring the pre-deploy RDS snapshot.

## 6. Estimated Monthly Cost Breakdown (`ap-south-1`, On-Demand Approx. USD)

| Component | Managed Fargate Staging (`24×7`) | Budget EC2 Staging (`24×7`) |
| :--- | ---: | ---: |
| Compute (API + outbox + worker + UI) | `~\$52` (`1× 1vCPU/2GB` API + `2× 0.25vCPU/0.5GB` workers/outbox) | `~\$27` (`t4g.medium`, 2 vCPU / 4 GiB) |
| ALB + TLS (ACM cert is free) | `~\$20` | `\$0` (Caddy TLS) or `~\$20` (ALB) |
| RDS PostgreSQL (`db.t4g.micro`, `20 GiB` gp3) | `~\$16` | `\$0` (Docker volume + S3 backups `~\$1`) |
| ElastiCache Redis (`cache.t4g.micro`) | `~\$13` | `\$0` (local container) |
| Secrets Manager (3 secrets) + ECR + CW Logs | `~\$5` | `~\$3` |
| **Estimated Total** | **`~\$106 / month`** *(or `~\$55/mo` when scaled to 0 nights/weekends)* | **`~\$31 / month`** |

*(Prices are rough public AWS `ap-south-1` estimates as of 2026 — verify exact pricing via AWS Pricing Calculator before approval. Note: exclude NAT Gateway by using VPC Endpoints / public-IP-disabled NAT alternatives only after security review; adding a NAT Gateway adds `~\$35/mo`.)*

## 7. Local Validation Commands (Zero AWS Cost)

```bash
# 1. Validate JSON syntax of all AWS staging templates locally
python3 -m json.tool deploy/aws/ecs-task-definition.json > /dev/null
python3 -m json.tool deploy/aws/iam-least-privilege-policy.json > /dev/null
python3 -m json.tool deploy/aws/cloudwatch-alarms.json > /dev/null

# 2. Validate ECS task definition schema (requires AWS CLI configured; read-only dry check)
aws ecs register-task-definition --cli-input-json file://deploy/aws/ecs-task-definition.json --generate-cli-skeleton output

# 3. Validate hardened Docker Compose staging override
POSTGRES_USER=op POSTGRES_PASSWORD=dummy POSTGRES_DB=op REDIS_PASSWORD=dummy \
  API_AUTH_TOKEN=dummy_32_byte_hex_token_here TRUSTED_API_BASE=https://staging.example.internal \
  docker compose -f docker-compose.yml -f deploy/docker-compose.staging.yml config -q
```

## 8. Resource Cleanup Plan (For After Approved Staging Deploy)

```bash
# Tear down ECS services -> delete RDS snapshot/cluster -> delete ElastiCache -> ECR -> secrets -> logs
aws ecs update-service --cluster orderpulse-staging --service orderpulse-api --desired-count 0
aws ecs delete-service --cluster orderpulse-staging --service orderpulse-api --force
aws rds delete-db-instance --db-instance-identifier orderpulse-staging-pg --skip-final-snapshot
aws elasticache delete-replication-group --replication-group-id orderpulse-staging-redis
aws ecr delete-repository --repository-name orderpulse --force
aws logs delete-log-group --log-group-name /ecs/orderpulse-staging
```

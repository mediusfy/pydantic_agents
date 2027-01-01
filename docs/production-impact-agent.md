# Production impact agent

`run_production_impact` analyzes supplied pull-request review, deployment, incident, and service-health records. It
returns a `ProductionImpactReport` with per-PR assessment, evidence identifiers, confidence, missing signals, and
advisory alert-noise recommendations.

> **Enabling the MCP tool:** `production_impact` is not in the default `enabled_mcp_agents` list in
> `src/pydantic_agents/core/settings.py`. To expose `run_production_impact`, include `production_impact` in
> `ENABLED_MCP_AGENTS` alongside the other required agents and restart the MCP server.

## First-slice contract

The agent does not connect to GitHub, CI/CD, an incident manager, or a metrics store by itself. Callers must provide
the records in the MCP `request` as JSON or clearly labeled text. Prefer normalized records with:

- PR repository, number or URL, head SHA, review verdict, and finding identifiers.
- Deployment repository, commit SHA, environment, service identities, outcome, and deployed timestamp.
- Incident identifier, service identity, severity, opened/resolved timestamps, and source URL.
- Comparable before/after service-health measurements with units, aggregation window, and source identifiers.

Example request payload:

```json
{
  "window": "2026-11-01T00:00:00Z to 2026-11-08T00:00:00Z",
  "pull_requests": [
    {"repository": "acme/payments", "number": 42, "head_sha": "abc123", "review_verdict": "approved"}
  ],
  "deployments": [
    {"id": "deploy-91", "repository": "acme/payments", "commit_sha": "abc123", "environment": "production",
     "services": ["payments-api"], "deployed_at": "2026-11-02T10:00:00Z"}
  ],
  "incidents": [
    {"id": "inc-18", "service": "payments-api", "opened_at": "2026-11-03T12:00:00Z", "severity": "SEV-2"}
  ],
  "health_comparison": [
    {"service": "payments-api", "metric": "error_rate", "before": 0.021, "after": 0.008,
     "unit": "ratio", "source_id": "dashboard-4"}
  ]
}
```

For PR-to-deployment links, the report requires an exact repository and commit SHA match. Incident links also require a
matching service identity and an incident timestamp inside the stated observation window. Missing data stays missing;
the agent must not infer a link from timing alone. A linked event sequence is correlation, not evidence that the PR
caused the production outcome.

## Data control and safety

The initial MCP surface is read-only and has no alert-management or remediation tools. Avoid sending secrets, customer
payloads, or unrelated personal data in the request. Retain source IDs and URLs so teams can verify the report against
their systems of record. Alert-noise recommendations require a human to validate and apply them.

## Next integration slice

Add tenant-scoped read-only source adapters that retrieve records and pass a normalized evidence bundle to this agent.
Keep provider credentials in the connector boundary, filter by the caller's authorized repositories and services, and
preserve source IDs, timestamps, and URLs. Build source adapters independently so teams can enable only the modules
they use and keep storage in their chosen environment. Do not enable automatic alert suppression until measured
outcomes and an explicit approval flow exist.

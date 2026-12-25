# Incident Response Runbook

## Severity levels
SEV1: a full outage or confirmed data loss affecting customers. SEV2: major degradation of a core feature or an outage for a subset of customers. SEV3: minor issues with a workaround available.

## Paging and escalation
For SEV1 incidents the on-call engineer must page the incident commander rotation within 5 minutes of detection. If the incident commander does not acknowledge within 10 minutes, escalate to the VP of Engineering. SEV2 incidents page the owning team's on-call only.

## Communication
For SEV1 and SEV2 incidents, post an initial customer-facing status page update within 30 minutes. Internal updates go to the #incident-war-room channel every 30 minutes until resolution.

## Postmortems
A blameless postmortem document is required for every SEV1 and SEV2 incident and must be published within 5 business days. Action items must have an owner and a due date.

## Database failover
To fail over the primary Postgres cluster, run the failover playbook with the command `nwctl db failover --cluster prod-main --confirm`. Failover typically completes in under 90 seconds. Never fail over during an active schema migration.

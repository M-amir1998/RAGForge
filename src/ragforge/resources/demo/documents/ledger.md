# Ledger database

The Ledger database is the system of record for job state, invoices and audit events. It is a PostgreSQL cluster with one primary and two replicas.

## Backups

A full backup of the Ledger database is taken every 6 hours. Backups are retained for 35 days. Combined with continuous write-ahead log shipping, the recovery point objective is 15 minutes.

## Error codes

`LEDGER-409` means that a write was rejected because another transaction changed the same row first. Clients should re-read the row and retry the write. `LEDGER-503` means that the primary is unavailable during a failover.

## Ownership

The Ledger database is maintained by Team Lyra.

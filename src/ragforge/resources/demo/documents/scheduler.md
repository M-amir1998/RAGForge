# Scheduler service

The Scheduler service runs recurring and one-off jobs for every tenant. Job definitions use cron syntax evaluated in UTC.

## Concurrency

At most 8 jobs run at the same time on one Scheduler node. The limit is set by `scheduler.max_concurrent_jobs`. A job that cannot start because the limit is reached stays queued.

## State and leases

The Scheduler stores job state in the Ledger database. A running job holds a lease of 30 seconds that it must renew; when a lease expires, another node may take over the job.

## Dependencies

The Scheduler receives job triggers through the Relay message broker and writes job state to the Ledger database.

## Ownership

The Scheduler service is maintained by Team Vega.

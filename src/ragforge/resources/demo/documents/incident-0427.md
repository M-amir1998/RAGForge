# Incident report: Ledger failover on 27 April

## Summary

On 27 April the Ledger database was unavailable for writes for 11 minutes. The Scheduler could not renew leases during that time, and 214 jobs started late.

## Root cause

The automatic failover stalled because the TLS certificate of the first replica had expired. The primary was healthy again only after the certificate was replaced by hand.

## Follow-up

Certificate expiry is now checked every day, and an alert fires 14 days before a certificate expires.

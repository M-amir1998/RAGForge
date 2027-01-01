# Deployments

Helios services are deployed with a blue/green strategy. A new release first runs as a canary that receives 5 percent of traffic for 30 minutes.

## Rollback

A release is rolled back with the command `helios rollback --to <release>`. A rollback completes in about 2 minutes because the previous release is kept warm.

## Freeze

No deployments are allowed on Fridays after 15:00 UTC.

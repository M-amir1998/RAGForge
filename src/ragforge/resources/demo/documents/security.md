# Secrets and credentials

The Vault service stores API keys, database passwords and signing keys for all Helios services.

## Rotation

Every secret stored in the Vault service is rotated every 90 days. Services never read secrets from configuration files; they request a short-lived access token that expires after 15 minutes.

## Logging rules

Secrets, access tokens and full request bodies must never be written to logs. Log lines refer to a secret only by its identifier.

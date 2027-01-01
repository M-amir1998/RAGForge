# Notifier service

The Notifier service delivers email and webhook notifications on behalf of other Helios services.

## Rate limits

Each tenant may send at most 50 notifications per minute. Notifications above the limit are delayed, not dropped.

## Error codes

`NOTIFY-503` is returned when the outbound mail relay cannot be reached. The Notifier keeps the message and tries again for up to 24 hours.

## Dependencies

Outbound webhooks are sent through the Gateway service, so they follow the Gateway retry policy.

## Ownership

The Notifier service is maintained by Team Orion.

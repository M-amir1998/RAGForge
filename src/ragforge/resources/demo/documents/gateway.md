# Gateway service

The Gateway service is the single entry point of the Helios platform. It terminates TLS, authenticates callers and forwards each request to the backend service that owns the route.

## Retry policy

The Gateway retries a failed upstream request up to 3 times. The delay between attempts uses exponential backoff that starts at 200 ms and is capped at 5 seconds, with random jitter added to every delay. The number of attempts is controlled by the setting `gateway.max_retries`, whose default value is 3.

Requests rejected with HTTP 429 are not retried immediately. The Gateway waits for the number of seconds given in the `Retry-After` header before it tries again.

## Timeouts

As documented for release 2.3, the upstream timeout `gateway.upstream_timeout_ms` is 2500 ms. A request that exceeds the upstream timeout counts as a failed attempt and is subject to the retry policy.

## Ownership

The Gateway service is maintained by Team Orion.

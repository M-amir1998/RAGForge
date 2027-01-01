# Release notes 2.3

Released in March.

- The default of `gateway.max_retries` changed from 5 to 3 to reduce load during partial outages.
- The Scheduler lease duration is now 30 seconds.
- The Notifier keeps undeliverable messages for 24 hours instead of 6 hours.

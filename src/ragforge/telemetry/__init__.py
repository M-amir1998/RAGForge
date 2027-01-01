"""Optional observability adapters: JSON logging, Prometheus, OpenTelemetry.

The core never imports these; an application wires them in as observers.
"""

from ragforge.telemetry.logging import JsonFormatter, configure_logging, redact

__all__ = ["JsonFormatter", "configure_logging", "redact"]

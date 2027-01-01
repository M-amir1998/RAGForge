"""``ragforge doctor``: report the local environment without changing it."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from ragforge._util import module_available
from ragforge._version import __version__

#: extra name -> (importable module that proves it is installed, what it enables)
OPTIONAL_FEATURES: dict[str, tuple[str, str]] = {
    "embeddings": ("sentence_transformers", "real CPU embedding and cross-encoder models"),
    "local-llm": ("transformers", "local Hugging Face generation"),
    "pdf": ("pypdf", "PDF text extraction"),
    "qdrant": ("qdrant_client", "Qdrant dense index backend"),
    "neo4j": ("neo4j", "Neo4j graph store adapter"),
    "serve": ("fastapi", "HTTP API server"),
    "telemetry": ("prometheus_client", "Prometheus metrics and OpenTelemetry tracing"),
    "eval": ("psutil", "process memory measurement in benchmarks"),
}

#: External tools RAGForge can talk to but never installs or starts.
EXTERNAL_TOOLS = ("ollama", "docker")


def collect(index_path: Path | None = None) -> dict[str, Any]:
    """Gather environment facts. Pure inspection: no network, no process start."""
    supported = (3, 11) <= sys.version_info[:2] <= (3, 12)
    report: dict[str, Any] = {
        "ragforge_version": __version__,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "tested": supported,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "memory": _memory(),
        "disk_free_gb": round(shutil.disk_usage(Path.cwd()).free / 1e9, 1),
        "extras": {
            extra: {"installed": module_available(module), "enables": purpose}
            for extra, (module, purpose) in OPTIONAL_FEATURES.items()
        },
        "tools": {tool: shutil.which(tool) is not None for tool in EXTERNAL_TOOLS},
        "warnings": [],
    }
    if not supported:
        report["warnings"].append(
            f"Python {platform.python_version()} is outside the tested range (3.11-3.12)."
        )
    if index_path is not None:
        report["index"] = {
            "path": str(index_path),
            "exists": (index_path / "manifest.json").is_file(),
        }
    return report


def _memory() -> dict[str, Any]:
    if not module_available("psutil"):
        return {"available": None, "note": 'install "ragforge-amir[eval]" to report memory'}
    import psutil

    stats = psutil.virtual_memory()
    return {
        "total_gb": round(stats.total / 1e9, 1),
        "available_gb": round(stats.available / 1e9, 1),
    }


def render(report: dict[str, Any]) -> str:
    python = report["python"]
    system = report["platform"]
    lines = [
        f"RAGForge {report['ragforge_version']}",
        f"Python   {python['version']} ({python['implementation']})"
        + ("" if python["tested"] else "  [untested version]"),
        f"Platform {system['system']} {system['release']} {system['machine']}, "
        f"{system['cpu_count']} logical CPUs",
    ]
    memory = report["memory"]
    if memory.get("total_gb") is not None:
        lines.append(f"Memory   {memory['available_gb']} GB free of {memory['total_gb']} GB")
    else:
        lines.append(f"Memory   unknown ({memory['note']})")
    lines.append(f"Disk     {report['disk_free_gb']} GB free in the working directory")
    lines.append("Optional extras:")
    for extra, info in report["extras"].items():
        mark = "installed" if info["installed"] else "missing  "
        lines.append(f"  [{mark}] {extra:<11} {info['enables']}")
    lines.append("External tools on PATH (never started by RAGForge):")
    for tool, found in report["tools"].items():
        lines.append(f"  {tool:<8} {'found' if found else 'not found'}")
    if "index" in report:
        state = "present" if report["index"]["exists"] else "not built yet"
        lines.append(f"Index    {report['index']['path']} ({state})")
    lines.extend(f"WARNING: {warning}" for warning in report["warnings"])
    return "\n".join(lines)

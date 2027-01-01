"""``ragforge benchmark`` and ``ragforge data`` commands."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ragforge.cli.output import EXIT_OK, EXIT_PARTIAL, emit, emit_json
from ragforge.evaluation import acquire
from ragforge.evaluation.report import compare_runs, summarize, write_report
from ragforge.evaluation.runner import BenchmarkConfig, default_run_directory, run_benchmark


def register(sub: Any) -> None:
    benchmark = sub.add_parser("benchmark", help="run, report and compare benchmarks")
    actions = benchmark.add_subparsers(dest="action", metavar="<action>", required=True)

    run = actions.add_parser(
        "run",
        help="run a benchmark configuration",
        description=(
            "Index the dataset once, run every configured system and write raw per-query "
            "records. A finished run is never overwritten; use --resume to continue one."
        ),
    )
    run.add_argument("--config", "-c", required=True, help="benchmark YAML file")
    run.add_argument(
        "--output", "-o", default=None, help="run directory (default: runs/<name>-<time>)"
    )
    run.add_argument("--resume", action="store_true", help="continue an interrupted run")
    run.add_argument("--data-dir", default=None, help="dataset directory (default: .ragforge/data)")
    run.add_argument("--no-report", action="store_true", help="skip writing the report")
    run.add_argument("--json", action="store_true", help="print the summary as JSON")
    run.set_defaults(handler=_run)

    report = actions.add_parser("report", help="(re)generate the report of a run")
    report.add_argument("--run", "-r", required=True, help="run directory")
    report.add_argument("--json", action="store_true", help="print the summary as JSON")
    report.set_defaults(handler=_report)

    compare = actions.add_parser("compare", help="compare two or more runs")
    compare.add_argument("--runs", nargs="+", required=True, help="run directories")
    compare.add_argument("--output", "-o", default=None, help="write the comparison to this file")
    compare.set_defaults(handler=_compare)

    data = sub.add_parser("data", help="list and download public evaluation datasets")
    data_actions = data.add_subparsers(dest="action", metavar="<action>", required=True)
    listing = data_actions.add_parser("list", help="show the datasets that can be fetched")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(handler=_data_list)
    fetch = data_actions.add_parser(
        "fetch",
        help="download one dataset (network access; nothing is downloaded otherwise)",
    )
    fetch.add_argument("name", choices=sorted(acquire.SOURCES))
    fetch.add_argument(
        "--data-dir", default=None, help="target directory (default: .ragforge/data)"
    )
    fetch.set_defaults(handler=_data_fetch)


def _print_summary(summary: dict[str, Any]) -> None:
    primary = summary["primary_metric"]
    emit(f"run {summary['run_id']} ({summary['mode']}, {summary['status']})")
    for name, info in summary["systems"].items():
        latency = info["latency_ms"]["p50"]
        value = info["metrics"].get(primary)
        emit(
            f"  {name:<24} {primary}={'n/a' if value is None else f'{value:.3f}'}  "
            f"queries={info['queries']}  failed={info['failed']}  "
            f"p50={'n/a' if latency is None else f'{latency:.1f} ms'}"
        )


def _run(args: argparse.Namespace) -> int:
    config = BenchmarkConfig.from_file(args.config)
    output = Path(args.output) if args.output else default_run_directory(config.name)
    data_dir = Path(args.data_dir) if args.data_dir else None
    progress = (
        (lambda message: None)
        if args.json
        else (lambda message: emit(f"[{config.name}] {message}"))
    )
    run_benchmark(config, output, resume=args.resume, data_dir=data_dir, progress=progress)
    summary = summarize(output)
    if not args.no_report:
        paths = write_report(output)
        if not args.json:
            emit(f"report: {paths['markdown']}")
    if args.json:
        emit_json(summary)
    else:
        _print_summary(summary)
        emit(f"run directory: {output}")
    failed = sum(info["failed"] for info in summary["systems"].values())
    return EXIT_PARTIAL if failed else EXIT_OK


def _report(args: argparse.Namespace) -> int:
    run = Path(args.run)
    paths = write_report(run)
    if args.json:
        emit_json(summarize(run))
    else:
        _print_summary(summarize(run))
        for label, path in paths.items():
            emit(f"{label}: {path}")
    return EXIT_OK


def _compare(args: argparse.Namespace) -> int:
    text = compare_runs([Path(run) for run in args.runs])
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8", newline="\n")
        emit(f"comparison written to {args.output}")
    else:
        emit(text)
    return EXIT_OK


def _data_list(args: argparse.Namespace) -> int:
    sources = list(acquire.SOURCES.values())
    if args.json:
        emit_json([source.__dict__ for source in sources])
        return EXIT_OK
    for source in sources:
        emit(f"{source.name}")
        emit(f"  {source.description}")
        emit(f"  size     about {source.approx_bytes / 1e6:.0f} MB")
        emit(f"  license  {source.license}")
        emit(f"  source   {source.url}")
    return EXIT_OK


def _data_fetch(args: argparse.Namespace) -> int:
    directory = acquire.data_directory(args.data_dir)
    source = acquire.SOURCES[args.name]
    emit(f"downloading {source.url} (about {source.approx_bytes / 1e6:.0f} MB)")
    emit(f"license: {source.license}")
    path = acquire.fetch(args.name, directory)
    emit(f"ready: {path}")
    return EXIT_OK

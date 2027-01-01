"""``ragforge`` command-line interface.

Exit codes: 0 success; 1 the operation failed (typed RAGForge error or an
``error`` answer); 2 invalid command line or configuration; 3 the operation
completed with partial failures (for example some files could not be ingested).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from ragforge._version import __version__
from ragforge.cli import benchmark as benchmark_commands
from ragforge.cli import commands
from ragforge.cli.output import EXIT_FAILURE, EXIT_USAGE, fail
from ragforge.contracts.errors import ConfigError, RAGForgeError

Handler = Callable[[argparse.Namespace], int]


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", "-c", default="ragforge.yaml", help="pipeline config (default: ragforge.yaml)"
    )


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragforge",
        description="Build, query and benchmark retrieval-augmented generation pipelines.",
        epilog=(
            "Quick start:\n"
            "  ragforge init --directory demo\n"
            "  ragforge ingest --config demo/ragforge.yaml --input demo/documents\n"
            '  ragforge ask --config demo/ragforge.yaml "What is the retry policy?"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"ragforge {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    doctor = sub.add_parser("doctor", help="inspect the local environment (changes nothing)")
    doctor.add_argument("--config", "-c", default=None, help="also report this config's index")
    _add_json(doctor)
    doctor.set_defaults(handler=commands.doctor)

    init = sub.add_parser("init", help="create a demo project with sample documents")
    init.add_argument("--directory", "-d", default="ragforge-demo", help="target directory")
    init.add_argument("--force", action="store_true", help="overwrite existing demo files")
    init.set_defaults(handler=commands.init)

    ingest = sub.add_parser("ingest", help="add or update documents in the index")
    _add_config(ingest)
    ingest.add_argument(
        "--input", "-i", nargs="+", required=True, help="files or directories to ingest"
    )
    ingest.add_argument(
        "--prune",
        action="store_true",
        help="delete indexed documents that no longer exist in the given directories",
    )
    _add_json(ingest)
    ingest.set_defaults(handler=commands.ingest)

    ask = sub.add_parser("ask", help="answer a question with citations")
    _add_config(ask)
    ask.add_argument("question")
    ask.add_argument("--strategy", "-s", default=None, help="override the configured strategy")
    ask.add_argument("--show-evidence", action="store_true", help="print the evidence passages")
    ask.add_argument("--trace", action="store_true", help="print the recorded trace events")
    _add_json(ask)
    ask.set_defaults(handler=commands.ask)

    retrieve = sub.add_parser("retrieve", help="retrieve passages without generating an answer")
    _add_config(retrieve)
    retrieve.add_argument("question")
    group = retrieve.add_mutually_exclusive_group()
    group.add_argument("--retriever", "-r", choices=["bm25", "dense", "hybrid"], default=None)
    group.add_argument("--strategy", "-s", default=None)
    retrieve.add_argument("-k", type=int, default=None, help="number of passages")
    _add_json(retrieve)
    retrieve.set_defaults(handler=commands.retrieve)

    strategies = sub.add_parser("strategies", help="list the available RAG strategies")
    strategies_sub = strategies.add_subparsers(dest="action", metavar="<action>", required=True)
    listing = strategies_sub.add_parser("list", help="show name, description and LLM steps")
    _add_json(listing)
    listing.set_defaults(handler=commands.strategies_list)

    index = sub.add_parser("index", help="inspect and maintain an index")
    index_sub = index.add_subparsers(dest="action", metavar="<action>", required=True)
    info = index_sub.add_parser("info", help="show the index manifest")
    _add_config(info)
    _add_json(info)
    info.set_defaults(handler=commands.index_info)
    documents = index_sub.add_parser("documents", help="list indexed documents")
    _add_config(documents)
    _add_json(documents)
    documents.set_defaults(handler=commands.index_documents)
    delete = index_sub.add_parser("delete", help="delete documents by id")
    _add_config(delete)
    delete.add_argument("document_ids", nargs="+")
    _add_json(delete)
    delete.set_defaults(handler=commands.index_delete)
    rebuild = index_sub.add_parser(
        "rebuild", help="rebuild search indexes from the store (no re-embedding)"
    )
    _add_config(rebuild)
    rebuild.set_defaults(handler=commands.index_rebuild)

    benchmark_commands.register(sub)
    commands.register_serve(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler: Handler | None = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return EXIT_USAGE
    try:
        return handler(args)
    except ConfigError as exc:
        return fail(str(exc), EXIT_USAGE)
    except RAGForgeError as exc:
        return fail(f"{type(exc).__name__}: {exc}", EXIT_FAILURE)
    except KeyboardInterrupt:
        return fail("interrupted", 130)


if __name__ == "__main__":
    sys.exit(main())

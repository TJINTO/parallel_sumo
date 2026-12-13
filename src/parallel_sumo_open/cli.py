from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .workflow import SessionMetadata, pipeline, prepare_session, run_session


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="parallel-sumo-open CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare a distributed SUMO session")
    prepare_parser.add_argument("--config", required=True, help="Path to TOML config")
    prepare_parser.add_argument("--session-name", help="Override the generated session name")

    run_parser = subparsers.add_parser("run", help="Run an already prepared session")
    run_parser.add_argument("--session-dir", required=True, help="Prepared session directory")

    pipeline_parser = subparsers.add_parser("pipeline", help="Prepare and run in one step")
    pipeline_parser.add_argument("--config", required=True, help="Path to TOML config")
    pipeline_parser.add_argument("--session-name", help="Override the generated session name")

    compare_parser = subparsers.add_parser("compare", help="Compare KLeiden with single-engine SUMO")
    compare_parser.add_argument("--config", required=True, help="Path to a KLeiden configuration")
    compare_parser.add_argument("--session-name")
    compare_parser.add_argument("--repetitions", type=int, default=3)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "compare":
        from .evaluation import compare
        print(compare(load_config(args.config), args.session_name, args.repetitions))
        return

    if args.command == "prepare":
        config = load_config(args.config)
        metadata = prepare_session(config, session_name=args.session_name)
        print(metadata.session_dir)
        return

    if args.command == "run":
        metadata = SessionMetadata.from_file(Path(args.session_dir))
        run_session(metadata)
        print(metadata.output_csv_path)
        return

    if args.command == "pipeline":
        config = load_config(args.config)
        metadata = pipeline(config, session_name=args.session_name)
        print(metadata.output_csv_path)
        return

    parser.error("Unsupported command")

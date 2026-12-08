"""Command-line workflows for EnergyIntel."""

import argparse
from pathlib import Path

from energyintel.data import download, validate_parquet


def main(argv=None):
    parser = argparse.ArgumentParser(prog="energyintel")
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("data").add_subparsers(dest="action", required=True)
    fetch = data.add_parser("download")
    fetch.add_argument("--full", action="store_true")
    fetch.add_argument("--archive", type=Path, help="Import a locally downloaded official ZIP or TAR")
    fetch.add_argument("--workers", type=int, default=12)
    verify = data.add_parser("verify-samples")
    verify.add_argument("--output", type=Path, default=Path("reports/data-feasibility.json"))
    audit = data.add_parser("audit")
    audit.add_argument("--scope", choices=("full", "available", "sample"), default="full")
    audit.add_argument("--output", type=Path)
    explore = data.add_parser("explore")
    explore.add_argument("--audit", type=Path, default=Path("reports/data-audit.json"))
    explore.add_argument("--output", type=Path, default=Path("reports/figures"))
    query = data.add_parser("sql")
    query.add_argument("--audit", type=Path, default=Path("reports/data-audit.json"))
    query.add_argument("--sql-dir", type=Path, default=Path("sql"))
    query.add_argument("--output", type=Path, default=Path("reports/sql"))
    prepare = data.add_parser("prepare")
    prepare.add_argument("--audit", type=Path, default=Path("reports/data-audit.json"))
    prepare.add_argument("--config", type=Path, default=Path("configs/baseline.toml"))
    prepare.add_argument("--output", type=Path, default=Path("data/processed"))
    for command in (fetch, verify, audit, explore, query, prepare):
        command.add_argument("--root", type=Path, default=Path("data/raw/3w"))
    train = commands.add_parser("train")
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--model")
    train.add_argument("--window", type=int)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--run", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--run", type=Path, required=True)
    compare.add_argument("--output", type=Path, default=Path("reports/sql"))
    compare.add_argument("--sql-dir", type=Path, default=Path("sql"))
    report = commands.add_parser("report")
    report.add_argument("--run", type=Path, required=True)
    report.add_argument("--root", type=Path, default=Path("data/raw/3w"))
    report.add_argument("--audit", type=Path, default=Path("reports/data-audit.json"))
    report.add_argument("--output", type=Path, default=Path("reports"))
    report.add_argument("--sql-dir", type=Path, default=Path("sql"))
    for command in (train, evaluate, compare, report):
        command.add_argument("--results", type=Path, default=Path("results"))
    from energyintel.crosswell_cli import add_parser

    add_parser(commands)
    args = parser.parse_args(argv)
    if args.command == "crosswell":
        from energyintel.crosswell_cli import crosswell_command

        crosswell_command(args)
        return
    if args.command == "train":
        from energyintel.experiments import train

        output = train(args.prepared, args.results, args.model, args.window)
        print(f"Validation-locked experiment: {output}")
        return
    if args.command == "evaluate":
        from energyintel.experiments import evaluate

        output = evaluate(args.run, args.results)
        print(f"Independent test results: {output}")
        return
    if args.command == "compare":
        from energyintel.report import export_comparison, load_results

        _, records = load_results(args.run, args.results / "metrics" / args.run.name)
        export_comparison(records, args.output, args.sql_dir)
        print(f"Comparison queries: {args.output}")
        return
    if args.command == "report":
        from energyintel.report import research_report

        research_report(args.run, args.results, args.audit, args.root, args.output, args.sql_dir)
        print(f"Research report: {args.output / 'research-report.md'}")
        return
    if args.action == "download":
        if args.workers < 1:
            parser.error("--workers must be positive")
        result = download(args.root, args.full, args.workers, args.archive)
        print(f"3W {result['version']} ({result['scope']}): "
              f"{len(result['files'])} verified files including metadata")
    elif args.action == "verify-samples":
        result = validate_parquet(args.root, args.output)
        print(f"PyArrow {result['pyarrow']}: {len(result['samples'])} readable samples")
    elif args.action == "audit":
        from energyintel.audit import audit

        suffix = "" if args.scope == "full" else f"-{args.scope}"
        output = args.output or Path(f"reports/data-audit{suffix}.json")
        result = audit(args.root, output, args.scope)
        print(f"{result['total']['instances']} files audited; report: {output}")
    elif args.action == "explore":
        from energyintel.explore import explore

        explore(args.root, args.audit, args.output)
        print(f"Figures: {args.output}")
    elif args.action == "sql":
        from energyintel.sql import run_queries

        scope = run_queries(args.root, args.audit, args.sql_dir, args.output)
        print(f"DuckDB queries ({scope} scope): {args.output}")
    elif args.action == "prepare":
        from energyintel.features import prepare

        output = prepare(args.root, args.audit, args.config, args.output)
        print(f"Prepared features: {output}")


if __name__ == "__main__":
    main()

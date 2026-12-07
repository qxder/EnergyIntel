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
    verify = data.add_parser("verify-samples")
    verify.add_argument("--output", type=Path, default=Path("reports/data-feasibility.json"))
    audit = data.add_parser("audit")
    audit.add_argument("--scope", choices=("full", "available", "sample"), default="full")
    audit.add_argument("--output", type=Path)
    for command in (fetch, verify, audit):
        command.add_argument("--root", type=Path, default=Path("data/raw/3w"))
    args = parser.parse_args(argv)
    if args.action == "download":
        result = download(args.root, args.full)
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


if __name__ == "__main__":
    main()

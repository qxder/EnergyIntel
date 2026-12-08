"""Reproducible entry points for the v0.2.0 study."""

from pathlib import Path

from energyintel.crosswell_alarm import baseline_audit, read_json
from energyintel.features import settings


def add_parser(commands):
    research = commands.add_parser("crosswell", help="v0.2.0 retrospective study")
    research.add_argument("stage", choices=("audit", "prepare", "overlap", "core", "ablation", "report"))
    research.add_argument("--fold", type=int, choices=(1, 2, 3, 4))


def crosswell_command(args):
    project = Path.cwd()
    raw = project / "data/raw/3w"
    exp = project / "experiments/v0.2.0"
    reports = project / "reports/v0.2.0"
    results = project / "results/v0.2.0"
    config = exp / "protocol.toml"
    cfg = settings(config)
    if args.stage == "audit":
        print(baseline_audit(project, raw, reports, exp, cfg["overlap_seconds"]))
        return
    from energyintel.crosswell_data import cache_windows, overlap_analysis, plan_folds

    audit_file = project / "reports/data-audit.json"
    audit = read_json(audit_file)
    if not audit["complete"]:
        raise ValueError("Cross-well study requires the full pinned audit")
    rows = [item for item in audit["instances"] if item["source"] == "real"]
    if args.stage == "overlap":
        print(overlap_analysis(raw, audit, reports).select_dtypes("number").sum())
        return
    plan_file = exp / "folds.json"
    plan = plan_folds(rows, cfg, audit_file, plan_file)
    cache = cache_windows(project, raw, audit_file, rows, cfg, results)
    if args.stage == "prepare":
        print(cache)
        return
    from energyintel.crosswell import run_id, run_nested

    if args.stage == "report":
        from energyintel.crosswell_report import build

        run = results / run_id(cache, plan_file, config)[0]
        build(project, raw, reports, run, cache, plan, audit, rows, cfg)
        return
    folds = [args.fold] if args.fold else [item["id"] for item in plan["folds"]]
    print(run_nested(cache, plan, plan_file, config, rows, cfg, results, folds, args.stage))

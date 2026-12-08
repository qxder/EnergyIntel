"""Reproducible entry points for the v0.2.0 study."""

import hashlib
import re
from pathlib import Path

from energyintel.crosswell_alarm import BASELINE, baseline_audit, digest, read_json
from energyintel.features import settings


def add_parser(commands):
    research = commands.add_parser("crosswell", help="v0.2.0 retrospective study")
    research.add_argument("stage", choices=("audit", "prepare", "overlap", "core", "ablation", "report",
                                            "explain", "replay"))
    research.add_argument("--fold", type=int, choices=(1, 2, 3, 4))
    research.add_argument("--instance", help="Official dataset-relative Parquet path for replay")
    research.add_argument("--well", help="Anonymized well ID for replay")
    research.add_argument("--strategy", choices=("T0", "T1", "T2", "T3"), default="T1")
    research.add_argument("--prepared", type=Path, help="Feature directory emitted by data prepare")
    research.add_argument("--baseline-run", help="Run ID produced by baseline train/evaluate")
    research.add_argument("--output", type=Path, help="Directory for study reports")
    research.add_argument("--run", type=Path, help="Read-only archived run for report, explain or replay")


def locate_run(project, results, name, hashes):
    current = results / name
    if current.is_dir():
        return current
    # The package version was bumped after the frozen runs completed. Reuse
    # a run only if this one lockfile field explains the entire hash change.
    lock = (project / "uv.lock").read_bytes()
    old = lock.replace(b'name = "energyintel"\nversion = "0.2.0"',
                       b'name = "energyintel"\nversion = "0.1.0"', 1)
    if old == lock:
        return current
    previous = {**hashes, "uv.lock": hashlib.sha256(old).hexdigest()}
    prior_name = hashlib.sha256(str(previous).encode()).hexdigest()[:16]
    prior = results / prior_name
    if (prior / "run.json").exists() and read_json(prior / "run.json")["hashes"] == previous:
        return prior
    return current


def crosswell_command(args):
    project = Path.cwd()
    raw = project / "data/raw/3w"
    exp = project / "experiments/v0.2.0"
    results = project / "results/v0.2.0"
    baseline = args.baseline_run or BASELINE
    if not re.fullmatch(r"[0-9a-f]{16}", baseline):
        raise ValueError("Use the baseline run ID, a 16-digit hexadecimal identifier")
    historical = baseline == BASELINE
    reports = args.output or project / ("reports/v0.2.0" if historical else "reports/reproduced/v0.2.0")
    traces = (results if historical and args.output is None else
              results / "diagnostics" / baseline) / "alarm-traces.parquet"
    config = exp / "protocol.toml"
    cfg = settings(config)
    if args.stage == "audit":
        print(baseline_audit(project, raw, reports, exp, cfg["overlap_seconds"], baseline, traces))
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
    from energyintel.crosswell import ABLATIONS, CORE, configuration_complete, run_id, run_nested

    if args.run:
        if args.stage not in {"report", "explain", "replay"}:
            raise ValueError("--run selects a read-only archived study for report, explain or replay")
        run = args.run.resolve()
        archived = read_json(run / "run.json")
        cache_name = archived["feature_cache"]
        if Path(cache_name).name != cache_name:
            raise ValueError("Invalid archived feature cache name")
        cache = results / cache_name
        for path in (plan_file, config, cache / "complete.json"):
            if archived["hashes"].get(path.name) != digest(path):
                raise ValueError(f"Archived study input differs: {path.name}")
    else:
        cache = cache_windows(project, raw, audit_file, rows, cfg, results, args.prepared)
        if args.stage == "prepare":
            print(cache)
            return
        name, hashes = run_id(cache, plan_file, config)
        run = locate_run(project, results, name, hashes)

    if args.stage == "report":
        from energyintel.crosswell_report import build

        if not traces.is_file() and historical:
            traces = results / "alarm-traces.parquet"
        build(project, raw, reports, run, cache, plan, audit, rows, cfg, baseline, traces)
        return
    if args.stage in {"explain", "replay"}:
        from energyintel.crosswell_replay import explain, replay

        if args.stage == "explain":
            explain(raw, cache, run, plan, cfg, reports)
        else:
            print(replay(raw, run, plan, cfg, reports, args.instance, args.well, args.strategy,
                         artifact_dir=results / "diagnostics" / run.name if args.output else None))
        return
    folds = [args.fold] if args.fold else [item["id"] for item in plan["folds"]]
    configs = CORE if args.stage == "core" else ABLATIONS
    if all(configuration_complete(run / f"fold{fold}-{window}-{model}-{mode}")
           for fold in folds for window, model, mode in configs):
        print(run)
        return
    print(run_nested(cache, plan, plan_file, config, rows, cfg, results, folds, args.stage))

"""Fit CPU baselines, lock validation settings and evaluate held-out wells."""

import hashlib
import json
import subprocess
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energyintel.data import write_json
from energyintel.evaluation import (binary_metrics, event_metrics, per_well, select_persistence,
                                    select_threshold)
from energyintel.features import METADATA, assert_isolation


class RobustZ:
    def fit(self, inputs):
        self.center = np.median(inputs, axis=0)
        mad = 1.4826 * np.median(np.abs(inputs - self.center), axis=0)
        std = np.std(inputs, axis=0, dtype=np.float64)
        self.scale = np.where(mad > 1e-9, mad, np.where(std > 1e-9, std, 1))
        return self

    def score_samples(self, inputs):
        scores = np.abs(inputs - self.center) / self.scale
        top = max(1, scores.shape[1] // 10)
        return np.partition(scores, scores.shape[1] - top, axis=1)[:, -top:].mean(axis=1)


def baselines(seed):
    return {
        "dummy": DummyClassifier(strategy="prior"),
        "robust_z": RobustZ(),
        "logistic": LogisticRegression(class_weight="balanced", max_iter=400, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=100, max_depth=14, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=seed, n_jobs=6),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=31, min_samples_leaf=30, early_stopping=False,
            class_weight="balanced", random_state=seed),
        "isolation_forest": IsolationForest(n_estimators=100, max_samples=256, n_jobs=6,
                                            random_state=seed),
    }


def load_prepared(prepared):
    manifest = json.loads((prepared / "split.json").read_text(encoding="utf-8"))
    assert_isolation(manifest["split"])
    return manifest


def read_windows(prepared, partition, length, columns):
    return pd.read_parquet(prepared / f"{partition}-{length}.parquet", columns=[*METADATA, *columns])


def score(model, name, features):
    if name == "robust_z":
        return model.score_samples(features)
    if name == "isolation_forest":
        return -model.score_samples(features)
    return model.predict_proba(features)[:, 1]


def draw_training(frame, cfg, normal_only):
    y = frame["label"]
    eligible = frame[y.eq(0) if normal_only else y.ge(0)]
    if len(eligible) > cfg["max_fit_windows"]:
        eligible = eligible.sample(cfg["max_fit_windows"], random_state=cfg["seed"])
    if eligible.empty or (not normal_only and eligible["label"].nunique() != 2):
        raise ValueError("Insufficient labeled training windows")
    return eligible


def git_revision():
    found = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else None


def relative_reference(target, root):
    try:
        return Path(os.path.relpath(target.resolve(), root.resolve())).as_posix()
    except ValueError:  # Windows paths on different drives have no relative representation.
        return target.resolve().as_posix()


def prepared_for(run, info):
    path = Path(info["prepared"])
    return path if path.is_absolute() else (run / path).resolve()


def train(prepared, results, model_filter=None, window_filter=None):
    manifest = load_prepared(prepared)
    cfg = manifest["config"]
    columns = manifest["feature_columns"]
    sources = [Path(__file__), Path(__file__).with_name("evaluation.py")]
    signature = hashlib.sha256((prepared / "split.json").read_bytes() +
                               b"".join(path.read_bytes() for path in sources))
    # Every requested model in this run shares the exact prepared inventory.
    for partition in ("train", "validation", "test"):
        for length in cfg["window_lengths"]:
            with (prepared / f"{partition}-{length}.parquet").open("rb") as stream:
                signature.update(hashlib.file_digest(stream, "sha256").digest())
    lock = Path.cwd() / "uv.lock"
    if lock.exists():
        signature.update(lock.read_bytes())
    signature = signature.hexdigest()
    models = [model_filter] if model_filter else cfg["models"]
    windows = [window_filter] if window_filter else cfg["window_lengths"]
    if set(windows) - set(cfg["window_lengths"]) or set(models) - set(cfg["models"]):
        raise ValueError("Requested model or window is absent from the experiment settings")
    run = results / "experiments" / signature[:16]
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "run.json").exists():
        write_json(run / "run.json", {"signature": signature, "prepared": relative_reference(prepared, run),
                                     "dataset_version": manifest["version"], "upstream_commit": manifest["upstream_commit"],
                                     "audit_sha256": manifest["audit_sha256"], "git_commit": git_revision(),
                                     "source_hashes": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                       for path in sources},
                                     "mode": "real_only", "config": cfg,
                                     "split": manifest["split"]})
    for length in windows:
        estimators = baselines(cfg["seed"])
        pending = [name for name in models if not (
            (run / f"{length}-{name}.json").is_file() and
            (results / "models" / run.name / f"{length}-{name}.joblib").is_file()
        )]
        if not pending:
            continue
        train_frame = read_windows(prepared, "train", length, columns)
        validation = read_windows(prepared, "validation", length, columns)
        for name in pending:
            tag = f"{length}-{name}"
            started = datetime.now(timezone.utc)
            try:
                fit_baseline(run, results, manifest, train_frame, validation,
                             estimators[name], name, length, tag, started)
            except Exception as error:
                stamp = started.strftime("%Y%m%dT%H%M%S%fZ")
                write_json(run / "failures" / f"{tag}-{stamp}.json", {
                    "experiment": tag, "started_utc": started.isoformat(), "error": repr(error)
                })
                raise
    return run


def fit_baseline(run, results, manifest, train_frame, validation, estimator, name, length, tag, started):
    cfg = manifest["config"]
    columns = manifest["feature_columns"]
    normal_only = name in {"robust_z", "isolation_forest"}
    subset = draw_training(train_frame, cfg, normal_only)
    preprocess = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               StandardScaler()) if name == "logistic" else SimpleImputer(
                                   strategy="median", keep_empty_features=True)
    with threadpool_limits(limits=4):
        start = time.perf_counter()
        inputs = preprocess.fit_transform(subset[columns])
        if normal_only:
            estimator.fit(inputs)
        else:
            estimator.fit(inputs, subset["label"].to_numpy())
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        scores = score(estimator, name, preprocess.transform(validation[columns]))
        infer_seconds = time.perf_counter() - start
    validation_scores = validation[METADATA].assign(score=scores)
    threshold = select_threshold(validation_scores["label"].to_numpy(), scores)
    persist = select_persistence(validation_scores, manifest["split"]["validation"], threshold,
                                 cfg["step_seconds"], cfg["alarm_persistence"])
    validation_events, _, _ = event_metrics(validation_scores, manifest["split"]["validation"],
                                            threshold, cfg["step_seconds"], persist)
    model_dir = results / "models" / run.name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{tag}.joblib"
    temp = model_path.with_suffix(".tmp")
    joblib.dump({"estimator": estimator, "preprocessor": preprocess}, temp, compress=3)
    temp.replace(model_path)
    record = {
        "model": name, "length_seconds": length, "window_step_seconds": cfg["step_seconds"],
        "started_utc": started.isoformat(), "normal_only_fit": normal_only,
        "fit_windows": int(len(subset)), "fit_normal": int(subset["label"].eq(0).sum()),
        "fit_anomaly": int(subset["label"].eq(1).sum()), "train_source": "real",
        "fit_seconds": fit_seconds, "validation_infer_seconds": infer_seconds,
        "model_bytes": model_path.stat().st_size, "model_path": relative_reference(model_path, run),
        "parameters": estimator.get_params() if hasattr(estimator, "get_params") else {
            "center": "median", "scale": "1.4826 * MAD, std/one fallback", "aggregation": "top decile mean"
        },
        "threshold_rule": "maximum validation window F1, ties to highest threshold",
        "persistence_rule": "maximize validation event recall/(1 + normal false alarms per hour)",
        "threshold": threshold, "persistence_windows": persist,
        "validation_windows": binary_metrics(validation["label"].to_numpy(), scores, threshold),
        "validation_events": validation_events,
    }
    write_json(run / f"{tag}.json", record)
    print(f"Fit {tag}: {fit_seconds:.2f}s; threshold/persistence locked", flush=True)


def evaluate(run, results):
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    prepared = prepared_for(run, info)
    manifest = load_prepared(prepared)
    cfg = manifest["config"]
    columns = manifest["feature_columns"]
    test = manifest["split"]["test"]
    target = results / "metrics" / run.name
    predicted = results / "predictions" / run.name
    predicted.mkdir(parents=True, exist_ok=True)
    test_frames = {}
    for config in sorted(run.glob("[0-9]*.json")):
        metrics_file = target / config.name
        if (metrics_file.is_file() and
                (target / "events" / config.name).is_file() and
                (predicted / config.with_suffix(".parquet").name).is_file()):
            continue
        record = json.loads(config.read_text(encoding="utf-8"))
        length = record["length_seconds"]
        if length not in test_frames:
            test_frames[length] = read_windows(prepared, "test", length, columns)
        frame = test_frames[length]
        model_path = Path(record["model_path"])
        model = joblib.load(model_path if model_path.is_absolute() else (run / model_path).resolve())
        with threadpool_limits(limits=4):
            start = time.perf_counter()
            scores = score(model["estimator"], record["model"],
                           model["preprocessor"].transform(frame[columns]))
            elapsed = time.perf_counter() - start
        scored = frame[METADATA].assign(score=scores)
        threshold, persistence = record["threshold"], record["persistence_windows"]
        events, cases, annotated = event_metrics(scored, test, threshold, cfg["step_seconds"],
                                                 persistence, include_windows=True)
        missing = frame[[name for name in columns if name.endswith("__missing")]].mean(axis=1).to_numpy()
        slices = {"missing_at_most_25_percent": missing <= 0.25, "missing_above_25_percent": missing > 0.25}
        labels = scored["label"].to_numpy()
        if annotated is not None:
            pred_path = predicted / config.with_suffix(".parquet").name
            temp = pred_path.with_suffix(".tmp")
            annotated.to_parquet(temp, index=False)
            temp.replace(pred_path)
        write_json(target / "events" / config.name, cases)
        write_json(metrics_file, {
            **record, "experiment_id": f"{run.name}/{config.stem}", "test_infer_seconds": elapsed,
            "evaluated_utc": datetime.now(timezone.utc).isoformat(), "test_wells": sorted({i["well"] for i in test}),
            "test_windows": binary_metrics(labels, scores, threshold),
            "test_events": events, "per_well": per_well(scored, test, threshold, cfg["step_seconds"], persistence),
            "by_missingness": {name: binary_metrics(labels[mask], scores[mask], threshold)
                               for name, mask in slices.items()},
        })
        print(f"Evaluated {config.stem}: {elapsed:.2f}s scoring", flush=True)
    return target

"""Binary-window and timestamp-based event metrics."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def binary_metrics(labels, scores, threshold):
    known = labels >= 0
    y, s = labels[known], scores[known]
    prediction = s >= threshold
    tn, fp, fn, tp = (
        (int(n) for n in confusion_matrix(y, prediction, labels=[0, 1]).ravel())
        if len(y) else (0, 0, 0, 0)
    )
    positive, negative = tp + fn, tn + fp
    both = bool(positive and negative)
    recall = divide(tp, positive)
    specificity = divide(tn, negative)
    if both:
        precision_curve, recall_curve, _ = precision_recall_curve(y, s)
        pr_auc = float(auc(recall_curve, precision_curve))
    else:
        pr_auc = None
    return {
        "labeled_windows": len(y), "unlabeled_windows": int((~known).sum()),
        "positive_windows": positive, "negative_windows": negative,
        "predicted_positive_windows": tp + fp, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": divide(tp, tp + fp), "recall": recall,
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "accuracy": divide(tp + tn, len(y)),
        "false_positive_rate": divide(fp, negative), "false_negative_rate": divide(fn, positive),
        "pr_auc": pr_auc, "average_precision": float(average_precision_score(y, s)) if both else None,
        "roc_auc": float(roc_auc_score(y, s)) if both else None,
    }


def alarm_runs(times, high, step, persistence):
    """An alarm starts at the kth consecutive exceedance in one segment."""
    alarms = np.zeros(len(times), dtype=bool)
    triggers = []
    run = 0
    for index, is_high in enumerate(high):
        if index and times[index] - times[index - 1] != step:
            run = 0
        run = run + 1 if is_high else 0
        if run == persistence:
            triggers.append(index)
        alarms[index] = run >= persistence
    return alarms, np.asarray(triggers, dtype=int)


def event_metrics(frame, instances, threshold, step, persistence, include_windows=False):
    group = {key: value.sort_values("timestamp") for key, value in frame.groupby("instance", sort=False)}
    output = []
    window_frames = []
    for item in instances:
        instance = item["path"]
        alarm_times, durations, delay = [], [], None
        false = before = unknown = 0
        first = None
        seconds = item["phases"].get("normal", 0)
        normal_windows = windows = positive_windows = 0
        if instance in group:
            part = group[instance]
            times = part["timestamp"].to_numpy(dtype="datetime64[ns]")
            labels = part["label"].to_numpy()
            scores = part["score"].to_numpy()
            windows = len(part)
            normal_windows = int((labels == 0).sum())
            positive_windows = int((labels == 1).sum())
            indexes = times.astype("int64") // 1_000_000_000
            alarms, triggers = alarm_runs(indexes, scores >= threshold, step, persistence)
            false = int((labels[triggers] == 0).sum())
            unknown = int((labels[triggers] < 0).sum())
            onset = np.datetime64(item["onset"], "ns") if item["onset"] else None
            for start in triggers:
                end = start
                while end + 1 < len(alarms) and alarms[end + 1] and indexes[end + 1] - indexes[end] == step:
                    end += 1
                durations.append(int(indexes[end] - indexes[start] + step))
                alarm_times.append(pd.Timestamp(times[start]).isoformat())
                if onset is not None and times[start] < onset and labels[start] == 0:
                    before += 1
                if onset is not None and times[start] >= onset and labels[start] == 1 and first is None:
                    first = pd.Timestamp(times[start]).isoformat()
                    delay = float((times[start] - onset) / np.timedelta64(1, "s"))
            if include_windows:
                flagged = part.assign(alarm=alarms, trigger=False)
                flagged.iloc[triggers, flagged.columns.get_loc("trigger")] = True
                window_frames.append(flagged)
        output.append({
            "instance": instance, "well": item["well"], "event": item["event"],
            "onset": item["onset"], "steady_onset": item["steady_onset"],
            "detected": first is not None, "first_valid_alarm": first, "delay_seconds": delay,
            "normal_seconds": seconds, "normal_windows": normal_windows,
            "windows": windows, "positive_windows": positive_windows,
            "normal_false_alarms": false, "normal_pre_onset_alarms": before,
            "unlabeled_alarms": unknown, "alarm_durations_seconds": durations, "alarm_times": alarm_times,
        })
    evaluated = [item for item in output if item["onset"] is not None]
    detected = [item for item in evaluated if item["detected"]]
    delays = [item["delay_seconds"] for item in detected]
    false = sum(item["normal_false_alarms"] for item in output)
    normal_seconds = sum(item["normal_seconds"] for item in output)
    durations = [duration for item in output for duration in item["alarm_durations_seconds"]]
    totals = {
        "events": len(evaluated), "detected_events": len(detected),
        "missed_events": len(evaluated) - len(detected),
        "events_without_scored_positive_window": sum(item["positive_windows"] == 0 for item in evaluated),
        "event_recall": divide(len(detected), len(evaluated)),
        "normal_false_alarms": false, "normal_seconds": normal_seconds,
        "normal_scored_windows": sum(item["normal_windows"] for item in output),
        "false_alarms_per_normal_hour": divide(3600 * false, normal_seconds),
        "pre_onset_false_alarms": sum(item["normal_pre_onset_alarms"] for item in output),
        "unlabeled_alarms": sum(item["unlabeled_alarms"] for item in output),
        "delay_n": len(delays), "median_delay_s": float(np.median(delays)) if delays else None,
        "p90_delay_s": float(np.quantile(delays, 0.90)) if delays else None,
        "alarm_runs": len(durations),
        "median_alarm_duration_s": float(np.median(durations)) if durations else None,
    }
    annotated = pd.concat(window_frames, ignore_index=True) if window_frames else None
    return totals, output, annotated


def select_threshold(labels, scores):
    known = labels >= 0
    used = labels[known]
    if len(np.unique(used)) != 2:
        raise ValueError("Validation windows must contain both classes for threshold selection")
    precision, recall, thresholds = precision_recall_curve(used, scores[known])
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(thresholds)), where=precision[:-1] + recall[:-1] > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def select_persistence(frame, instances, threshold, step, candidates):
    ranking = []
    for count in candidates:
        totals, _, _ = event_metrics(frame, instances, threshold, step, count)
        # One score for event sensitivity and the normal alarm burden.
        event_recall = totals["event_recall"] or 0
        false_rate = totals["false_alarms_per_normal_hour"] or 0
        ranking.append((event_recall / (1 + false_rate), -false_rate, -count))
    return -max(ranking)[2]


def per_well(frame, instances, threshold, step, persistence):
    indexed = defaultdict(list)
    for item in instances:
        indexed[item["well"]].append(item)
    windows = {well: part for well, part in frame.groupby("well")}
    results = {}
    for well, group in sorted(indexed.items()):
        part = windows.get(well, frame.iloc[0:0])
        stats = binary_metrics(part["label"].to_numpy(), part["score"].to_numpy(), threshold)
        alarms, _, _ = event_metrics(part, group, threshold, step, persistence)
        results[well] = {"windows": stats, "events": alarms}
    return results

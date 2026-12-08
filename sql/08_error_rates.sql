SELECT model, length_seconds, fp, negative_windows, fn, positive_windows,
       false_positive_rate, false_negative_rate, normal_false_alarms,
       normal_seconds, false_alarms_per_normal_hour, missed_events, events
FROM model_metrics
ORDER BY length_seconds, model;

SELECT model, length_seconds, precision, recall, f1, pr_auc, average_precision,
       fit_seconds, test_infer_seconds, model_bytes
FROM model_metrics
ORDER BY length_seconds, average_precision DESC NULLS LAST, model;

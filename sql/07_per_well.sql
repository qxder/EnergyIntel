WITH ranked AS (
    SELECT model, length_seconds, well, positive_windows, negative_windows,
           average_precision, event_recall,
           DENSE_RANK() OVER (PARTITION BY model, length_seconds
                              ORDER BY average_precision DESC NULLS LAST) AS well_rank
    FROM well_metrics
)
SELECT * FROM ranked ORDER BY length_seconds, model, well_rank, well;

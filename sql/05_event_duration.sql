WITH durations AS (
    SELECT i.path, i.event, i.source,
           epoch(MAX(o.timestamp) - MIN(o.timestamp)) AS observed_span_s,
           epoch(MAX(o.timestamp) FILTER (WHERE l.phase IN ('anomaly', 'transient')) -
                 MIN(o.timestamp) FILTER (WHERE l.phase IN ('anomaly', 'transient'))) AS positive_span_s
    FROM instances AS i
    JOIN observations AS o USING (filename)
    LEFT JOIN label_map AS l ON o.class = l.code
    GROUP BY i.path, i.event, i.source
)
SELECT event, source, COUNT(*) AS instances, COUNT(positive_span_s) AS labeled_events,
       MEDIAN(observed_span_s) AS median_observed_span_s,
       MEDIAN(positive_span_s) AS median_positive_span_s
FROM durations
GROUP BY event, source
ORDER BY event, source;

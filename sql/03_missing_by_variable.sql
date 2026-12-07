WITH long_values AS (
    SELECT variable, reading
    FROM observations
    UNPIVOT INCLUDE NULLS (
        reading FOR variable IN (COLUMNS(* EXCLUDE (timestamp, class, state, filename)))
    )
)
SELECT variable, COUNT(*) AS observations,
       COUNT(*) FILTER (WHERE reading IS NULL OR isnan(reading)) AS missing,
       COUNT(*) FILTER (WHERE reading IS NULL OR isnan(reading))::DOUBLE / COUNT(*) AS missing_share
FROM long_values
GROUP BY variable
ORDER BY missing_share DESC, variable;

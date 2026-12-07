WITH counts AS (
    SELECT well, COUNT(*) AS instances, SUM(rows)::BIGINT AS observations
    FROM instances
    WHERE source = 'real'
    GROUP BY well
)
SELECT well, instances, observations,
       DENSE_RANK() OVER (ORDER BY observations DESC) AS observation_rank
FROM counts
ORDER BY observation_rank, well;

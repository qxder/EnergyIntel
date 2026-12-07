SELECT l.phase, COUNT(*) AS observations,
       COUNT(*) FILTER (WHERE isfinite(o."P-TPT")) AS pressure_n,
       AVG(o."P-TPT") FILTER (WHERE isfinite(o."P-TPT")) AS mean_p_tpt_pa,
       COUNT(*) FILTER (WHERE isfinite(o."T-TPT")) AS temperature_n,
       AVG(o."T-TPT") FILTER (WHERE isfinite(o."T-TPT")) AS mean_t_tpt_c
FROM observations AS o
JOIN instances AS i USING (filename)
JOIN label_map AS l ON o.class = l.code
WHERE i.source = 'real'
GROUP BY l.phase
ORDER BY l.phase;

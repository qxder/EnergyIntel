SELECT i.event, e.event_name, i.source, COUNT(*) AS instances
FROM instances AS i
JOIN event_names AS e USING (event)
GROUP BY i.event, e.event_name, i.source
ORDER BY i.event, i.source;

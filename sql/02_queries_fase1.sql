-- Queries analíticas da Fase 1 (dados crus no PostgreSQL)

-- 1. Total de questões por matéria (evidencia classes desbalanceadas e nomes duplicados)
SELECT
    m.materia,
    COUNT(*) AS total_questoes,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_total
FROM fato_questoes f
JOIN dim_materia m ON f.materia_id = m.materia_id
GROUP BY m.materia
ORDER BY total_questoes DESC;

-- 2. Top 10 bancas/olimpíadas e % de questões com ano preenchido
SELECT
    b.banca,
    COUNT(*) AS total_questoes,
    COUNT(f.ano) AS com_ano,
    ROUND(100.0 * COUNT(f.ano) / COUNT(*), 2) AS pct_com_ano
FROM fato_questoes f
JOIN dim_banca b ON f.banca_id = b.banca_id
GROUP BY b.banca
ORDER BY total_questoes DESC
LIMIT 10;

-- 3. Questões sem lema associado
SELECT
    COUNT(*) AS total_sem_lema
FROM fato_questoes
WHERE lema_codigo IS NULL;

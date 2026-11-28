-- Query 1: Quarter-over-Quarter Credit Deterioration & NLP Risk Drift (Window Functions + QUALIFY)
WITH risk_trends AS (
    SELECT
        f.ticker,
        c.sector,
        f.period_end,
        f.altman_z,
        LAG(f.altman_z) OVER (PARTITION BY f.ticker ORDER BY f.period_end) AS prev_altman_z,
        f.interest_coverage,
        r.finbert_distress_prob,
        r.risk_factor_drift,
        (f.altman_z - LAG(f.altman_z) OVER (PARTITION BY f.ticker ORDER BY f.period_end)) AS z_score_delta
    FROM `nexus_risk.fact_financial_quarterly` f
    JOIN `nexus_risk.dim_company` c ON f.ticker = c.ticker
    LEFT JOIN `nexus_risk.fact_risk_predictions` r
        ON f.ticker = r.ticker AND f.period_end = r.period_end
)
SELECT
    ticker,
    sector,
    period_end,
    ROUND(altman_z, 3) AS altman_z,
    ROUND(z_score_delta, 3) AS qoq_z_delta,
    ROUND(finbert_distress_prob, 4) AS nlp_distress_prob,
    ROUND(risk_factor_drift, 4) AS item1a_semantic_drift
FROM risk_trends
WHERE z_score_delta < -0.5 AND finbert_distress_prob > 0.65
QUALIFY ROW_NUMBER() OVER (PARTITION BY sector ORDER BY z_score_delta ASC) <= 5;


-- Query 2: Macro-Regime Cohort Distress Rate Analysis
SELECT
    m.macro_regime,
    c.sector,
    COUNT(DISTINCT f.ticker) AS active_firms,
    SUM(f.distress_event) AS distress_events,
    ROUND(SAFE_DIVIDE(SUM(f.distress_event), COUNT(*)) * 100, 2) AS distress_rate_pct,
    ROUND(AVG(f.interest_coverage), 2) AS avg_interest_coverage
FROM `nexus_risk.fact_financial_quarterly` f
JOIN `nexus_risk.dim_macro_quarter` m ON f.period_end = m.period_end
JOIN `nexus_risk.dim_company` c ON f.ticker = c.ticker
GROUP BY m.macro_regime, c.sector
ORDER BY distress_rate_pct DESC;


-- Query 3: Portfolio Expected Credit Loss (ECL) & Supply-Chain Contagion Amplification
SELECT
    c.sector,
    COUNT(DISTINCT r.ticker) AS issuers,
    ROUND(SUM(r.standalone_pd_12m * r.loss_given_default * r.exposure_at_default_usd) / 1e6, 2) AS standalone_ecl_millions,
    ROUND(SUM(r.contagion_adjusted_pd_12m * r.loss_given_default * r.exposure_at_default_usd) / 1e6, 2) AS contagion_ecl_millions,
    ROUND(
        SUM((r.contagion_adjusted_pd_12m - r.standalone_pd_12m) * r.loss_given_default * r.exposure_at_default_usd) / 1e6,
        2
    ) AS network_contagion_var_millions
FROM `nexus_risk.fact_risk_predictions` r
JOIN `nexus_risk.dim_company` c ON r.ticker = c.ticker
GROUP BY c.sector
ORDER BY network_contagion_var_millions DESC;
-- NexusRisk BigQuery Kimball Star Schema (Partitioned & Clustered)

CREATE SCHEMA IF NOT EXISTS `nexus_risk`;

-- Dimension 1: Company Master
CREATE OR REPLACE TABLE `nexus_risk.dim_company` (
    ticker STRING NOT NULL,
    company_name STRING,
    sector STRING,
    sp_rating STRING,
    is_investment_grade BOOL
)
CLUSTER BY sector, ticker;

-- Dimension 2: Macroeconomic Regime Calendar
CREATE OR REPLACE TABLE `nexus_risk.dim_macro_quarter` (
    period_end DATE NOT NULL,
    fed_funds_rate FLOAT64,
    yield_curve_10y2y FLOAT64,
    hy_credit_spread FLOAT64,
    unemployment_rate FLOAT64,
    macro_regime STRING
)
PARTITION BY DATE_TRUNC(period_end, YEAR);

-- Dimension 3: Supply-Chain Dependency Graph Edges
CREATE OR REPLACE TABLE `nexus_risk.dim_supply_edge` (
    supplier_ticker STRING NOT NULL,
    customer_ticker STRING NOT NULL,
    revenue_dependency FLOAT64,
    evidence_snippet STRING
)
CLUSTER BY supplier_ticker, customer_ticker;

-- Fact 1: Quarterly Financial & Credit Distress Ratios
CREATE OR REPLACE TABLE `nexus_risk.fact_financial_quarterly` (
    ticker STRING NOT NULL,
    period_end DATE NOT NULL,
    assets FLOAT64,
    liabilities FLOAT64,
    long_term_debt FLOAT64,
    current_ratio FLOAT64,
    debt_to_assets FLOAT64,
    interest_coverage FLOAT64,
    roa FLOAT64,
    altman_z FLOAT64,
    distress_event INT64 -- 1 if downgraded to junk (BB+ or below) or default within 4 quarters
)
PARTITION BY DATE_TRUNC(period_end, YEAR)
CLUSTER BY ticker;

-- Fact 2: Fine-Tuned FinBERT NLP Risk Signals & Model Predictions
CREATE OR REPLACE TABLE `nexus_risk.fact_risk_predictions` (
    ticker STRING NOT NULL,
    period_end DATE NOT NULL,
    finbert_distress_prob FLOAT64,
    risk_factor_drift FLOAT64,
    standalone_pd_12m FLOAT64,
    contagion_adjusted_pd_12m FLOAT64,
    exposure_at_default_usd FLOAT64,
    loss_given_default FLOAT64
)
PARTITION BY DATE_TRUNC(period_end, YEAR)
CLUSTER BY ticker;
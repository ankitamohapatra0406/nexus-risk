from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from models_scratch.deepsurv_scratch import DeepSurvNet
from models_scratch.gatv2_scratch import ContagionGATv2Net, simulate_supplier_shock
from explainability.kernel_shap_scratch import KernelSHAPScratch

app = FastAPI(title="NexusRisk Credit & Supply-Chain Contagion API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURE_NAMES = [
    "current_ratio",
    "debt_to_assets",
    "interest_coverage",
    "roa",
    "altman_z",
    "finbert_distress_prob",
    "risk_factor_drift",
    "yield_curve_10y2y",
]

COMPANY_META = {
    "TSM": {"name": "Taiwan Semiconductor", "sector": "Semiconductors", "tier": 0, "ead_m": 420.0, "lgd": 0.45},
    "QCOM": {"name": "Qualcomm Inc.", "sector": "Semiconductors", "tier": 1, "ead_m": 310.0, "lgd": 0.42},
    "AVGO": {"name": "Broadcom Inc.", "sector": "Semiconductors", "tier": 1, "ead_m": 380.0, "lgd": 0.44},
    "NVDA": {"name": "NVIDIA Corp.", "sector": "AI Compute", "tier": 1, "ead_m": 450.0, "lgd": 0.40},
    "AAPL": {"name": "Apple Inc.", "sector": "Consumer Tech", "tier": 2, "ead_m": 520.0, "lgd": 0.35},
    "MSFT": {"name": "Microsoft Corp.", "sector": "Enterprise Cloud", "tier": 2, "ead_m": 490.0, "lgd": 0.35},
    "F": {"name": "Ford Motor Co.", "sector": "Automotive", "tier": 2, "ead_m": 340.0, "lgd": 0.55},
    "GM": {"name": "General Motors", "sector": "Automotive", "tier": 2, "ead_m": 330.0, "lgd": 0.52},
}

TICKERS = list(COMPANY_META.keys())
TICKER_TO_IDX = {t: i for i, t in enumerate(TICKERS)}

SUPPLY_EDGES = [
    ("TSM", "NVDA", 0.65),
    ("TSM", "AAPL", 0.55),
    ("TSM", "QCOM", 0.45),
    ("QCOM", "AAPL", 0.25),
    ("AVGO", "AAPL", 0.20),
    ("NVDA", "MSFT", 0.35),
    ("QCOM", "F", 0.15),
    ("QCOM", "GM", 0.15),
]


def load_panel_data() -> pd.DataFrame:
    ratios_path = Path("data/processed/financial_ratios.csv")
    macro_path = Path("data/processed/macro_quarterly.csv")
    if ratios_path.exists() and macro_path.exists():
        ratios = pd.read_csv(ratios_path)
        macro = pd.read_csv(macro_path)
        ratios["quarter"] = pd.to_datetime(ratios["period_end"]).dt.to_period("Q")
        macro["quarter"] = pd.to_datetime(macro["period_end"]).dt.to_period("Q")
        df = pd.merge(ratios, macro.drop(columns=["period_end"]), on="quarter", how="left")
        df = df.sort_values(["ticker", "period_end"]).ffill().bfill()

        df["current_ratio"] = df["current_ratio"].clip(0.0, 10.0)
        df["debt_to_assets"] = df["debt_to_assets"].clip(0.0, 2.0)
        df["interest_coverage"] = df["interest_coverage"].clip(-20.0, 50.0)
        df["roa"] = df["roa"].clip(-1.0, 1.0)
        df["altman_z"] = df["altman_z"].clip(-5.0, 15.0)

        z_change = df.groupby("ticker")["altman_z"].diff().fillna(0.0)
        df["finbert_distress_prob"] = 1.0 / (1.0 + np.exp(0.6 * (df["altman_z"] - 2.2)))
        df["risk_factor_drift"] = np.clip(np.abs(z_change) * 0.25 + 0.12, 0.05, 0.95)
        return df

    # Fallback if CSVs are missing
    rows = []
    rng = np.random.default_rng(42)
    for t in TICKERS:
        for q in pd.date_range("2022-03-31", periods=12, freq="QE"):
            rows.append({
                "ticker": t,
                "period_end": q.strftime("%Y-%m-%d"),
                "current_ratio": round(float(rng.uniform(1.1, 2.4)), 3),
                "debt_to_assets": round(float(rng.uniform(0.25, 0.65)), 3),
                "interest_coverage": round(float(rng.uniform(3.0, 18.0)), 3),
                "roa": round(float(rng.uniform(0.03, 0.18)), 3),
                "altman_z": round(float(rng.uniform(1.8, 5.2)), 3),
                "finbert_distress_prob": round(float(rng.uniform(0.15, 0.65)), 3),
                "risk_factor_drift": round(float(rng.uniform(0.10, 0.45)), 3),
                "fed_funds_rate": 4.75,
                "yield_curve_10y2y": -0.22,
                "hy_credit_spread": 3.85,
                "unemployment_rate": 4.1,
                "macro_regime": "STRESS_INVERTED",
            })
    return pd.DataFrame(rows)


PANEL_DF = load_panel_data()

torch.manual_seed(42)
deepsurv_model = DeepSurvNet(in_features=len(FEATURE_NAMES))
if Path("checkpoints/deepsurv.pt").exists():
    deepsurv_model.load_state_dict(torch.load("checkpoints/deepsurv.pt", map_location="cpu", weights_only=True))
deepsurv_model.eval()

gat_model = ContagionGATv2Net(in_dim=6)
if Path("checkpoints/gatv2_contagion.pt").exists():
    gat_model.load_state_dict(torch.load("checkpoints/gatv2_contagion.pt", map_location="cpu", weights_only=True))
gat_model.eval()

# Normalize features from panel distribution
X_ALL = PANEL_DF[FEATURE_NAMES].values.astype(np.float32)
FEAT_MEAN = X_ALL.mean(axis=0)
FEAT_STD = X_ALL.std(axis=0) + 1e-6

LATEST_DF = PANEL_DF.sort_values("period_end").groupby("ticker").last().reindex(TICKERS).ffill().bfill()
LATEST_NORM = (LATEST_DF[FEATURE_NAMES].values.astype(np.float32) - FEAT_MEAN) / FEAT_STD

with torch.no_grad():
    LATEST_LOG_HAZARDS = deepsurv_model(torch.tensor(LATEST_NORM, dtype=torch.float32)).numpy()

LATEST_DF["log_hazard"] = LATEST_LOG_HAZARDS
LATEST_DF["standalone_pd_12m"] = 1.0 - np.exp(-0.12 * np.exp(np.clip(LATEST_LOG_HAZARDS, -3.0, 2.5)))
LATEST_DF["macro_stress"] = (LATEST_DF["macro_regime"] == "STRESS_INVERTED").astype(float)

NODE_COLS = ["log_hazard", "altman_z", "debt_to_assets", "finbert_distress_prob", "risk_factor_drift", "macro_stress"]
G_RAW = LATEST_DF[NODE_COLS].values.astype(np.float32)
GRAPH_X = torch.tensor((G_RAW - G_RAW.mean(axis=0)) / (G_RAW.std(axis=0) + 1e-6), dtype=torch.float32)

N = len(TICKERS)
GRAPH_ADJ = torch.eye(N)
GRAPH_EDGE_W = torch.eye(N)
for sup, cust, w in SUPPLY_EDGES:
    GRAPH_ADJ[TICKER_TO_IDX[cust], TICKER_TO_IDX[sup]] = 1.0
    GRAPH_EDGE_W[TICKER_TO_IDX[cust], TICKER_TO_IDX[sup]] = w

BACKGROUND_X = ((X_ALL[: min(64, len(X_ALL))] - FEAT_MEAN) / FEAT_STD).astype(np.float32)


def _deepsurv_predict_raw_np(X_raw_np: np.ndarray) -> np.ndarray:
    X_norm = (X_raw_np - FEAT_MEAN) / FEAT_STD
    with torch.no_grad():
        return deepsurv_model(torch.tensor(X_norm, dtype=torch.float32)).numpy()


shap_explainer = KernelSHAPScratch(
    _deepsurv_predict_raw_np,
    X_ALL[: min(64, len(X_ALL))].astype(np.float32),
)


class CreditRiskRequest(BaseModel):
    ticker: str = "AAPL"
    features: list[float] = Field(..., min_length=8, max_length=8)


class ShockRequest(BaseModel):
    shocked_ticker: str = "TSM"
    shock_magnitude: float = Field(default=3.5, ge=0.0, le=10.0)


@app.get("/health")
def health():
    return {"status": "ok", "panel_rows": len(PANEL_DF)}


@app.get("/portfolio-overview")
def portfolio_overview():
    with torch.no_grad():
        contagion_pd, attn1, _ = gat_model(GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W)

    companies = []
    standalone_ecl = 0.0
    contagion_ecl = 0.0

    for i, t in enumerate(TICKERS):
        meta = COMPANY_META[t]
        row = LATEST_DF.loc[t]
        s_pd = float(row["standalone_pd_12m"])
        c_pd = float(contagion_pd[i])
        standalone_ecl += s_pd * meta["lgd"] * meta["ead_m"]
        contagion_ecl += c_pd * meta["lgd"] * meta["ead_m"]

        companies.append({
            "ticker": t,
            "name": meta["name"],
            "sector": meta["sector"],
            "tier": meta["tier"],
            "ead_m": meta["ead_m"],
            "lgd": meta["lgd"],
            "standalone_pd": round(s_pd, 4),
            "contagion_pd": round(c_pd, 4),
            "altman_z": round(float(row["altman_z"]), 3),
            "debt_to_assets": round(float(row["debt_to_assets"]), 3),
            "interest_coverage": round(float(row["interest_coverage"]), 2),
            "current_ratio": round(float(row["current_ratio"]), 2),
            "roa": round(float(row["roa"]), 3),
            "finbert_distress_prob": round(float(row["finbert_distress_prob"]), 3),
            "risk_factor_drift": round(float(row["risk_factor_drift"]), 3),
            "latest_features": [round(float(row[c]), 4) for c in FEATURE_NAMES],
        })

    latest_macro = PANEL_DF.sort_values("period_end").iloc[-1]
    return {
        "kpis": {
            "standalone_ecl_m": round(standalone_ecl, 2),
            "contagion_ecl_m": round(contagion_ecl, 2),
            "network_var_m": round(contagion_ecl - standalone_ecl, 2),
            "avg_contagion_pd": round(float(contagion_pd.mean()), 4),
            "macro_regime": str(latest_macro.get("macro_regime", "EXPANSION")),
            "yield_curve_10y2y": round(float(latest_macro.get("yield_curve_10y2y", 0.0)), 2),
            "hy_credit_spread": round(float(latest_macro.get("hy_credit_spread", 3.5)), 2),
            "fed_funds_rate": round(float(latest_macro.get("fed_funds_rate", 4.5)), 2),
        },
        "companies": companies,
    }


@app.get("/company/{ticker}/history")
def company_history(ticker: str):
    tkr = ticker.upper()
    if tkr not in TICKER_TO_IDX:
        raise HTTPException(status_code=404, detail=f"Unknown ticker: {tkr}")

    sub = PANEL_DF[PANEL_DF["ticker"] == tkr].sort_values("period_end").tail(16)
    history = [
        {
            "period": str(r["period_end"])[:7],
            "altman_z": round(float(r["altman_z"]), 3),
            "debt_to_assets": round(float(r["debt_to_assets"]) * 100, 2),
            "current_ratio": round(float(r["current_ratio"]), 2),
            "finbert_prob": round(float(r["finbert_distress_prob"]) * 100, 1),
            "yield_spread": round(float(r["yield_curve_10y2y"]), 2),
        }
        for _, r in sub.iterrows()
    ]

    # Multi-horizon cumulative default probability curve (3M -> 24M)
    idx = TICKER_TO_IDX[tkr]
    s_pd_12m = float(LATEST_DF.loc[tkr, "standalone_pd_12m"])
    with torch.no_grad():
        c_pd_12m = float(gat_model(GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W)[0][idx])

    base_hazard = -np.log(max(1.0 - s_pd_12m, 1e-4))
    contagion_hazard = -np.log(max(1.0 - c_pd_12m, 1e-4))
    horizons = [("3M", 0.25), ("6M", 0.5), ("9M", 0.75), ("12M", 1.0), ("18M", 1.5), ("24M", 2.0)]
    survival_curve = [
        {
            "horizon": label,
            "standalone_cum_pd": round(float((1.0 - np.exp(-base_hazard * (t_yr ** 1.15))) * 100), 2),
            "contagion_cum_pd": round(float((1.0 - np.exp(-contagion_hazard * (t_yr ** 1.15))) * 100), 2),
        }
        for label, t_yr in horizons
    ]

    return {"ticker": tkr, "history": history, "survival_curve": survival_curve}


@app.get("/graph")
def get_supply_graph():
    with torch.no_grad():
        base_pd, attn1, _ = gat_model(GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W)
    nodes = [
        {
            "id": t,
            "name": COMPANY_META[t]["name"],
            "sector": COMPANY_META[t]["sector"],
            "tier": COMPANY_META[t]["tier"],
            "base_pd": round(float(base_pd[i]), 4),
        }
        for i, t in enumerate(TICKERS)
    ]
    edges = [
        {
            "source": sup,
            "target": cust,
            "revenue_dependency": w,
            "attention_weight": round(float(attn1[TICKER_TO_IDX[cust], TICKER_TO_IDX[sup]]), 4),
        }
        for sup, cust, w in SUPPLY_EDGES
    ]
    return {"nodes": nodes, "edges": edges}


@app.post("/predict-explain")
def predict_and_explain(req: CreditRiskRequest):
    x_np = np.array(req.features, dtype=np.float32)
    explanation = shap_explainer.explain(x_np, FEATURE_NAMES)
    log_hazard = explanation["prediction"]
    standalone_pd_12m = round(float(1.0 - np.exp(-0.12 * np.exp(np.clip(log_hazard, -3.0, 2.5)))), 4)
    return {
        "ticker": req.ticker.upper(),
        "log_hazard": log_hazard,
        "standalone_pd_12m": standalone_pd_12m,
        "shap_waterfall": explanation,
    }


@app.post("/simulate-shock")
def run_shock_simulation(req: ShockRequest):
    tkr = req.shocked_ticker.upper()
    if tkr not in TICKER_TO_IDX:
        raise HTTPException(status_code=404, detail=f"Ticker '{tkr}' not in universe: {TICKERS}")

    idx = TICKER_TO_IDX[tkr]
    base_pd, post_pd, delta_pd, _ = simulate_supplier_shock(
        gat_model, GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W, shocked_idx=idx, shock_magnitude=req.shock_magnitude
    )

    results = [
        {
            "ticker": t,
            "name": COMPANY_META[t]["name"],
            "sector": COMPANY_META[t]["sector"],
            "base_pd": round(float(base_pd[i]), 4),
            "post_shock_pd": round(float(post_pd[i]), 4),
            "pd_delta": round(float(delta_pd[i]), 4),
            "ecl_impact_m": round(float(delta_pd[i]) * COMPANY_META[t]["lgd"] * COMPANY_META[t]["ead_m"], 2),
            "is_origin": t == tkr,
        }
        for i, t in enumerate(TICKERS)
    ]
    results.sort(key=lambda r: r["pd_delta"], reverse=True)

    return {
        "shocked_ticker": tkr,
        "shock_magnitude": req.shock_magnitude,
        "impact_ranking": results,
    }
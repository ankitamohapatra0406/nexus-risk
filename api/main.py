from pathlib import Path
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from models_scratch.deepsurv_scratch import DeepSurvNet
from models_scratch.gatv2_scratch import ContagionGATv2Net, simulate_supplier_shock
from explainability.kernel_shap_scratch import KernelSHAPScratch

app = FastAPI(title="NexusRisk Credit & Supply-Chain Contagion API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Feature & Supply-Chain Universe State ---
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

TICKERS = ["TSM", "QCOM", "AVGO", "NVDA", "AAPL", "MSFT", "F", "GM"]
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

# Load trained checkpoints (or initialize deterministically if not yet trained)
torch.manual_seed(42)
deepsurv_model = DeepSurvNet(in_features=len(FEATURE_NAMES))
if Path("checkpoints/deepsurv.pt").exists():
    deepsurv_model.load_state_dict(torch.load("checkpoints/deepsurv.pt", map_location="cpu", weights_only=True))
deepsurv_model.eval()

gat_model = ContagionGATv2Net(in_dim=6)
if Path("checkpoints/gatv2_contagion.pt").exists():
    gat_model.load_state_dict(torch.load("checkpoints/gatv2_contagion.pt", map_location="cpu", weights_only=True))
gat_model.eval()

# Build graph tensors
N = len(TICKERS)
TICKER_TO_IDX = {t: i for i, t in enumerate(TICKERS)}
GRAPH_X = torch.randn(N, 6)
GRAPH_ADJ = torch.eye(N)
GRAPH_EDGE_W = torch.eye(N)
for sup, cust, w in SUPPLY_EDGES:
    GRAPH_ADJ[TICKER_TO_IDX[cust], TICKER_TO_IDX[sup]] = 1.0
    GRAPH_EDGE_W[TICKER_TO_IDX[cust], TICKER_TO_IDX[sup]] = w

# Background matrix for KernelSHAP
BACKGROUND_X = np.random.default_rng(42).normal(0, 1, size=(64, len(FEATURE_NAMES))).astype(np.float32)


def _deepsurv_predict_np(X_np: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return deepsurv_model(torch.tensor(X_np, dtype=torch.float32)).numpy()


shap_explainer = KernelSHAPScratch(_deepsurv_predict_np, BACKGROUND_X)


# --- Pydantic Schemas ---
class CreditRiskRequest(BaseModel):
    ticker: str = "AAPL"
    features: list[float] = Field(..., min_length=8, max_length=8)


class ShockRequest(BaseModel):
    shocked_ticker: str = "TSM"
    shock_magnitude: float = Field(default=3.0, ge=0.0, le=10.0)


# --- Endpoints ---
@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": {"deepsurv": True, "gatv2": True}}


@app.get("/graph")
def get_supply_graph():
    with torch.no_grad():
        base_pd, attn1, _ = gat_model(GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W)
    nodes = [{"id": t, "base_pd": round(float(base_pd[i]), 4)} for i, t in enumerate(TICKERS)]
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
    standalone_pd_12m = round(float(1.0 - np.exp(-0.12 * np.exp(log_hazard))), 4)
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
        raise HTTPException(status_code=404, detail=f"Ticker '{tkr}' not in supply-chain universe: {TICKERS}")

    idx = TICKER_TO_IDX[tkr]
    base_pd, post_pd, delta_pd, attn1 = simulate_supplier_shock(
        gat_model, GRAPH_X, GRAPH_ADJ, GRAPH_EDGE_W, shocked_idx=idx, shock_magnitude=req.shock_magnitude
    )

    results = [
        {
            "ticker": t,
            "base_pd": round(float(base_pd[i]), 4),
            "post_shock_pd": round(float(post_pd[i]), 4),
            "pd_delta": round(float(delta_pd[i]), 4),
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
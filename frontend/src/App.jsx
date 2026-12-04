import { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const TICKERS = ["TSM", "QCOM", "AVGO", "NVDA", "AAPL", "MSFT", "F", "GM"];

const DEFAULT_FEATURES = [
  { key: "current_ratio", label: "Current Ratio", val: 1.15 },
  { key: "debt_to_assets", label: "Debt / Assets", val: 0.62 },
  { key: "interest_coverage", label: "Interest Coverage", val: 2.8 },
  { key: "roa", label: "ROA", val: 0.04 },
  { key: "altman_z", label: "Altman Z-Score", val: 1.65 },
  { key: "finbert_distress_prob", label: "FinBERT Distress Prob", val: 0.78 },
  { key: "risk_factor_drift", label: "Item 1A Drift", val: 0.42 },
  { key: "yield_curve_10y2y", label: "10Y-2Y Yield Spread", val: -0.35 },
];

export default function App() {
  const [shockedTicker, setShockedTicker] = useState("TSM");
  const [shockMag, setShockMag] = useState(3.5);
  const [shockData, setShockData] = useState(null);
  const [graphData, setGraphData] = useState({ nodes: [], edges: [] });
  const [shapData, setShapData] = useState(null);
  const [features, setFeatures] = useState(DEFAULT_FEATURES);
  const [loading, setLoading] = useState(false);

  const runSimulation = async (ticker = shockedTicker, mag = shockMag) => {
    setLoading(true);
    try {
      const [shockRes, graphRes] = await Promise.all([
        fetch(`${API_BASE}/simulate-shock`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ shocked_ticker: ticker, shock_magnitude: Number(mag) }),
        }).then((r) => r.json()),
        fetch(`${API_BASE}/graph`).then((r) => r.json()),
      ]);
      setShockData(shockRes);
      setGraphData(graphRes);
    } finally {
      setLoading(false);
    }
  };

  const runShapExplain = async () => {
    const res = await fetch(`${API_BASE}/predict-explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ticker: shockedTicker,
        features: features.map((f) => Number(f.val)),
      }),
    }).then((r) => r.json());
    setShapData(res);
  };

  useEffect(() => {
    runSimulation();
    runShapExplain();
  }, []);

  return (
    <div style={{ fontFamily: "Inter, system-ui, sans-serif", background: "#0b0f19", color: "#e5e7eb", minHeight: "100vh", padding: "24px" }}>
      <header style={{ borderBottom: "1px solid #1f2937", paddingBottom: "16px", marginBottom: "24px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: "24px", color: "#f9fafb" }}>NexusRisk — Credit & Supply-Chain Contagion War Room</h1>
          <p style={{ margin: "4px 0 0", color: "#9ca3af", fontSize: "14px" }}>
            From-Scratch PyTorch: LoRA-FinBERT · DeepSurv Cox PH · GATv2 Contagion · KernelSHAP
          </p>
        </div>
        <span style={{ background: "#111827", border: "1px solid #374151", padding: "6px 12px", borderRadius: "6px", fontSize: "12px", color: "#34d399" }}>
          API Connected: {API_BASE}
        </span>
      </header>

      {/* Top Grid: Contagion Simulator + Supply Graph Edges */}
      <div style={{ display: "grid", gridTemplateColumns: "1.3fr 1fr", gap: "20px", marginBottom: "24px" }}>
        <section style={{ background: "#111827", border: "1px solid #1f2937", borderRadius: "10px", padding: "20px" }}>
          <h2 style={{ marginTop: 0, fontSize: "18px" }}>1. GATv2 Supply-Chain Shock Simulator</h2>
          <div style={{ display: "flex", gap: "16px", alignItems: "center", marginBottom: "16px", flexWrap: "wrap" }}>
            <label>
              Origin Supplier:{" "}
              <select
                value={shockedTicker}
                onChange={(e) => setShockedTicker(e.target.value)}
                style={{ background: "#1f2937", color: "#fff", border: "1px solid #374151", padding: "6px 10px", borderRadius: "6px" }}
              >
                {TICKERS.map((t) => <option key={t} value={t}>{t}</option>)}
              </select>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              Shock Magnitude (σ): <strong>{shockMag}</strong>
              <input type="range" min="0" max="8" step="0.5" value={shockMag} onChange={(e) => setShockMag(e.target.value)} />
            </label>

            <button
              onClick={() => runSimulation(shockedTicker, shockMag)}
              disabled={loading}
              style={{ background: "#2563eb", color: "#fff", border: "none", padding: "8px 16px", borderRadius: "6px", cursor: "pointer", fontWeight: 600 }}
            >
              {loading ? "Propagating..." : "Simulate Shock"}
            </button>
          </div>

          {shockData?.impact_ranking && (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "14px" }}>
              <thead>
                <tr style={{ borderBottom: "1px solid #374151", textAlign: "left", color: "#9ca3af" }}>
                  <th style={{ padding: "8px" }}>Ticker</th>
                  <th style={{ padding: "8px" }}>Base 12m PD</th>
                  <th style={{ padding: "8px" }}>Post-Shock PD</th>
                  <th style={{ padding: "8px" }}>Contagion Δ</th>
                </tr>
              </thead>
              <tbody>
                {shockData.impact_ranking.map((row) => (
                  <tr key={row.ticker} style={{ borderBottom: "1px solid #1f2937", background: row.is_origin ? "#1e1b4b" : "transparent" }}>
                    <td style={{ padding: "8px", fontWeight: 600 }}>
                      {row.ticker} {row.is_origin && <span style={{ fontSize: "11px", color: "#f87171" }}>(ORIGIN)</span>}
                    </td>
                    <td style={{ padding: "8px" }}>{(row.base_pd * 100).toFixed(2)}%</td>
                    <td style={{ padding: "8px" }}>{(row.post_shock_pd * 100).toFixed(2)}%</td>
                    <td style={{ padding: "8px", color: row.pd_delta > 0.01 ? "#f87171" : "#34d399", fontWeight: 600 }}>
                      {row.pd_delta >= 0 ? "+" : ""}{(row.pd_delta * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        <section style={{ background: "#111827", border: "1px solid #1f2937", borderRadius: "10px", padding: "20px" }}>
          <h2 style={{ marginTop: 0, fontSize: "18px" }}>2. Learned GATv2 Supply Attention Edges</h2>
          <p style={{ fontSize: "13px", color: "#9ca3af", marginTop: 0 }}>
            Directed exposure (Supplier → Customer) weighted by SEC 10-K revenue concentration & learned GATv2 attention α<sub>ij</sub>.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
            {graphData.edges.map((e, i) => (
              <div key={i} style={{ background: "#1f2937", padding: "10px 12px", borderRadius: "6px", display: "flex", justifyContent: "space-between", fontSize: "13px" }}>
                <span><strong>{e.source}</strong> → <strong>{e.target}</strong></span>
                <span style={{ color: "#93c5fd" }}>Rev Dep: {(e.revenue_dependency * 100).toFixed(0)}%</span>
                <span style={{ color: "#fbbf24" }}>GATv2 α: {e.attention_weight.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Bottom Section: DeepSurv + KernelSHAP Waterfall */}
      <section style={{ background: "#111827", border: "1px solid #1f2937", borderRadius: "10px", padding: "20px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "16px" }}>
          <h2 style={{ margin: 0, fontSize: "18px" }}>3. DeepSurv Standalone PD & From-Scratch KernelSHAP Waterfall</h2>
          <button
            onClick={runShapExplain}
            style={{ background: "#10b981", color: "#06281e", border: "none", padding: "8px 16px", borderRadius: "6px", cursor: "pointer", fontWeight: 700 }}
          >
            Recompute SHAP
          </button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1.2fr", gap: "20px" }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
            {features.map((f, idx) => (
              <label key={f.key} style={{ display: "flex", flexDirection: "column", fontSize: "12px", color: "#9ca3af" }}>
                {f.label}
                <input
                  type="number"
                  step="0.05"
                  value={f.val}
                  onChange={(e) => {
                    const updated = [...features];
                    updated[idx] = { ...updated[idx], val: e.target.value };
                    setFeatures(updated);
                  }}
                  style={{ marginTop: "4px", background: "#1f2937", color: "#fff", border: "1px solid #374151", padding: "6px", borderRadius: "4px" }}
                />
              </label>
            ))}
          </div>

          {shapData && (
            <div>
              <div style={{ display: "flex", gap: "16px", marginBottom: "12px", fontSize: "14px" }}>
                <span>Standalone 12m PD: <strong style={{ color: "#f87171" }}>{(shapData.standalone_pd_12m * 100).toFixed(2)}%</strong></span>
                <span>Log-Hazard: <strong>{shapData.log_hazard}</strong></span>
                <span>Base Value: <strong>{shapData.shap_waterfall.base_value}</strong></span>
              </div>
              {shapData.shap_waterfall.contributions.map((c) => {
                const widthPct = Math.min(Math.abs(c.shap) * 60, 100);
                return (
                  <div key={c.feature} style={{ display: "grid", gridTemplateColumns: "150px 1fr 70px", alignItems: "center", gap: "10px", marginBottom: "6px", fontSize: "13px" }}>
                    <span>{c.feature}</span>
                    <div style={{ background: "#1f2937", height: "14px", borderRadius: "4px", overflow: "hidden" }}>
                      <div style={{ width: `${widthPct}%`, height: "100%", background: c.shap >= 0 ? "#ef4444" : "#22c55e" }} />
                    </div>
                    <span style={{ textAlign: "right", color: c.shap >= 0 ? "#f87171" : "#4ade80" }}>
                      {c.shap >= 0 ? "+" : ""}{c.shap.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
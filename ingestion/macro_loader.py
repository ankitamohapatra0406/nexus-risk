import pandas as pd
from io import StringIO
import requests

FRED_SERIES = {
    "fed_funds_rate": "FEDFUNDS",       # Effective Federal Funds Rate
    "yield_curve_10y2y": "T10Y2Y",      # 10Y-2Y Treasury Spread (recession indicator)
    "hy_credit_spread": "BAMLH0A0HYM2", # ICE BofA US High Yield Index OAS
    "unemployment_rate": "UNRATE",      # US Unemployment Rate
}


def fetch_fred_macro(start_date: str = "2015-01-01") -> pd.DataFrame:
    """Fetches public FRED CSV series directly (no API key needed) and resamples to quarterly."""
    frames = []
    for col_name, series_id in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        df = pd.read_csv(StringIO(resp.text))
        df.columns = ["date", col_name]
        df["date"] = pd.to_datetime(df["date"])
        df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
        df = df[df["date"] >= start_date].set_index("date").resample("QE").mean()
        frames.append(df)

    macro_q = pd.concat(frames, axis=1).ffill().reset_index()
    macro_q["period_end"] = macro_q["date"].dt.strftime("%Y-%m-%d")
    macro_q["macro_regime"] = macro_q.apply(
        lambda r: "STRESS_INVERTED" if (r["yield_curve_10y2y"] < 0 or r["hy_credit_spread"] > 5.0) else "EXPANSION",
        axis=1,
    )
    return macro_q.drop(columns=["date"])


if __name__ == "__main__":
    macro_df = fetch_fred_macro()
    macro_df.to_csv("data/processed/macro_quarterly.csv", index=False)
    print(f"Saved {len(macro_df)} quarterly macro observations.")
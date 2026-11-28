import time
import re
import json
import requests
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "AnkitaMohapatra-Research ankitamohapatra2006@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}

RATE_LIMIT_DELAY = 0.12  # SEC EDGAR max limit is 10 requests/sec


class SecEdgarClient:
    def __init__(self, cache_dir: str = "data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ticker_map = self._load_ticker_cik_map()

    def _get(self, url: str) -> requests.Response:
        time.sleep(RATE_LIMIT_DELAY)
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        return resp

    def _load_ticker_cik_map(self) -> dict:
        cache_file = self.cache_dir / "company_tickers.json"
        if not cache_file.exists():
            url = "https://www.sec.gov/files/company_tickers.json"
            data = self._get(url).json()
            cache_file.write_text(json.dumps(data))
        else:
            data = json.loads(cache_file.read_text())

        return {
            entry["ticker"].upper(): str(entry["cik_str"]).zfill(10)
            for entry in data.values()
        }

    def fetch_company_facts(self, ticker: str) -> dict:
        cik = self.ticker_map[ticker.upper()]
        cache_file = self.cache_dir / f"{ticker.upper()}_facts.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())

        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        facts = self._get(url).json()
        cache_file.write_text(json.dumps(facts))
        return facts

    def extract_quarterly_ratios(self, ticker: str) -> pd.DataFrame:
        """Extracts raw US-GAAP tags and computes credit ratios from scratch."""
        facts = self.fetch_company_facts(ticker)
        us_gaap = facts.get("facts", {}).get("us-gaap", {})

        tag_map = {
            "assets": ["Assets"],
            "current_assets": ["AssetsCurrent"],
            "liabilities": ["Liabilities"],
            "current_liabilities": ["LiabilitiesCurrent"],
            "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
            "cash": ["CashAndCashEquivalentsAtCarryingValue"],
            "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
            "ebit": ["OperatingIncomeLoss"],
            "interest_expense": ["InterestExpense"],
            "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
        }

        records = {}
        for metric, candidate_tags in tag_map.items():
            for tag in candidate_tags:
                if tag in us_gaap:
                    units = us_gaap[tag].get("units", {}).get("USD", [])
                    for item in units:
                        if item.get("form") in ("10-Q", "10-K") and "end" in item:
                            end_date = item["end"]
                            records.setdefault(end_date, {"ticker": ticker, "period_end": end_date})
                            records[end_date][metric] = float(item["val"])
                    break

        df = pd.DataFrame(list(records.values()))
        if df.empty:
            return df

        df = df.sort_values("period_end").ffill().dropna(subset=["assets", "liabilities"])

        eps = 1e-6
        working_capital = df.get("current_assets", 0) - df.get("current_liabilities", 0)
        df["current_ratio"] = df.get("current_assets", 0) / (df.get("current_liabilities", eps) + eps)
        df["debt_to_assets"] = df.get("long_term_debt", 0) / (df["assets"] + eps)
        df["interest_coverage"] = df.get("ebit", 0) / (df.get("interest_expense", eps).abs() + eps)
        df["roa"] = df.get("ebit", 0) / (df["assets"] + eps)

        # Altman Z-Score
        x1 = working_capital / (df["assets"] + eps)
        x2 = df.get("retained_earnings", 0) / (df["assets"] + eps)
        x3 = df.get("ebit", 0) / (df["assets"] + eps)
        x4 = (df["assets"] - df["liabilities"]) / (df["liabilities"] + eps)
        x5 = df.get("revenue", 0) / (df["assets"] + eps)
        df["altman_z"] = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5

        return df

    def extract_supply_chain_mentions(self, ticker: str, universe_names: dict) -> list:
        """Parses latest 10-K text to extract >=10% major customer/supplier concentration edges."""
        cik = self.ticker_map[ticker.upper()]
        sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        subs = self._get(sub_url).json()
        recent = subs["filings"]["recent"]

        for idx, form in enumerate(recent["form"]):
            if form == "10-K":
                acc_num = recent["accessionNumber"][idx].replace("-", "")
                primary_doc = recent["primaryDocument"][idx]
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_num}/{primary_doc}"
                html = self._get(doc_url).text
                text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)

                edges = []
                windows = [
                    m.start()
                    for m in re.finditer(r"(10%|ten percent|major customer|concentration of credit)", text, re.I)
                ]
                for pos in windows[:40]:
                    snippet = text[max(0, pos - 400) : min(len(text), pos + 400)]
                    pct_match = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", snippet)
                    weight = float(pct_match.group(1)) / 100.0 if pct_match else 0.10

                    for target_ticker, company_name in universe_names.items():
                        if target_ticker != ticker and re.search(rf"\b{re.escape(company_name)}\b", snippet, re.I):
                            edges.append({
                                "supplier": ticker,
                                "customer": target_ticker,
                                "revenue_dependency": round(weight, 4),
                                "evidence_snippet": snippet[:220],
                            })
                return edges
        return []


if __name__ == "__main__":
    universe = {
        "AAPL": "Apple",
        "QCOM": "Qualcomm",
        "AVGO": "Broadcom",
        "TSM": "Taiwan Semiconductor",
        "NVDA": "NVIDIA",
        "MSFT": "Microsoft",
        "F": "Ford",
        "GM": "General Motors",
    }
    client = SecEdgarClient()
    all_ratios = []
    all_edges = []

    for tkr in universe:
        print(f"Fetching {tkr}...")
        df_r = client.extract_quarterly_ratios(tkr)
        all_ratios.append(df_r)
        edges = client.extract_supply_chain_mentions(tkr, universe)
        all_edges.extend(edges)

    pd.concat(all_ratios, ignore_index=True).to_csv("data/processed/financial_ratios.csv", index=False)
    pd.DataFrame(all_edges).drop_duplicates(subset=["supplier", "customer"]).to_csv(
        "data/processed/supply_edges.csv", index=False
    )
    print("Phase 1 ingestion complete.")
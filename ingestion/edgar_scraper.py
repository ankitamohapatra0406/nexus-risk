import json
import re
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

HEADERS = {
    "User-Agent": "AnkitaMohapatra-QuantResearch ankitamohapatra2006@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}
RATE_LIMIT_DELAY = 0.12

# 40-company multi-sector universe (Semiconductors, Cloud/AI, Auto, Industrials, Consumer, Healthcare)
UNIVERSE = {
    "TSM": ("Taiwan Semiconductor", "Semiconductors"),
    "NVDA": ("NVIDIA", "Semiconductors"),
    "AVGO": ("Broadcom", "Semiconductors"),
    "QCOM": ("Qualcomm", "Semiconductors"),
    "AMD": ("Advanced Micro Devices", "Semiconductors"),
    "INTC": ("Intel", "Semiconductors"),
    "TXN": ("Texas Instruments", "Semiconductors"),
    "MU": ("Micron Technology", "Semiconductors"),
    "AMAT": ("Applied Materials", "Semiconductors"),
    "LRCX": ("Lam Research", "Semiconductors"),
    "AAPL": ("Apple", "Technology"),
    "MSFT": ("Microsoft", "Technology"),
    "GOOGL": ("Alphabet", "Technology"),
    "AMZN": ("Amazon", "Technology"),
    "META": ("Meta Platforms", "Technology"),
    "ORCL": ("Oracle", "Technology"),
    "CRM": ("Salesforce", "Technology"),
    "CSCO": ("Cisco Systems", "Technology"),
    "IBM": ("International Business Machines", "Technology"),
    "ADBE": ("Adobe", "Technology"),
    "F": ("Ford Motor", "Automotive"),
    "GM": ("General Motors", "Automotive"),
    "TSLA": ("Tesla", "Automotive"),
    "APTV": ("Aptiv", "Automotive"),
    "BWA": ("BorgWarner", "Automotive"),
    "CAT": ("Caterpillar", "Industrials"),
    "DE": ("Deere", "Industrials"),
    "HON": ("Honeywell", "Industrials"),
    "GE": ("GE Aerospace", "Industrials"),
    "BA": ("Boeing", "Industrials"),
    "UNP": ("Union Pacific", "Industrials"),
    "UPS": ("United Parcel Service", "Industrials"),
    "WMT": ("Walmart", "Consumer"),
    "TGT": ("Target", "Consumer"),
    "COST": ("Costco", "Consumer"),
    "HD": ("Home Depot", "Consumer"),
    "NKE": ("Nike", "Consumer"),
    "JNJ": ("Johnson & Johnson", "Healthcare"),
    "PFE": ("Pfizer", "Healthcare"),
    "UNH": ("UnitedHealth", "Healthcare"),
}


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
            data = self._get("https://www.sec.gov/files/company_tickers.json").json()
            cache_file.write_text(json.dumps(data))
        else:
            data = json.loads(cache_file.read_text())
        return {entry["ticker"].upper(): str(entry["cik_str"]).zfill(10) for entry in data.values()}

    def fetch_company_facts(self, ticker: str) -> dict:
        cik = self.ticker_map[ticker.upper()]
        cache_file = self.cache_dir / f"{ticker.upper()}_facts.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())
        facts = self._get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").json()
        cache_file.write_text(json.dumps(facts))
        return facts

    def extract_quarterly_ratios(self, ticker: str, sector: str) -> pd.DataFrame:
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
                    for item in us_gaap[tag].get("units", {}).get("USD", []):
                        if item.get("form") in ("10-Q", "10-K") and "end" in item:
                            end_date = item["end"]
                            records.setdefault(end_date, {"ticker": ticker, "sector": sector, "period_end": end_date})
                            records[end_date][metric] = float(item["val"])
                    break

        df = pd.DataFrame(list(records.values()))
        if df.empty:
            return df

        df = df.sort_values("period_end").ffill().dropna(subset=["assets", "liabilities"])
        df = df[df["period_end"] >= "2016-01-01"]

        eps = 1e-6
        working_capital = df.get("current_assets", 0) - df.get("current_liabilities", 0)
        df["current_ratio"] = df.get("current_assets", 0) / (df.get("current_liabilities", eps) + eps)
        df["debt_to_assets"] = df.get("long_term_debt", 0) / (df["assets"] + eps)
        df["interest_coverage"] = df.get("ebit", 0) / (df.get("interest_expense", eps).abs() + eps)
        df["roa"] = df.get("ebit", 0) / (df["assets"] + eps)

        x1 = working_capital / (df["assets"] + eps)
        x2 = df.get("retained_earnings", 0) / (df["assets"] + eps)
        x3 = df.get("ebit", 0) / (df["assets"] + eps)
        x4 = (df["assets"] - df["liabilities"]) / (df["liabilities"] + eps)
        x5 = df.get("revenue", 0) / (df["assets"] + eps)
        df["altman_z"] = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5

        return df

    def extract_10k_risk_and_edges(self, ticker: str, universe_names: dict) -> tuple[list[dict], list[dict]]:
        """Extracts real Item 1A Risk Factor excerpts (up to 2 latest 10-Ks) + supply concentration edges."""
        cik = self.ticker_map[ticker.upper()]
        cache_10k = self.cache_dir / f"{ticker.upper()}_10k_meta.json"
        if cache_10k.exists():
            cached = json.loads(cache_10k.read_text())
            return cached["risk_texts"], cached["edges"]

        subs = self._get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
        recent = subs["filings"]["recent"]

        risk_texts = []
        edges = []
        found_10ks = 0

        for idx, form in enumerate(recent["form"]):
            if form != "10-K":
                continue
            acc_num = recent["accessionNumber"][idx].replace("-", "")
            primary_doc = recent["primaryDocument"][idx]
            filing_date = recent["filingDate"][idx]
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_num}/{primary_doc}"

            try:
                html = self._get(doc_url).text
                text = BeautifulSoup(html, "lxml").get_text(" ", strip=True)
            except Exception:
                continue

            # Extract Item 1A Risk Factors snippet
            m_risk = re.search(r"Item\s+1A[\.\:\s]+Risk\s+Factors", text, re.I)
            if m_risk:
                start = m_risk.start()
                risk_excerpt = text[start + 25 : start + 2400]
            else:
                risk_excerpt = text[2000:4400]

            risk_texts.append({
                "ticker": ticker,
                "filing_date": filing_date,
                "risk_text": risk_excerpt,
            })

            # Extract >=10% customer/supplier concentration edges from latest 10-K
            if found_10ks == 0:
                windows = [
                    m.start()
                    for m in re.finditer(r"(10%|ten percent|major customer|concentration of credit|single supplier)", text, re.I)
                ]
                for pos in windows[:50]:
                    snippet = text[max(0, pos - 400) : min(len(text), pos + 400)]
                    pct_match = re.search(r"(\d{1,2}(?:\.\d+)?)\s*%", snippet)
                    weight = float(pct_match.group(1)) / 100.0 if pct_match else 0.12
                    weight = min(max(weight, 0.08), 0.75)

                    for target_tkr, (company_name, _) in universe_names.items():
                        if target_tkr != ticker and re.search(rf"\b{re.escape(company_name)}\b", snippet, re.I):
                            edges.append({
                                "supplier": ticker,
                                "customer": target_tkr,
                                "revenue_dependency": round(weight, 4),
                                "evidence_snippet": snippet[:220],
                            })

            found_10ks += 1
            if found_10ks >= 2:
                break

        cache_10k.write_text(json.dumps({"risk_texts": risk_texts, "edges": edges}))
        return risk_texts, edges


if __name__ == "__main__":
    client = SecEdgarClient()
    all_ratios, all_risks, all_edges = [], [], []

    for idx, (tkr, (name, sector)) in enumerate(UNIVERSE.items(), 1):
        if tkr not in client.ticker_map:
            continue
        print(f"[{idx:2d}/{len(UNIVERSE)}] Ingesting {tkr} ({sector})...")
        try:
            df_r = client.extract_quarterly_ratios(tkr, sector)
            if not df_r.empty:
                all_ratios.append(df_r)
            risks, edges = client.extract_10k_risk_and_edges(tkr, UNIVERSE)
            all_risks.extend(risks)
            all_edges.extend(edges)
        except Exception as exc:
            print(f"  Skipped {tkr} due to fetch error: {exc}")

    pd.concat(all_ratios, ignore_index=True).to_csv("data/processed/financial_ratios.csv", index=False)
    pd.DataFrame(all_risks, columns=["ticker", "filing_date", "risk_text"]).to_csv(
        "data/processed/sec_10k_risks.csv", index=False
    )
    pd.DataFrame(
        all_edges, columns=["supplier", "customer", "revenue_dependency", "evidence_snippet"]
    ).drop_duplicates(subset=["supplier", "customer"]).to_csv("data/processed/supply_edges.csv", index=False)

    print(f"Done! Saved {len(all_ratios)} issuers, {len(all_risks)} 10-K risk filings, and {len(all_edges)} raw edges.")
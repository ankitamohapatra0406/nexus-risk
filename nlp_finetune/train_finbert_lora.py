import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from pathlib import Path

from nlp_finetune.lora_scratch import inject_lora, print_trainable_params, extract_lora_state_dict

MODEL_NAME = "ProsusAI/finbert"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CreditClauseDataset(Dataset):
    """Dataset for 10-K risk factors & credit distress clauses (1 = distress signal, 0 = stable)."""
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 128):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label": self.labels[idx],
        }


class FinBERTLoRAClassifier(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Inject custom LoRA into attention Q/V projections
        inject_lora(self.encoder, target_names=("query", "value"), r=r, alpha=alpha)

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(hidden_size, 2),
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return F.normalize(out.last_hidden_state[:, 0, :], p=2, dim=-1)  # L2-normalized [CLS]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls_emb = self.encode(input_ids, attention_mask)
        return self.classifier(cls_emb)


def compute_risk_factor_drift(model: FinBERTLoRAClassifier, tokenizer, prev_text: str, curr_text: str) -> float:
    """Computes cosine distance (1 - cos_sim) between consecutive 10-K Item 1A Risk Factor sections."""
    model.eval()
    with torch.no_grad():
        batch = tokenizer([prev_text, curr_text], truncation=True, padding=True, max_length=256, return_tensors="pt").to(DEVICE)
        embs = model.encode(batch["input_ids"], batch["attention_mask"])
        cos_sim = torch.dot(embs[0], embs[1]).item()
    return round(1.0 - cos_sim, 4)


def train():
    # Starter credit-distress corpus (expand with SEC Item 1A filings + Financial PhraseBank)
    samples = [
        ("Substantial doubt exists regarding our ability to continue as a going concern due to covenant breach.", 1),
        ("Liquidity constraints and rising interest expense may impair debt refinancing obligations.", 1),
        ("Key Tier-1 semiconductor supplier experienced prolonged fab disruptions halting deliveries.", 1),
        ("Credit rating agency downgraded senior unsecured notes to non-investment grade.", 1),
        ("Operating cash flow expanded 18% YoY with strong liquidity and undrawn revolving credit.", 0),
        ("Long-term debt maturities are well-laddered through 2031 with stable investment-grade coverage.", 0),
        ("Diversified multi-region supplier base mitigated raw material cost fluctuations.", 0),
        ("Gross margin improved 120 bps driven by recurring enterprise subscription renewals.", 0),
    ]
    texts, labels = zip(*samples)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = CreditClauseDataset(list(texts), list(labels), tokenizer)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = FinBERTLoRAClassifier().to(DEVICE)
    print_trainable_params(model)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, 6):
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE))
            loss = criterion(logits, batch["label"].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/5 | Loss: {total_loss / len(loader):.4f}")

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(extract_lora_state_dict(model), "checkpoints/finbert_lora.pt")
    print("Saved LoRA adapter checkpoint to checkpoints/finbert_lora.pt")

    drift = compute_risk_factor_drift(
        model,
        tokenizer,
        "Supply chain operations remain stable across Asian and North American hubs.",
        "Severe Tier-1 wafer shortages and liquidity covenant pressures threaten Q4 fulfillment.",
    )
    print(f"Sample Item 1A Semantic Drift: {drift}")


if __name__ == "__main__":
    train()
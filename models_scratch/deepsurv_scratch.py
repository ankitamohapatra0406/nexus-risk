import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class DeepSurvNet(nn.Module):
    """MLP outputting scalar log-hazard risk score h_theta(x)."""
    def __init__(self, in_features: int, hidden_dims=(64, 32), dropout: float = 0.2):
        super().__init__()
        layers = []
        prev_dim = in_features
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def cox_ph_loss(log_hazards: torch.Tensor, durations: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    """
    Breslow Negative Log Cox Partial Likelihood (from scratch).
    L = - mean_{i: E_i=1} [ h_i - log( sum_{j: T_j >= T_i} exp(h_j) ) ]
    """
    # Risk set matrix R[i, j] = 1 if T_j >= T_i else 0
    risk_mask = (durations.unsqueeze(0) >= durations.unsqueeze(1))

    # Numerically stable masked log-sum-exp across risk set j for each i
    h_matrix = log_hazards.unsqueeze(0).expand_as(risk_mask)
    masked_h = h_matrix.masked_fill(~risk_mask, float("-inf"))
    log_risk_sum = torch.logsumexp(masked_h, dim=1)

    uncensored_likelihood = (log_hazards - log_risk_sum) * events
    num_events = events.sum().clamp(min=1.0)
    return -uncensored_likelihood.sum() / num_events


@torch.no_grad()
def harrell_c_index(log_hazards: torch.Tensor, durations: torch.Tensor, events: torch.Tensor) -> float:
    """Computes Harrell's Concordance Index (C-Index) from scratch."""
    h = log_hazards.cpu().numpy()
    t = durations.cpu().numpy()
    e = events.cpu().numpy()

    concordant = 0.0
    permissible = 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if t[j] > t[i]:
                permissible += 1.0
                if h[i] > h[j]:
                    concordant += 1.0
                elif h[i] == h[j]:
                    concordant += 0.5
    return concordant / permissible if permissible > 0 else 0.5


class NelsonAalenBaseline:
    """Estimates cumulative baseline hazard H_0(t) to convert log-hazards into survival curves S(t|x)."""
    def __init__(self):
        self.event_times = None
        self.cum_base_hazard = None

    def fit(self, log_hazards: np.ndarray, durations: np.ndarray, events: np.ndarray):
        exp_h = np.exp(log_hazards)
        unique_times = np.sort(np.unique(durations[events == 1]))
        h0_increments = []
        for t in unique_times:
            d_t = np.sum((durations == t) & (events == 1))
            risk_sum = np.sum(exp_h[durations >= t])
            h0_increments.append(d_t / max(risk_sum, 1e-8))
        self.event_times = unique_times
        self.cum_base_hazard = np.cumsum(h0_increments)
        return self

    def predict_pd(self, log_hazards: np.ndarray, horizon_quarters: float = 4.0) -> np.ndarray:
        """Returns Probability of Distress PD(t) = 1 - exp(-H_0(t) * exp(h(x)))."""
        idx = np.searchsorted(self.event_times, horizon_quarters, side="right") - 1
        h0_t = self.cum_base_hazard[idx] if idx >= 0 else 0.0
        survival_prob = np.exp(-h0_t * np.exp(log_hazards))
        return 1.0 - survival_prob


def train_demo():
    torch.manual_seed(42)
    # 8 features: [current_ratio, debt_to_assets, int_cov, roa, altman_z, finbert_prob, risk_drift, yield_curve]
    n_samples, n_features = 400, 8
    X = torch.randn(n_samples, n_features)
    true_risk = 1.5 * X[:, 1] - 1.2 * X[:, 4] + 1.0 * X[:, 5]
    durations = torch.clamp(torch.exp(-0.4 * true_risk + 1.5 + 0.3 * torch.randn(n_samples)), 1.0, 20.0)
    events = (torch.rand(n_samples) < torch.sigmoid(true_risk)).float()

    model = DeepSurvNet(in_features=n_features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)

    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        h = model(X)
        loss = cox_ph_loss(h, durations, events)
        loss.backward()
        optimizer.step()
        if epoch % 25 == 0:
            c_idx = harrell_c_index(h, durations, events)
            print(f"Epoch {epoch:3d}/100 | Cox Loss: {loss.item():.4f} | C-Index: {c_idx:.4f}")

    model.eval()
    with torch.no_grad():
        final_h = model(X).numpy()
    baseline = NelsonAalenBaseline().fit(final_h, durations.numpy(), events.numpy())
    pd_12m = baseline.predict_pd(final_h[:5], horizon_quarters=4.0)
    print("Sample 12-Month Standalone PDs:", np.round(pd_12m, 4))

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/deepsurv.pt")
    print("Saved checkpoints/deepsurv.pt")


if __name__ == "__main__":
    train_demo()
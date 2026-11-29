import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


class GATv2Layer(nn.Module):
    """
    From-scratch Multi-Head GATv2 Layer (Brody et al., ICLR 2022).
    Direction: adj[i, j] = 1 means supplier j feeds into customer i (shock flows j -> i).
    """
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim

        self.W_target = nn.Linear(in_dim, num_heads * out_dim, bias=False)
        self.W_source = nn.Linear(in_dim, num_heads * out_dim, bias=False)
        self.W_edge = nn.Linear(1, num_heads * out_dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(num_heads, out_dim))
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.attn_vec)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_weights: torch.Tensor):
        """
        x: (N, in_dim)
        adj: (N, N) binary mask with self-loops (adj[customer, supplier] = 1)
        edge_weights: (N, N) revenue dependency weights in [0, 1]
        """
        N = x.size(0)
        h_i = self.W_target(x).view(N, self.num_heads, self.out_dim)  # (N, H, D)
        h_j = self.W_source(x).view(N, self.num_heads, self.out_dim)  # (N, H, D)
        e_ij = self.W_edge(edge_weights.unsqueeze(-1)).view(N, N, self.num_heads, self.out_dim)

        # Dynamic attention: a^T * LeakyReLU(W_t h_i + W_s h_j + W_e e_ij)
        pair_repr = F.leaky_relu(h_i.unsqueeze(1) + h_j.unsqueeze(0) + e_ij, negative_slope=0.2)
        logits = torch.einsum("ijhd,hd->ijh", pair_repr, self.attn_vec)  # (N, N, H)

        mask = (adj == 0).unsqueeze(-1)
        logits = logits.masked_fill(mask, float("-inf"))
        alpha = F.softmax(logits, dim=1)  # Attention weights over suppliers j for customer i
        alpha_drop = self.dropout(alpha)

        # Message aggregation from suppliers j -> customer i
        out = torch.einsum("ijh,jhd->ihd", alpha_drop, h_j)  # (N, H, D)
        return out.reshape(N, self.num_heads * self.out_dim), alpha.mean(dim=-1)


class ContagionGATv2Net(nn.Module):
    """2-hop Supply-Chain Contagion Network predicting post-shock Probability of Default."""
    def __init__(self, in_dim: int, hidden_dim: int = 16, num_heads: int = 4):
        super().__init__()
        self.gat1 = GATv2Layer(in_dim, hidden_dim, num_heads=num_heads)
        self.gat2 = GATv2Layer(hidden_dim * num_heads, hidden_dim, num_heads=1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_weights: torch.Tensor):
        h1, attn1 = self.gat1(x, adj, edge_weights)
        h1 = F.elu(h1)
        h2, attn2 = self.gat2(h1, adj, edge_weights)
        h2 = F.elu(h2)
        contagion_pd = torch.sigmoid(self.head(h2)).squeeze(-1)
        return contagion_pd, attn1, attn2


@torch.no_grad()
def simulate_supplier_shock(
    model: ContagionGATv2Net,
    x: torch.Tensor,
    adj: torch.Tensor,
    edge_weights: torch.Tensor,
    shocked_idx: int,
    shock_magnitude: float = 3.0,
):
    """Injects a distress shock at `shocked_idx` (e.g., Tier-1 supplier) and measures cascading PD shift."""
    model.eval()
    base_pd, _, _ = model(x, adj, edge_weights)

    x_shocked = x.clone()
    x_shocked[shocked_idx, 0] += shock_magnitude  # Feature 0 = standalone log-hazard / distress score
    post_pd, attn1, _ = model(x_shocked, adj, edge_weights)

    return base_pd, post_pd, (post_pd - base_pd), attn1


def train_demo():
    torch.manual_seed(42)
    tickers = ["TSM", "QCOM", "AVGO", "NVDA", "AAPL", "MSFT", "F", "GM"]
    N, F_in = len(tickers), 6

    # Node features: [standalone_log_hazard, altman_z, debt_ratio, finbert_prob, risk_drift, macro_stress]
    x = torch.randn(N, F_in)

    # Directed supply chain: TSM(0) -> NVDA(3), AAPL(4), QCOM(1); QCOM(1), AVGO(2) -> AAPL(4); NVDA(3) -> MSFT(5)
    adj = torch.eye(N)
    edge_weights = torch.eye(N)
    edges = [(0, 3, 0.65), (0, 4, 0.55), (0, 1, 0.45), (1, 4, 0.25), (2, 4, 0.20), (3, 5, 0.35), (1, 6, 0.15), (1, 7, 0.15)]
    for sup, cust, w in edges:
        adj[cust, sup] = 1.0
        edge_weights[cust, sup] = w

    # Synthetic target: standalone risk + weighted neighbor risk
    neighbor_risk = torch.matmul(edge_weights, torch.sigmoid(x[:, 0]))
    target_pd = torch.sigmoid(0.6 * x[:, 0] + 0.8 * neighbor_risk)

    model = ContagionGATv2Net(in_dim=F_in)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)

    for epoch in range(1, 151):
        model.train()
        optimizer.zero_grad()
        pred_pd, _, _ = model(x, adj, edge_weights)
        loss = F.mse_loss(pred_pd, target_pd)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch:3d}/150 | GATv2 Contagion MSE: {loss.item():.5f}")

    # Simulate a severe shock at TSM (index 0)
    base_pd, post_pd, delta_pd, attn = simulate_supplier_shock(model, x, adj, edge_weights, shocked_idx=0, shock_magnitude=3.5)
    print("\n--- Shock Simulation: TSM Supply Disruption ---")
    for idx, tkr in enumerate(tickers):
        print(f"{tkr:5s} | Base PD: {base_pd[idx]:.3f} -> Shocked PD: {post_pd[idx]:.3f} | Delta: {delta_pd[idx]:+.3f}")

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/gatv2_contagion.pt")
    print("\nSaved checkpoints/gatv2_contagion.pt")


if __name__ == "__main__":
    train_demo()
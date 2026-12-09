import numpy as np
import torch
import torch.nn as nn

from nlp_finetune.lora_scratch import LoRALinear, inject_lora
from models_scratch.deepsurv_scratch import DeepSurvNet, cox_ph_loss, harrell_c_index
from models_scratch.gatv2_scratch import ContagionGATv2Net, simulate_supplier_shock
from explainability.kernel_shap_scratch import KernelSHAPScratch


def test_lora_zero_init_identity_and_frozen_base():
    torch.manual_seed(0)
    base = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    y_before = base(x).detach()

    lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
    y_after = lora(x).detach()

    # Because B is initialized to zeros, initial output must equal pretrained base output
    assert torch.allclose(y_before, y_after, atol=1e-6)
    assert not lora.base_layer.weight.requires_grad
    assert lora.lora_A.requires_grad and lora.lora_B.requires_grad


def test_deepsurv_cox_loss_and_c_index():
    torch.manual_seed(42)
    X = torch.randn(32, 8)
    durations = torch.arange(1, 33, dtype=torch.float32)
    events = torch.ones(32)

    model = DeepSurvNet(in_features=8)
    h = model(X)
    loss = cox_ph_loss(h, durations, events)
    loss.backward()

    assert torch.isfinite(loss)
    assert 0.0 <= harrell_c_index(h.detach(), durations, events) <= 1.0


def test_gatv2_attention_simplex_and_shock_propagation():
    torch.manual_seed(7)
    N, F = 4, 6
    x = torch.randn(N, F)
    adj = torch.eye(N)
    edge_w = torch.eye(N)
    # Supplier 0 -> Customer 1 (weight 0.8), Customer 2 unconnected
    adj[1, 0] = 1.0
    edge_w[1, 0] = 0.8

    gat = ContagionGATv2Net(in_dim=F)
    pd_out, attn1, _ = gat(x, adj, edge_w)

    assert pd_out.shape == (N,)
    assert torch.all((pd_out >= 0.0) & (pd_out <= 1.0))
    # Attention weights across incoming neighbors must sum to 1.0 for every node
    assert torch.allclose(attn1.sum(dim=1), torch.ones(N), atol=1e-5)

    _, _, delta_pd, _ = simulate_supplier_shock(gat, x, adj, edge_w, shocked_idx=0, shock_magnitude=4.0)
    # Unconnected node 2 must have zero spillover
    assert abs(float(delta_pd[2])) < 1e-6


def test_kernel_shap_efficiency_axiom():
    rng = np.random.default_rng(123)
    bg = rng.normal(size=(40, 5))
    w = np.array([1.5, -2.0, 0.75, 0.0, 0.4])
    predict_fn = lambda X: X @ w

    explainer = KernelSHAPScratch(predict_fn, bg)
    x_test = np.array([1.0, -1.0, 2.0, 0.5, -0.5])
    res = explainer.explain(x_test, ["f1", "f2", "f3", "f4", "f5"])

    shap_sum = sum(item["shap"] for item in res["contributions"])
    assert np.isclose(res["base_value"] + shap_sum, res["prediction"], atol=1e-3)
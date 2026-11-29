import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    From-scratch LoRA wrapper for any pretrained nn.Linear layer.
    Computes: y = x W_0^T + b + (alpha / r) * (x A^T B^T)
    """
    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        # Freeze pretrained weights
        for param in self.base_layer.parameters():
            param.requires_grad = False

        # Low-rank trainable matrices: A ~ Kaiming Uniform, B = 0 (so delta W = 0 at step 0)
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(p=dropout)

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out


def inject_lora(model: nn.Module, target_names=("query", "value"), r: int = 8, alpha: float = 16.0) -> nn.Module:
    """Recursively replaces target nn.Linear attention projections with LoRALinear."""
    for name, module in list(model.named_children()):
        if isinstance(module, nn.Linear) and any(t in name for t in target_names):
            setattr(model, name, LoRALinear(module, r=r, alpha=alpha))
        else:
            inject_lora(module, target_names=target_names, r=r, alpha=alpha)
    return model


def print_trainable_params(model: nn.Module) -> None:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable Params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


def extract_lora_state_dict(model: nn.Module) -> dict:
    """Saves only LoRA weights + classification head (tiny checkpoint size)."""
    return {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k or "classifier" in k}
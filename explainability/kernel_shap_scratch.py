import math
import itertools
import numpy as np


class KernelSHAPScratch:
    """
    From-scratch KernelSHAP (Lundberg & Lee, NeurIPS 2017).
    Solves weighted least squares over binary feature coalitions:
        phi = (Z^T W Z + reg * I)^-1 Z^T W y
    """
    def __init__(self, predict_fn, background: np.ndarray):
        """
        predict_fn: callable accepting (B, M) numpy array -> (B,) scalar predictions
        background: (K, M) reference dataset representing expected baseline feature values
        """
        self.predict_fn = predict_fn
        self.background = np.asarray(background, dtype=np.float32)
        self.bg_mean = self.background.mean(axis=0)
        self.base_value = float(np.mean(self.predict_fn(self.background)))

    @staticmethod
    def _shapley_kernel_weight(M: int, coalition_size: int) -> float:
        return (M - 1.0) / (math.comb(M, coalition_size) * coalition_size * (M - coalition_size))

    def explain(self, x: np.ndarray, feature_names: list[str], n_samples: int = 256) -> dict:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        M = len(x)

        # Enumerate all 2^M - 2 non-trivial coalitions if M <= 10, else sample randomly
        if M <= 10:
            masks = np.array(
                [bits for bits in itertools.product([0, 1], repeat=M) if 0 < sum(bits) < M],
                dtype=np.float32,
            )
        else:
            rng = np.random.default_rng(42)
            masks = rng.integers(0, 2, size=(n_samples, M)).astype(np.float32)
            row_sums = masks.sum(axis=1)
            masks = masks[(row_sums > 0) & (row_sums < M)]

        # Build masked inputs: replace absent features (0) with background mean
        synth_X = masks * x + (1.0 - masks) * self.bg_mean
        preds = np.asarray(self.predict_fn(synth_X), dtype=np.float64)

        # Shapley kernel weights
        weights = np.array([self._shapley_kernel_weight(M, int(m.sum())) for m in masks], dtype=np.float64)

        # Solve weighted least squares with intercept column [1, masks]
        Z = np.hstack([np.ones((len(masks), 1), dtype=np.float64), masks.astype(np.float64)])
        W = np.diag(weights)
        reg = np.eye(M + 1) * 1e-6
        reg[0, 0] = 0.0

        coeffs = np.linalg.solve(Z.T @ W @ Z + reg, Z.T @ W @ preds)
        shap_values = coeffs[1:]

        # Efficiency adjustment so base_value + sum(shap_values) == f(x)
        fx = float(self.predict_fn(x.reshape(1, -1))[0])
        residual = (fx - self.base_value) - float(shap_values.sum())
        shap_values += residual / M

        contributions = [
            {"feature": name, "value": round(float(val), 4), "shap": round(float(sv), 4)}
            for name, val, sv in zip(feature_names, x, shap_values)
        ]
        contributions.sort(key=lambda d: abs(d["shap"]), reverse=True)

        return {
            "base_value": round(self.base_value, 4),
            "prediction": round(fx, 4),
            "contributions": contributions,
        }


if __name__ == "__main__":
    # Quick verification test
    rng = np.random.default_rng(0)
    bg = rng.normal(size=(50, 4))
    weights_true = np.array([2.0, -1.5, 0.5, 0.0])
    fn = lambda X: X @ weights_true

    explainer = KernelSHAPScratch(fn, bg)
    res = explainer.explain(np.array([1.0, 2.0, -1.0, 0.5]), ["debt_ratio", "altman_z", "finbert_prob", "roa"])
    print("KernelSHAP Verification:", res)
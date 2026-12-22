"""Fair 1:1 SOTA baselines for GS-4 ablation: trained Linear SAE, Additive Steering, Frozen Attn."""

from __future__ import annotations

import numpy as np
import torch


class LinearSAEBaseline:
    """Trained average-case linear SAE baseline (L1 reconstruction error detector)."""

    def __init__(self, d_in: int, n_features: int, l1_penalty: float = 0.15, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        w = rng.normal(0.0, 1.0, size=(d_in, n_features))
        w = w / np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        self.w_enc = w.astype(np.float64)
        self.w_dec = w.T.astype(np.float64)
        self.bias_enc = np.zeros(n_features, dtype=np.float64)
        self.l1_penalty = float(l1_penalty)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x @ self.w_enc + self.bias_enc - self.l1_penalty)

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        return self.encode(x) @ self.w_dec

    def fit(self, train_x: np.ndarray, epochs: int = 30, lr: float = 0.05) -> None:
        """Train SAE encoder/decoder deterministically on clean training split."""
        xf = np.asarray(train_x, dtype=np.float64)
        n = float(max(1, xf.shape[0]))
        for _ in range(epochs):
            z = self.encode(xf)
            x_hat = z @ self.w_dec
            err = x_hat - xf
            grad_dec = (z.T @ err) / n
            grad_z = (err @ self.w_dec.T) * (z > 0.0) + self.l1_penalty * (z > 0.0)
            grad_enc = (xf.T @ grad_z) / n
            self.w_dec -= lr * grad_dec
            self.w_enc -= lr * grad_enc
            self.bias_enc -= lr * np.mean(grad_z, axis=0)
            # Unit-norm decoder columns (standard SAE constraint)
            norms = np.maximum(np.linalg.norm(self.w_dec, axis=1, keepdims=True), 1e-8)
            self.w_dec = self.w_dec / norms

    def sample_mse(self, x: np.ndarray) -> np.ndarray:
        diff = np.asarray(x, dtype=np.float64) - self.reconstruct(np.asarray(x, dtype=np.float64))
        return np.mean(diff * diff, axis=1)

    def mean_r2(self, x: np.ndarray) -> float:
        xf = np.asarray(x, dtype=np.float64)
        x_hat = self.reconstruct(xf)
        ss_res = float(np.sum((xf - x_hat) ** 2))
        ss_tot = float(np.sum((xf - xf.mean(axis=0, keepdims=True)) ** 2)) + 1e-8
        return 1.0 - ss_res / ss_tot


class AdditiveSteeringBaseline:
    """Standard linear additive steering h' = h + alpha * v (does not preserve ||h||_2)."""

    @staticmethod
    def steer(h: np.ndarray, direction: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        hf = np.asarray(h, dtype=np.float64).reshape(-1)
        df = np.asarray(direction, dtype=np.float64).reshape(-1)
        unit = df / max(float(np.linalg.norm(df)), 1e-12)
        steered = hf + float(alpha) * unit
        norm_drift = abs(float(np.linalg.norm(steered)) - float(np.linalg.norm(hf)))
        return steered, norm_drift


class FrozenAttentionBaseline:
    """Genuine frozen-attention OV attribution: dy_frozen = A(X) @ dV holding A(X) fixed."""

    @staticmethod
    def attribute(
        x: torch.Tensor,
        dx: torch.Tensor,
        w_qk: torch.Tensor,
        v_out: torch.Tensor,
        beta: float = 1.0,
        dv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact frozen-attention linear OV output delta A(X) @ dV."""
        _ = v_out
        xf, dxf, w = x.float(), dx.float(), w_qk.float()
        dvf = dxf if dv is None else dv.float()
        attn = torch.softmax(beta * (xf @ w @ xf.transpose(-2, -1)), dim=-1)
        return (attn @ dvf).to(x.dtype)

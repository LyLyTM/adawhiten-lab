"""Toy simulation of AdaWhiten (arXiv:2612.28368): adaptive selection between
whitened and unwhitened low-rank factors for MoE expert compression.

Model
-----
E experts, each a matrix W_e (d x d). A token routed to expert e has input
x ~ N(0, Sigma_e) with an anisotropic, expert-specific covariance. The layer
output y = W_e x feeds a head H (vocab x d); the teacher distribution is
softmax(H y / T). Each expert is compressed to rank r by one of two
candidates with identical parameter budget:

* unwhitened: truncated SVD of W_e (optimal in Frobenius norm);
* whitened:   truncated SVD of W_e Sigma_hat^{1/2}, unwhitened afterwards
  (optimal for activation-weighted reconstruction E||(W-What) x||^2 under
  the calibration covariance Sigma_hat).

Whitening optimises an input-side metric and ignores two things: the
output-side sensitivity of the head (some output directions move the
teacher distribution far more than others) and calibration/eval mismatch
(Sigma_hat is estimated from finitely many, possibly shifted, calibration
tokens, and Sigma_hat^{-1/2} amplifies its smallest eigendirections).
AdaWhiten therefore selects per expert/projection using an estimate of the
teacher-to-student KL change: cached KL gradients plus a Fisher
approximation. Here the Fisher proxy score of a candidate is the exact
second-order term  0.5 * E[ d^T F d ],  d = H (What - W) x / T,
F = diag(p) - p p^T, evaluated on calibration tokens.

Selection strategies compared: always-unwhitened, always-whitened,
recon-select (lower calibration reconstruction error), Fisher-proxy select,
oracle select (lower true eval KL), plus two beyond-paper candidates:
partial whitening (blend Sigma_hat toward identity) and Fisher-whitening
(whiten input side by Sigma and output side by the head/Fisher metric).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Basic linear algebra helpers
# --------------------------------------------------------------------------

def _orth(rng: np.random.Generator, n: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return q


def _sym_pow(a: np.ndarray, p: float) -> np.ndarray:
    """Symmetric matrix power via eigendecomposition (a assumed PSD)."""
    vals, vecs = np.linalg.eigh((a + a.T) / 2.0)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * vals ** p) @ vecs.T


def truncate_svd(w: np.ndarray, r: int) -> np.ndarray:
    u, s, vt = np.linalg.svd(w)
    return (u[:, :r] * s[:r]) @ vt[:r]


def whitened_truncate(w: np.ndarray, sigma: np.ndarray, r: int,
                      ridge: float = 0.0) -> np.ndarray:
    """Rank-r minimiser of E||(W-What)x||^2 for x ~ N(0, sigma)."""
    d = w.shape[1]
    sig = sigma + ridge * np.eye(d) * (np.trace(sigma) / d)
    half = _sym_pow(sig, 0.5)
    inv_half = _sym_pow(sig, -0.5)
    return truncate_svd(w @ half, r) @ inv_half


def partial_whitened_truncate(w: np.ndarray, sigma: np.ndarray, r: int,
                              alpha: float) -> np.ndarray:
    """Whiten with Sigma_alpha = (1-alpha) I + alpha Sigma (trace-matched)."""
    d = w.shape[1]
    scale = np.trace(sigma) / d
    blended = (1.0 - alpha) * scale * np.eye(d) + alpha * sigma
    return whitened_truncate(w, blended, r)


def fisher_whitened_truncate(w: np.ndarray, sigma: np.ndarray,
                             metric: np.ndarray, r: int,
                             ridge: float = 1e-3) -> np.ndarray:
    """Rank-r minimiser of E||L^T (W-What) x||^2, metric = L L^T (output side),
    x ~ N(0, sigma) (input side). Generalised (two-sided) whitening."""
    d_out, d_in = w.shape
    m = metric + ridge * np.eye(d_out) * (np.trace(metric) / d_out)
    chol = np.linalg.cholesky(m)              # m = chol @ chol.T
    half = _sym_pow(sigma, 0.5)
    inv_half = _sym_pow(sigma, -0.5)
    core = truncate_svd(chol.T @ w @ half, r)
    return np.linalg.solve(chol.T, core) @ inv_half


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def kl_teacher_student(logits_t: np.ndarray, logits_s: np.ndarray) -> float:
    p = softmax(logits_t)
    log_p = np.log(np.clip(p, 1e-300, None))
    z = logits_s - logits_s.max(axis=1, keepdims=True)
    log_q = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(np.mean(np.sum(p * (log_p - log_q), axis=1)))


# --------------------------------------------------------------------------
# Problem generation
# --------------------------------------------------------------------------

class Problem:
    """MoE layer toy: experts, covariances, head, calibration/eval tokens."""

    def __init__(self, seed: int = 0, n_experts: int = 16, d: int = 64,
                 vocab: int = 32, cond: float = 100.0,
                 head_aniso: float = 10.0, shift: float = 0.0,
                 calib_n: int = 512, proxy_n: int = 256,
                 eval_n: int = 512, temperature: float = 1.0,
                 cond_spread: float = 1.0, spectrum_floor: float = 0.05,
                 popularity_skew: float = 0.0, shift_spread: float = 0.0):
        # popularity_skew > 0: calibration tokens are split across experts
        # by lognormal popularity (rare experts get few calibration tokens,
        # so their Sigma_hat is noisy); calib_n is then the *mean* count.
        # shift_spread > 0: per-expert calibration shift is drawn around
        # `shift` instead of being identical for every expert.
        rng = np.random.default_rng(seed)
        self.d, self.vocab, self.temperature = d, vocab, temperature
        self.n_experts = n_experts
        # Head: anisotropic sensitivity to output directions.
        uh = _orth(rng, vocab)[:, :vocab]
        vh = _orth(rng, d)
        s_head = np.geomspace(1.0, 1.0 / head_aniso, min(vocab, d))
        self.head = (uh[:, :len(s_head)] * s_head) @ vh[:len(s_head)]
        self.head *= 2.0 / np.sqrt(np.mean(np.sum(self.head ** 2, axis=1)))
        self.experts, self.sigma_eval, self.sigma_calib_true = [], [], []
        self.sigma_hat, self.calib_x, self.proxy_x, self.eval_x = [], [], [], []
        if popularity_skew > 0:
            pop = np.exp(rng.normal(0.0, popularity_skew, n_experts))
            self.popularity = pop / pop.mean()
        else:
            self.popularity = np.ones(n_experts)
        self.calib_counts = np.maximum(
            8, np.round(calib_n * self.popularity)).astype(int)
        for e in range(n_experts):
            # Expert weight: decaying spectrum, random singular vectors.
            u, v = _orth(rng, d), _orth(rng, d)
            s = np.geomspace(1.0, spectrum_floor, d)
            self.experts.append((u * s) @ v.T)
            # Activation covariance: heterogeneous condition number.
            cond_e = cond * float(np.exp(rng.normal(0.0, cond_spread)))
            lam = np.geomspace(cond_e, 1.0, d)
            lam *= d / lam.sum()
            q = _orth(rng, d)
            sigma = (q * lam) @ q.T
            self.sigma_eval.append(sigma)
            # Calibration distribution: mix toward an independent rotation.
            q_alt = _orth(rng, d)
            sigma_alt = (q_alt * lam) @ q_alt.T
            shift_e = float(np.clip(
                shift + rng.normal(0.0, shift_spread), 0.0, 1.0))
            sigma_cal = (1.0 - shift_e) * sigma + shift_e * sigma_alt
            self.sigma_calib_true.append(sigma_cal)
            n_e = int(self.calib_counts[e])
            x_cal = self._sample(rng, sigma_cal, n_e)
            self.calib_x.append(x_cal)
            self.sigma_hat.append((x_cal.T @ x_cal) / max(n_e, 1))
            self.proxy_x.append(self._sample(rng, sigma_cal, proxy_n))
            self.eval_x.append(self._sample(rng, sigma, eval_n))

    @staticmethod
    def _sample(rng: np.random.Generator, sigma: np.ndarray,
                n: int) -> np.ndarray:
        chol = np.linalg.cholesky(sigma + 1e-10 * np.eye(sigma.shape[0]))
        return rng.standard_normal((n, sigma.shape[0])) @ chol.T

    # -- scoring -----------------------------------------------------------
    def logits(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        return (x @ w.T) @ self.head.T / self.temperature

    def expert_kl(self, e: int, w_hat: np.ndarray) -> float:
        """True eval KL contributed by expert e compressed to w_hat."""
        x = self.eval_x[e]
        return kl_teacher_student(self.logits(self.experts[e], x),
                                  self.logits(w_hat, x))

    def total_kl(self, w_hats: list[np.ndarray],
                 weights: np.ndarray | None = None) -> float:
        kls = np.array([self.expert_kl(e, w_hats[e])
                        for e in range(self.n_experts)])
        if weights is None:
            return float(kls.mean())
        w = weights / weights.sum()
        return float(w @ kls)

    def recon_error(self, e: int, w_hat: np.ndarray,
                    x: np.ndarray | None = None) -> float:
        x = self.calib_x[e] if x is None else x
        diff = x @ (self.experts[e] - w_hat).T
        return float(np.mean(np.sum(diff ** 2, axis=1)))

    def fisher_proxy(self, e: int, w_hat: np.ndarray) -> float:
        """Second-order KL estimate on calibration (proxy) tokens."""
        x = self.proxy_x[e]
        p = softmax(self.logits(self.experts[e], x))
        delta = self.logits(w_hat, x) - self.logits(self.experts[e], x)
        quad = np.sum(p * delta ** 2, axis=1) - np.sum(p * delta, axis=1) ** 2
        return float(0.5 * np.mean(quad))

    def fisher_metric(self, e: int) -> np.ndarray:
        """Output-side metric H^T E[diag(p)] H / T^2 on proxy tokens."""
        x = self.proxy_x[e]
        p = softmax(self.logits(self.experts[e], x))
        return (self.head.T * p.mean(axis=0)) @ self.head / self.temperature ** 2


# --------------------------------------------------------------------------
# Candidates and selection
# --------------------------------------------------------------------------

def candidates(prob: Problem, e: int, r: int, ridge: float = 0.0,
               partial_alpha: float | None = None) -> dict[str, np.ndarray]:
    w = prob.experts[e]
    out = {
        "unwhitened": truncate_svd(w, r),
        "whitened": whitened_truncate(w, prob.sigma_hat[e], r, ridge),
    }
    if partial_alpha is not None:
        out["partial"] = partial_whitened_truncate(
            w, prob.sigma_hat[e], r, partial_alpha)
    return out


def select(prob: Problem, r: int, method: str, ridge: float = 0.0,
           partial_alpha: float | None = None,
           rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Per-expert candidate choice. method in {unwhitened, whitened, recon,
    fisher, oracle, random, partial, fisher_whitened}."""
    chosen = []
    for e in range(prob.n_experts):
        cand = candidates(prob, e, r, ridge, partial_alpha)
        if method in ("unwhitened", "whitened", "partial"):
            chosen.append(cand[method])
        elif method == "fisher_whitened":
            chosen.append(fisher_whitened_truncate(
                prob.experts[e], prob.sigma_hat[e], prob.fisher_metric(e), r))
        elif method == "recon":
            scores = {k: prob.recon_error(e, cand[k])
                      for k in ("unwhitened", "whitened")}
            chosen.append(cand[min(scores, key=scores.get)])
        elif method == "fisher":
            scores = {k: prob.fisher_proxy(e, cand[k])
                      for k in ("unwhitened", "whitened")}
            chosen.append(cand[min(scores, key=scores.get)])
        elif method == "oracle":
            scores = {k: prob.expert_kl(e, cand[k])
                      for k in ("unwhitened", "whitened")}
            chosen.append(cand[min(scores, key=scores.get)])
        elif method == "random":
            rng = rng or np.random.default_rng(0)
            chosen.append(cand["whitened" if rng.random() < 0.5
                               else "unwhitened"])
        else:
            raise ValueError(method)
    return chosen


def selection_stats(prob: Problem, r: int, ridge: float = 0.0) -> dict:
    """Per-expert whitened-vs-unwhitened comparisons (true KL, recon, proxy)."""
    rows = []
    for e in range(prob.n_experts):
        cand = candidates(prob, e, r, ridge)
        rows.append({
            "kl_u": prob.expert_kl(e, cand["unwhitened"]),
            "kl_w": prob.expert_kl(e, cand["whitened"]),
            "recon_u": prob.recon_error(e, cand["unwhitened"]),
            "recon_w": prob.recon_error(e, cand["whitened"]),
            "proxy_u": prob.fisher_proxy(e, cand["unwhitened"]),
            "proxy_w": prob.fisher_proxy(e, cand["whitened"]),
        })
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def param_count(d: int, r: int) -> int:
    """Stored parameters of a rank-r factor pair for a d x d expert."""
    return 2 * d * r

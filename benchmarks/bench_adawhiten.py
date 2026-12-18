"""Benchmarks for adawhiten-lab. Run: python benchmarks/bench_adawhiten.py

Default regime (unless a table varies it): 16 experts, d=64, vocab=32,
cond(Sigma)~100 (heterogeneous), head anisotropy 10, mean 512 calibration
tokens/expert split by lognormal popularity (skew 1.2, so rare experts see
only tens of tokens), per-expert calibration shift ~0.3+-0.25, rank r=8.
KL is teacher||student on held-out eval tokens, averaged over experts
(unweighted) and over seeds.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adawhiten_lab.core import (Problem, candidates, fisher_whitened_truncate,
                                kl_teacher_student, param_count,
                                partial_whitened_truncate, selection_stats,
                                softmax)

DEFAULT = dict(popularity_skew=1.2, shift=0.3, shift_spread=0.25)
SEEDS = range(4)


def eval_methods(prob: Problem, r: int, ridge: float = 0.0) -> dict:
    st = selection_stats(prob, r, ridge)
    pick = lambda score_w, score_u: float(
        np.where(score_w < score_u, st["kl_w"], st["kl_u"]).mean())
    out = {
        "unwhitened": float(st["kl_u"].mean()),
        "whitened": float(st["kl_w"].mean()),
        "recon": pick(st["recon_w"], st["recon_u"]),
        "fisher": pick(st["proxy_w"], st["proxy_u"]),
        "oracle": float(np.minimum(st["kl_w"], st["kl_u"]).mean()),
        "frac_whitened_wins": float(np.mean(st["kl_w"] < st["kl_u"])),
        "fisher_agree_oracle": float(np.mean(
            (st["proxy_w"] < st["proxy_u"]) == (st["kl_w"] < st["kl_u"]))),
    }
    fw = [prob.expert_kl(e, fisher_whitened_truncate(
        prob.experts[e], prob.sigma_hat[e], prob.fisher_metric(e), r))
        for e in range(prob.n_experts)]
    out["fisher_whitened"] = float(np.mean(fw))
    return out


def sweep(label, values, make_kwargs, r=8, ridge=0.0, seeds=SEEDS):
    print(f"\n== {label} ==")
    print(f"{'value':>10} {'unwh':>8} {'whit':>8} {'recon':>8} {'fisher':>8} "
          f"{'oracle':>8} {'fishW':>8} {'fracW':>6}")
    for v in values:
        rows = [eval_methods(Problem(seed=s, **make_kwargs(v)), r,
                             ridge(v) if callable(ridge) else ridge)
                for s in seeds]
        m = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
        print(f"{v:>10} {m['unwhitened']:8.5f} {m['whitened']:8.5f} "
              f"{m['recon']:8.5f} {m['fisher']:8.5f} {m['oracle']:8.5f} "
              f"{m['fisher_whitened']:8.5f} {m['frac_whitened_wins']:6.2f}")


def main():
    t0 = time.time()
    print("AdaWhiten toy benchmarks (KL teacher||student, lower is better)")

    # 1. Rank sweep in the default regime.
    print("\n== 1. rank r (default regime) ==")
    print(f"{'r':>4} {'params%':>8} {'unwh':>8} {'whit':>8} {'fisher':>8} "
          f"{'oracle':>8} {'fishW':>8} {'fracW':>6}")
    probs = [Problem(seed=s, **DEFAULT) for s in SEEDS]
    for r in [2, 4, 8, 16, 24]:
        rows = [eval_methods(p, r) for p in probs]
        m = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
        print(f"{r:>4} {100*param_count(64, r)/64**2:7.1f}% "
              f"{m['unwhitened']:8.5f} {m['whitened']:8.5f} {m['fisher']:8.5f} "
              f"{m['oracle']:8.5f} {m['fisher_whitened']:8.5f} "
              f"{m['frac_whitened_wins']:6.2f}")

    # 2-6. One-variable sweeps.
    sweep("2. cond(Sigma) (clean: no skew/shift)", [1, 3, 10, 30, 100, 300, 1000],
          lambda v: dict(cond=float(v)))
    sweep("3. head anisotropy (default regime)", [1, 3, 10, 30, 100],
          lambda v: dict(DEFAULT, head_aniso=float(v)))
    sweep("4. mean calibration tokens/expert (skew on)",
          [64, 128, 256, 512, 1024, 4096],
          lambda v: dict(DEFAULT, calib_n=int(v)))
    sweep("5. whitening ridge eps (relative)", [0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0],
          lambda v: dict(DEFAULT), ridge=lambda v: float(v))
    sweep("6. calibration shift (spread 0.25)", [0, 0.15, 0.3, 0.5, 0.75, 1.0],
          lambda v: dict(DEFAULT, shift=float(v)))

    # 7. Partial whitening vs binary selection.
    print("\n== 7. partial whitening alpha (0=unwhitened, 1=whitened) ==")
    for alpha in [0, 0.25, 0.5, 0.7, 0.85, 1.0]:
        kls = []
        for p in probs:
            kls.append(np.mean([p.expert_kl(e, partial_whitened_truncate(
                p.experts[e], p.sigma_hat[e], 8, alpha))
                for e in range(p.n_experts)]))
        print(f"alpha={alpha:<5} KL={np.mean(kls):.5f}")
    rows = [eval_methods(p, 8) for p in probs]
    print(f"fisher-select KL={np.mean([r['fisher'] for r in rows]):.5f}  "
          f"oracle KL={np.mean([r['oracle'] for r in rows]):.5f}")

    # 8. Fisher-whitened candidate under noisy output metric.
    print("\n== 8. Fisher-whitened with noisy head metric ==")
    rng = np.random.default_rng(7)
    for noise in [0, 0.1, 0.3, 1.0, 3.0]:
        kls = []
        for p in probs:
            per = []
            for e in range(p.n_experts):
                h_noisy = p.head + noise * p.head.std() * rng.standard_normal(p.head.shape)
                x = p.proxy_x[e]
                pr = softmax(p.logits(p.experts[e], x))
                metric = (h_noisy.T * pr.mean(axis=0)) @ h_noisy
                per.append(p.expert_kl(e, fisher_whitened_truncate(
                    p.experts[e], p.sigma_hat[e], metric, 8)))
            kls.append(np.mean(per))
        print(f"metric noise={noise:<4} KL={np.mean(kls):.5f}")

    # 9. Proxy quality vs proxy tokens; proxy on eval distribution.
    print("\n== 9. Fisher proxy tokens (calibration distribution) ==")
    for proxy_n in [16, 32, 64, 128, 256, 1024]:
        rows = [eval_methods(Problem(seed=s, proxy_n=proxy_n, **DEFAULT), 8)
                for s in SEEDS]
        print(f"proxy_n={proxy_n:<5} fisher KL={np.mean([r['fisher'] for r in rows]):.5f} "
              f"oracle KL={np.mean([r['oracle'] for r in rows]):.5f} "
              f"agree={np.mean([r['fisher_agree_oracle'] for r in rows]):.3f}")
    rows = []
    for s in SEEDS:
        p = Problem(seed=s, **DEFAULT)
        p.proxy_x = [x[:256] for x in p.eval_x]  # proxy sees eval distribution
        rows.append(eval_methods(p, 8))
    print(f"proxy on eval dist fisher KL={np.mean([r['fisher'] for r in rows]):.5f} "
          f"agree={np.mean([r['fisher_agree_oracle'] for r in rows]):.3f}")

    # 10. Heterogeneity / correlation structure.
    print("\n== 10. per-expert heterogeneity (default, r=8) ==")
    stats = [selection_stats(p, 8) for p in probs]
    cat = {k: np.concatenate([st[k] for st in stats]) for k in stats[0]}
    print(f"experts where whitened wins KL: {np.mean(cat['kl_w'] < cat['kl_u']):.3f}")
    print(f"experts where whitened wins calib recon: "
          f"{np.mean(cat['recon_w'] < cat['recon_u']):.3f}")
    print(f"corr(recon gain, KL gain) = "
          f"{np.corrcoef(cat['recon_u']-cat['recon_w'], cat['kl_u']-cat['kl_w'])[0,1]:.3f}")
    print(f"corr(proxy diff, KL diff) = "
          f"{np.corrcoef(cat['proxy_w']-cat['proxy_u'], cat['kl_w']-cat['kl_u'])[0,1]:.3f}")
    print(f"mean |KL_w - KL_u| = {np.mean(np.abs(cat['kl_w']-cat['kl_u'])):.5f}, "
          f"max = {np.max(np.abs(cat['kl_w']-cat['kl_u'])):.5f}")

    # 11. Joint top-2 routing: independent vs joint Fisher selection.
    print("\n== 11. joint top-2 selection (weights 0.7/0.3) ==")
    rng = np.random.default_rng(11)
    res = {k: [] for k in ["unwhitened", "whitened", "indep_fisher",
                           "joint_fisher", "joint_oracle"]}
    for p in probs:
        cand = [candidates(p, e, 8) for e in range(p.n_experts)]
        for _ in range(32):
            e1, e2 = rng.choice(p.n_experts, size=2, replace=False)
            sigma = 0.5 * (p.sigma_eval[e1] + p.sigma_eval[e2])
            x = Problem._sample(rng, sigma, 384)
            y_t = 0.7 * x @ p.experts[e1].T + 0.3 * x @ p.experts[e2].T
            logits_t = y_t @ p.head.T / p.temperature
            combos = {}
            for a in ("unwhitened", "whitened"):
                for b in ("unwhitened", "whitened"):
                    y = 0.7 * x @ cand[e1][a].T + 0.3 * x @ cand[e2][b].T
                    combos[(a, b)] = kl_teacher_student(
                        logits_t, y @ p.head.T / p.temperature)
            res["unwhitened"].append(combos[("unwhitened", "unwhitened")])
            res["whitened"].append(combos[("whitened", "whitened")])
            res["joint_oracle"].append(min(combos.values()))
            pick_i = tuple(
                "whitened" if p.fisher_proxy(e, cand[e]["whitened"])
                < p.fisher_proxy(e, cand[e]["unwhitened"]) else "unwhitened"
                for e in (e1, e2))
            res["indep_fisher"].append(combos[pick_i])
            # Joint proxy: Fisher quad of the summed logit delta on proxy tokens.
            xp = p.proxy_x[e1]
            pr = softmax(logits_t[:len(xp)] if len(xp) <= len(x) else logits_t)
            best, best_score = None, np.inf
            for a in ("unwhitened", "whitened"):
                for b in ("unwhitened", "whitened"):
                    dy = (0.7 * xp @ (cand[e1][a] - p.experts[e1]).T
                          + 0.3 * xp @ (cand[e2][b] - p.experts[e2]).T)
                    delta = dy @ p.head.T / p.temperature
                    score = 0.5 * np.mean(
                        np.sum(pr * delta**2, axis=1)
                        - np.sum(pr * delta, axis=1)**2)
                    if score < best_score:
                        best, best_score = (a, b), score
            res["joint_fisher"].append(combos[best])
    for k, v in res.items():
        print(f"{k:<14} KL={np.mean(v):.5f}")

    # 12. Popularity weighting and rare experts.
    print("\n== 12. popularity-weighted KL vs unweighted ==")
    for name in ["unwhitened", "whitened", "fisher", "oracle"]:
        unw, wtd = [], []
        for p in probs:
            st = selection_stats(p, 8)
            if name == "unwhitened":
                per = st["kl_u"]
            elif name == "whitened":
                per = st["kl_w"]
            elif name == "fisher":
                per = np.where(st["proxy_w"] < st["proxy_u"],
                               st["kl_w"], st["kl_u"])
            else:
                per = np.minimum(st["kl_w"], st["kl_u"])
            unw.append(per.mean())
            wtd.append(np.average(per, weights=p.popularity))
        print(f"{name:<12} unweighted={np.mean(unw):.5f} weighted={np.mean(wtd):.5f}")

    # 13. Temperature.
    sweep("13. teacher temperature", [0.5, 1.0, 2.0, 4.0],
          lambda v: dict(DEFAULT, temperature=float(v)))

    # 14. Cost accounting.
    print("\n== 14. selection cost accounting (E=16, d=64, r=8) ==")
    print(f"params/expert dense={64*64}, rank-8 pair={param_count(64, 8)} "
          f"({100*param_count(64, 8)/64**2:.1f}%)")
    print("exhaustive full-model eval per candidate: 2E=32 full passes")
    print("Fisher proxy: 1 calibration pass (cached p) + 2E local delta "
          "matmuls on proxy tokens; no full-model re-evaluation")

    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

import unittest

import numpy as np

from adawhiten_lab.core import (Problem, candidates, fisher_whitened_truncate,
                                kl_teacher_student, param_count,
                                partial_whitened_truncate, select,
                                selection_stats, softmax, truncate_svd,
                                whitened_truncate)


def small_problem(**kw):
    kw.setdefault("n_experts", 6)
    kw.setdefault("d", 32)
    kw.setdefault("vocab", 16)
    kw.setdefault("calib_n", 256)
    kw.setdefault("proxy_n", 128)
    kw.setdefault("eval_n", 256)
    return Problem(seed=3, **kw)


class TestTruncation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.w = rng.standard_normal((24, 24))
        a = rng.standard_normal((24, 24))
        self.sigma = a @ a.T / 24 + 0.1 * np.eye(24)

    def test_rank(self):
        self.assertEqual(np.linalg.matrix_rank(truncate_svd(self.w, 5)), 5)
        self.assertEqual(
            np.linalg.matrix_rank(whitened_truncate(self.w, self.sigma, 5)), 5)
        self.assertEqual(
            np.linalg.matrix_rank(partial_whitened_truncate(
                self.w, self.sigma, 5, 0.5)), 5)

    def test_full_rank_exact(self):
        np.testing.assert_allclose(truncate_svd(self.w, 24), self.w, atol=1e-10)
        np.testing.assert_allclose(
            whitened_truncate(self.w, self.sigma, 24), self.w, atol=1e-8)

    def test_unwhitened_optimal_frobenius(self):
        best = np.linalg.norm(self.w - truncate_svd(self.w, 5))
        rng = np.random.default_rng(1)
        for _ in range(20):
            cand = rng.standard_normal((24, 5)) @ rng.standard_normal((5, 24))
            self.assertLessEqual(best, np.linalg.norm(self.w - cand) + 1e-9)

    def test_whitened_optimal_activation_error(self):
        def err(w_hat):
            d = self.w - w_hat
            return np.trace(d @ self.sigma @ d.T)
        w_wh = whitened_truncate(self.w, self.sigma, 5)
        self.assertLessEqual(err(w_wh), err(truncate_svd(self.w, 5)) + 1e-9)
        rng = np.random.default_rng(2)
        for _ in range(20):
            cand = rng.standard_normal((24, 5)) @ rng.standard_normal((5, 24))
            self.assertLessEqual(err(w_wh), err(cand) + 1e-9)

    def test_whitened_identity_sigma_equals_unwhitened(self):
        np.testing.assert_allclose(
            whitened_truncate(self.w, np.eye(24), 5),
            truncate_svd(self.w, 5), atol=1e-10)

    def test_partial_alpha_endpoints(self):
        scale = np.trace(self.sigma) / 24
        np.testing.assert_allclose(
            partial_whitened_truncate(self.w, self.sigma, 5, 0.0),
            truncate_svd(self.w, 5), atol=1e-10)
        np.testing.assert_allclose(
            partial_whitened_truncate(self.w, self.sigma, 5, 1.0),
            whitened_truncate(self.w, self.sigma, 5), atol=1e-10)
        self.assertGreater(scale, 0)

    def test_fisher_whitened_optimal_weighted_error(self):
        rng = np.random.default_rng(4)
        b = rng.standard_normal((24, 24))
        metric = b @ b.T / 24 + 0.1 * np.eye(24)

        def err(w_hat):
            d = self.w - w_hat
            return np.trace(d.T @ metric @ d @ self.sigma)

        w_fw = fisher_whitened_truncate(self.w, self.sigma, metric, 5,
                                        ridge=0.0)
        self.assertLessEqual(err(w_fw), err(truncate_svd(self.w, 5)) + 1e-8)
        self.assertLessEqual(
            err(w_fw),
            err(whitened_truncate(self.w, self.sigma, 5)) + 1e-8)
        for _ in range(20):
            cand = rng.standard_normal((24, 5)) @ rng.standard_normal((5, 24))
            self.assertLessEqual(err(w_fw), err(cand) + 1e-8)

    def test_param_count(self):
        self.assertEqual(param_count(64, 8), 1024)
        self.assertEqual(param_count(64, 32), 4096)


class TestProblem(unittest.TestCase):
    def test_shapes_and_counts(self):
        p = small_problem(popularity_skew=1.0)
        self.assertEqual(len(p.experts), 6)
        self.assertEqual(p.experts[0].shape, (32, 32))
        self.assertEqual(p.head.shape, (16, 32))
        self.assertTrue(np.all(p.calib_counts >= 8))
        self.assertAlmostEqual(float(p.popularity.mean()), 1.0, places=10)

    def test_no_skew_equal_counts(self):
        p = small_problem()
        self.assertTrue(np.all(p.calib_counts == 256))

    def test_exact_expert_zero_kl(self):
        p = small_problem()
        self.assertAlmostEqual(p.expert_kl(0, p.experts[0]), 0.0, places=12)
        self.assertAlmostEqual(p.fisher_proxy(0, p.experts[0]), 0.0, places=12)

    def test_kl_nonnegative_and_softmax_rows(self):
        rng = np.random.default_rng(5)
        z = rng.standard_normal((50, 10))
        np.testing.assert_allclose(softmax(z).sum(axis=1), 1.0, atol=1e-12)
        self.assertGreaterEqual(
            kl_teacher_student(z, rng.standard_normal((50, 10))), 0.0)

    def test_fisher_proxy_approximates_kl_for_small_delta(self):
        p = small_problem()
        cand = candidates(p, 0, 28)  # near-exact compression: small delta
        proxy = p.fisher_proxy(0, cand["whitened"])
        # Proxy is on calibration tokens, KL on eval tokens; both small and
        # same order of magnitude.
        kl = p.expert_kl(0, cand["whitened"])
        self.assertLess(abs(proxy - kl), 0.5 * max(proxy, kl) + 1e-4)

    def test_recon_select_picks_whitened_on_calibration(self):
        # Whitened factor minimises the very metric recon-select measures,
        # so recon selection is (near-)vacuous on calibration data.
        p = small_problem(popularity_skew=1.2, shift=0.3, shift_spread=0.25)
        st = selection_stats(p, 4)
        self.assertTrue(np.all(st["recon_w"] <= st["recon_u"] + 1e-9))

    def test_oracle_bounds_selection(self):
        p = small_problem(popularity_skew=1.2, shift=0.3, shift_spread=0.25)
        oracle = p.total_kl(select(p, 4, "oracle"))
        for method in ("unwhitened", "whitened", "recon", "fisher", "random"):
            self.assertLessEqual(oracle, p.total_kl(select(p, 4, method))
                                 + 1e-12)

    def test_fisher_select_beats_always_whitened_under_shift(self):
        # Averaged over seeds: heavy calibration shift makes always-whiten
        # harmful and Fisher selection should recover most of the gap.
        fisher, whitened, oracle = [], [], []
        for seed in range(4):
            p = Problem(seed=seed, n_experts=12, d=48, vocab=24,
                        calib_n=256, proxy_n=256, eval_n=384,
                        popularity_skew=1.2, shift=0.6, shift_spread=0.3)
            fisher.append(p.total_kl(select(p, 6, "fisher")))
            whitened.append(p.total_kl(select(p, 6, "whitened")))
            oracle.append(p.total_kl(select(p, 6, "oracle")))
        self.assertLess(np.mean(fisher), np.mean(whitened))
        self.assertLess(np.mean(oracle), np.mean(fisher) + 0.01)

    def test_select_rejects_unknown_method(self):
        p = small_problem()
        with self.assertRaises(ValueError):
            select(p, 4, "bogus")

    def test_weighted_total_kl(self):
        p = small_problem(popularity_skew=1.0)
        hats = select(p, 4, "whitened")
        uniform = p.total_kl(hats)
        weighted = p.total_kl(hats, weights=p.popularity)
        self.assertGreater(uniform, 0)
        self.assertGreater(weighted, 0)
        self.assertNotAlmostEqual(uniform, weighted, places=6)


if __name__ == "__main__":
    unittest.main()

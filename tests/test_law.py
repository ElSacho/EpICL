"""Checks of the law's algebra that need no weights (a few seconds): identity warps give closed forms."""
import numpy as np
import pytest
import torch
from scipy.stats import t as student

from epicl import gp, law

BINS, T = 32, 5


def mixture(w, mu, var_f, noise, nu, wp=None) -> dict:
    w, mu, var_f, noise, nu = (torch.as_tensor(np.asarray(v, dtype=np.float64)) for v in (w, mu, var_f, noise, nu))
    K = len(w)
    g = torch.Generator().manual_seed(0)
    a = torch.randn(K, T, T, generator=g, dtype=torch.float64) * 0.3
    cov = a @ a.transpose(1, 2) + torch.diag_embed(var_f.expand(K, T))          # any PSD function covariance
    return dict(w=w, nu=nu, mu=mu.expand(K, T).clone(), var_f=cov.diagonal(dim1=-2, dim2=-1).clone(),
                noise=noise.expand(K, T).clone(), cov=cov,
                wp=torch.zeros(K, T, 3 * BINS - 1, dtype=torch.float64) if wp is None else wp)


def test_warp_round_trip():
    p = torch.randn(T, 3 * BINS - 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    y = torch.linspace(-6, 6, 101, dtype=torch.float64).expand(T, -1)
    z, logd = gp.warp(y, p, BINS)
    assert torch.allclose(gp.unwarp(z, p, BINS), y, atol=1e-10)
    assert (z.diff(dim=-1) > 0).all()                                           # monotone
    h = 1e-6
    num = (gp.warp(y + h, p, BINS)[0] - gp.warp(y - h, p, BINS)[0]) / (2 * h)
    inside = (y.abs() < 3.9) & (y.abs() > 0.01)
    assert torch.allclose(logd.exp()[inside], num[inside], rtol=1e-4)


def test_plain_identity_warp():
    d = mixture([1.0], [[0.3]], [0.5], [0.2], [12.0])
    s = law.split(d, BINS)
    assert torch.allclose(s["mean"], d["mu"][0], atol=1e-10)
    assert torch.allclose(s["epi2"], d["var_f"][0], rtol=1e-4)                   # E r = 1: Var E[y | f, r] = Var f
    assert torch.allclose(s["alea2"], d["noise"][0], rtol=1e-4)
    a = np.array([0.05, 0.5, 0.95])
    tot = (d["var_f"][0] + d["noise"][0]).numpy()
    ref = 0.3 + np.sqrt(tot * 10 / 12)[:, None] * student.ppf(a, 12)
    assert np.allclose(law.quantiles(d, a, BINS).numpy(), ref, atol=1e-10)


def test_mixture_identity_warp():
    d = mixture([0.7, 0.3], [[0.0], [1.0]], [0.4], [0.1], [8.0, 30.0])
    s = law.split(d, BINS)
    w, mu = d["w"][:, None], d["mu"]
    mean = (w * mu).sum(0)
    assert torch.allclose(s["mean"], mean, atol=1e-10)
    assert torch.allclose(s["epi2"], (w * (d["var_f"] + (mu - mean) ** 2)).sum(0), rtol=1e-4)
    assert torch.allclose(s["alea2"], (w * d["noise"]).sum(0), rtol=1e-4)
    a = np.array([0.1, 0.5, 0.9])
    q = law.quantiles(d, a, BINS).numpy()
    tot = (d["var_f"] + d["noise"]).numpy()
    nu = d["nu"].numpy()[:, None]
    cdf = sum(d["w"][k].item() * student.cdf((q - d["mu"][k].numpy()[:, None]) / np.sqrt(tot[k] * (nu[k] - 2) / nu[k])[:, None], nu[k])
              for k in range(2))
    assert np.allclose(cdf, a, atol=1e-4)


@pytest.mark.parametrize("noise", [True, False])
def test_sample_matches_moments(noise):
    p = 0.3 * torch.randn(2, T, 3 * BINS - 1, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    d = mixture([0.6, 0.4], [[0.0], [0.5]], [0.3], [0.2], [9.0, 15.0], p)
    y = law.sample(d, 200000, noise, BINS, torch.Generator().manual_seed(3))
    if noise:
        s = law.split(d, BINS)
        assert torch.allclose(y.mean(0), s["mean"], atol=0.01)
        assert torch.allclose(y.var(0), s["epi2"] + s["alea2"], rtol=0.03)
    else:                                                 # the mean function: its spread is the epistemic part
        s = law.split(d, BINS)
        assert torch.allclose(y.mean(0), s["mean"], atol=0.01) and torch.allclose(y.var(0), s["epi2"], rtol=0.03)
        q = law.mean_quantiles(d, np.array([0.1, 0.5, 0.9]), BINS)             # and its exact quantiles
        assert torch.allclose(torch.quantile(y, torch.tensor([0.1, 0.5, 0.9], dtype=y.dtype), dim=0).T, q, atol=0.02)


trapz = getattr(np, "trapezoid", None) or np.trapz


def two(d: dict) -> dict:
    """The law at the first two targets."""
    return {k: (v if v.dim() == 1 else v[:, :2, :2] if k == "cov" else v[:, :2]) for k, v in d.items()}


def warped_mixture() -> dict:
    p = 0.3 * torch.randn(2, T, 3 * BINS - 1, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    return mixture([0.6, 0.4], [[0.0], [0.5]], [0.3], [0.2], [9.0, 15.0], p)


def test_cdf_density_quantiles_agree():
    d = warped_mixture()
    a = np.array([0.02, 0.3, 0.5, 0.9])
    q = law.quantiles(d, a, BINS)
    for j in range(len(a)):                                                     # the CDF at the quantile is its level
        assert np.allclose(law.marginal_cdf(d, q[:, j], BINS).numpy(), a[j], atol=2e-4)
    y, h = q[:, 1], 1e-5                                                        # the density is the CDF's derivative
    num = (law.marginal_cdf(d, y + h, BINS) - law.marginal_cdf(d, y - h, BINS)) / (2 * h)
    assert torch.allclose(law.marginal_logpdf(d, y, BINS).exp(), num, rtol=1e-5)


def test_joint_density_is_a_density():
    d = two(warped_mixture())
    g = np.linspace(-8, 8, 121)
    L = np.array([[float(law.joint_logpdf(d, torch.tensor([a, b]), BINS)) for b in g] for a in g])
    assert abs(trapz(trapz(np.exp(L), g, axis=1), g) - 1) < 2e-2                # it integrates to 1 (a coarse grid)
    fine = np.linspace(-9, 9, 1201)                                             # and its integral over y2 is y1's marginal
    for a in (-1.2, 0.0, 0.4, 1.5):
        row = np.array([float(law.joint_logpdf(d, torch.tensor([a, b]), BINS)) for b in fine])
        marg = float(law.marginal_logpdf(d, torch.tensor([a, 0.0]), BINS)[0])
        assert abs(np.log(trapz(np.exp(row), fine)) - marg) < 2e-3
    one = {k: (v if v.dim() == 1 else v[:, :1, :1] if k == "cov" else v[:, :1]) for k, v in d.items()}
    y = torch.tensor([0.3])
    assert torch.allclose(law.joint_logpdf(one, y, BINS), law.marginal_logpdf(one, y, BINS)[0])


def normal_law(mean, sd):
    """Kumo-like marginals: the 999 quantiles of N(mean_t, sd_t^2)."""
    from scipy.stats import norm
    from epicl.copula import QuantileLaw
    lv = np.arange(1, 1000) / 1000
    return QuantileLaw(torch.as_tensor(np.asarray(mean)[:, None] + np.asarray(sd)[:, None] * norm.ppf(lv)))


def test_quantile_law():
    from scipy.stats import norm
    F = normal_law([0.0, 2.0], [1.0, 0.5])
    p = torch.tensor([1e-4, 0.001, 0.2, 0.5, 0.97, 0.9995], dtype=torch.float64).expand(2, -1)
    assert torch.allclose(F.cdf(F.icdf(p)), p, atol=1e-9)                       # cdf inverts icdf, tails included
    z = np.linspace(-2.5, 2.5, 11)
    y = torch.as_tensor(np.stack([z, 2 + 0.5 * z]))
    assert np.allclose(F.cdf(y).numpy(), norm.cdf(z), atol=1e-3)
    assert np.allclose(F.logpdf(y).numpy(), np.stack([norm.logpdf(z), norm.logpdf(z) - np.log(0.5)]), atol=5e-2)   # linear cells
    assert torch.allclose(F.mean(), torch.tensor([0.0, 2.0], dtype=torch.float64), atol=1e-3)
    assert torch.allclose(F.var(), torch.tensor([1.0, 0.25], dtype=torch.float64), rtol=1e-2)


@pytest.mark.parametrize("views", ["one draw", "mixtures"])
def test_copula_density(views):
    from epicl import copula
    d = two(warped_mixture())
    one = {k: (v[:1] if k != "w" else torch.ones(1, dtype=torch.float64)) for k, v in d.items()}
    vs = [one] if views == "one draw" else [d | {"w": d["w"] / 2}, one | {"w": one["w"] / 2}]
    F = normal_law([1.0, -1.0], [2.0, 0.7])
    n = 40
    u = torch.as_tensor((np.arange(n) + 0.5) / n).expand(2, -1)
    y = F.icdf(u)
    lm = F.logpdf(y)
    c = np.exp([[float(copula.joint_logpdf(vs, F, torch.stack([y[0, i], y[1, j]]), BINS) - lm[0, i] - lm[1, j])
                 for j in range(n)] for i in range(n)])
    assert abs(c.mean() - 1) < 2e-2 and np.abs(c.mean(1) - 1)[3:-3].max() < 5e-2  # a copula density: uniform margins
    # joint draws: Kumo-like marginals exactly, the views' dependence
    s = copula.mix_sample(vs, F, 40000, True, BINS, torch.Generator().manual_seed(0))
    assert torch.allclose(s.mean(0), F.mean(), atol=0.03) and torch.allclose(s.var(0), F.var(), rtol=0.05)
    e2, a2 = copula.mix_split(vs, F, BINS)
    assert torch.allclose(e2 + a2, F.var()) and (e2 > 0).all() and (a2 > 0).all()

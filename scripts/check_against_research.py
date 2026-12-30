"""Check that the package computes what the research code computes, model by model, on the same data, on CPU, each
model at its training jitter (coverage.jitter on every Cholesky, coverage.loss_jit on the targets' noise). One
difference by design: at the targets the research code scales the jitter by the mean variance of the block, the package
by each row's own, so that a row's law does not depend on the rows predicted with it. set_jitter and loss_jit below put
the package's jitter on the research code. Two research functions keep the block's own inside (bayes_risk.split_moments,
ml_frozen.head_corr): their quantities are compared within 3 jitters, and exactly with --jitter 0.

Research side: plot_run.load_run(run): KumoDeepGP for a plain head, warp_hyper_infer.WarpKztrunkModel (32 draws, seed 0)
for a latent one. Compared, in the context-standardised y:
    parts      each draw's mu, function variance, noise, warp parameters, posterior dof, weight (KumoDeepGP._raw /
               WarpKztrunkModel.draws)
    quantiles  t quantiles warped back (TabICL_DeepGP.compute_quantiles) / mixture_grid + grid_quantiles
    split      mean, epi2, alea2 of bayes_risk.split_moments (plain); for a latent, its mean against grid_mean and its
               mean and total variance against Monte Carlo draws of the research mixture (it has no quadrature split)
    joint      the joint log-density of the targets against tabicl_deepgp.tp_nll (plain, exact kernel)
--rff D: both sides read the kernel through D random Fourier features: the plain head as KumoDeepGP(kernel="kvv_rff")
(gp_condition's low-rank path), a latent one's draws as nature/benchmark/ml_frozen.tp_draws_rff (float32 outputs, so a
looser tolerance; no research sampler for it, so only the draws, quantiles and grid mean).
--estimators M: M views of Kumo-Tabular's recipe (nature/benchmark/ml_members.recipe_members), each member through the
research model, flipped members reflected (ml_members.reflect), the components weighted 1 / M; compared: the views'
features and signs, the components, the mixture's quantiles (mixture_grid) and its mean against grid_mean.
--copula: KumoEpiRegressor against the research copula. Kumo-Tabular's quantiles against epi_eval.label_kumo.Kumo (same
size, n_estimators, reseeded). One view of a plain head: kumo_copula.KumoCopula's parts and new_bayes_risk/run.py
copula_split (exact), the copula density against the t copula in closed form, and predict_copula against the R and
degrees of freedom of the classification experiments (ml_frozen.head_corr, kumo_copula.head_dof). Latent or several views: the split
against coverage.py's mix_intervals on the package's views, each through its copula_map (members_copula), scaled to
Kumo's variance (predict_lat); a different quadrature (float32 grids there), so a looser tolerance. In both cases
Kumo's CDF and density against TabICLv2's QuantileDistribution (run.py's law).
--amortised: KumoEpiRegressor(amortised=True) against the trained copula it was exported from
(kumo_copula.KumoCopulaGP, amortised, on kumo_deepgp.kumo_members): each estimator's inputs, target and sign, Kumo-Tabular's
quantiles (epi_eval.label_kumo.Kumo, reseeded), each estimator's correlation and degrees of freedom
(ml_frozen.head_corr, R + cop_jit I there, the same divided by 1 + cop_jit here), the copula term of
ml_frozen.copula_part, and with one estimator the split of new_bayes_risk/run.py's copula_split.
--tfm: EpiCopulaRegressor given TabICLv2's 999 quantiles (8 estimators) against the parts of the research TabICLv2-Epi
(ml_baselines.EpiCopula): the marginal density and CDF of QuantileToDistribution, and the copula term of
ml_frozen.copula_part on head_corr / head_dof. Plain models, one view.
About 1 minute and 3 GB of RAM per Kumo L model.

    EPICL_RESEARCH=/path/to/research_repo PYTHONPATH=src python scripts/check_against_research.py --weights release_weights

EPICL_RESEARCH: the research repository (the TabICL fork, with outputs/exp/, plot_run.py and nature/); the old sdm that
its Kumo heads import is read from the kumo_nvidia folder next to it.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

assert "EPICL_RESEARCH" in os.environ, "set EPICL_RESEARCH to the research repository"
RESEARCH = Path(os.environ["EPICL_RESEARCH"]).expanduser().resolve()
sys.path[:0] = [str(RESEARCH), str(RESEARCH / "src"), str(RESEARCH.parent / "kumo_nvidia"),
                str(RESEARCH / "nature/bayes_risk"), str(RESEARCH / "nature/new_al"), str(RESEARCH / "nature/benchmark"),
               str(RESEARCH / "nature/new_bayes_risk")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ALPHAS = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])


def set_jitter(jit: float, t: int = 0) -> None:
    """coverage.jitter: jit x the mean diagonal (at least 1) on every Cholesky of the research GP code. On a block of
    the t targets, the package's jitter instead: jit x each row's own diagonal (at least 1). The context has another
    number of rows."""
    import tabiclv2.model.tabicl_deepgp as dgp
    chol = dgp.__dict__.setdefault("_chol_orig", dgp._chol)

    def jittered(a):
        d = a.diagonal(dim1=-2, dim2=-1)
        return chol(a + jit * torch.diag_embed(d.clamp_min(1.0) if a.shape[-1] == t else
                                               d.mean(-1, keepdim=True).clamp_min(1.0).expand_as(d)))
    dgp._chol = jittered if jit else chol


def loss_jit(f2, s2, jit: float):
    """The loss's jitter of the targets on their noise, row by row (the package's; coverage.loss_jit: the block's mean)."""
    return s2 + jit * (f2 + s2).clamp_min(1.0)


def members(run: str, xc, ys, xq, jit: float, draws: int, M: int) -> dict:
    """EpICL (M) / EpICL-Lat (M) on the research side: the components of every recipe member (module docstring)."""
    import tabiclv2.model.tabicl_deepgp as dgp
    from ml_members import recipe_members, reflect
    from plot_run import load_run
    from tabiclv2.model.warp_hyper_infer import grid_mean, grid_quantiles, mixture_grid
    set_jitter(jit, len(xq))
    cwd = os.getcwd()
    os.chdir(RESEARCH)
    try:
        m = load_run(run, "outputs", torch.device("cpu"))[0]
    finally:
        os.chdir(cwd)
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    y = torch.as_tensor(ys, dtype=torch.float32)[None]
    views = recipe_members(x, y, M)
    comps = []
    with torch.no_grad():
        for xi, s in views:
            if type(m).__name__ == "KumoDeepGP":
                out = m._raw(xi, s * y).double()
                R_, ker, amp, w = m.gp_rank_out, m.gp_kernel, m.amp_dim, m.warp
                core = dgp.strip_warp(out, R_, ker, amp, w)
                mu, sig = dgp.gp_params(core, R_, ker, None, amp)[:2]
                epi = dgp.gp_moments(core, R_, ker, None, amp)[1]
                d = dict(mu=mu, var_f=epi ** 2, noise=loss_jit(epi ** 2, sig ** 2, jit), wp=dgp.gp_warp(out, R_, ker, w, amp),
                         nu=torch.tensor([m._nu_float(y)]), w=torch.ones(1))
            else:
                m.k = draws
                e = m.draws(xi, s * y)
                f2 = e["cov_f"].diagonal(dim1=-2, dim2=-1)
                d = dict(mu=e["mu"], var_f=f2, noise=loss_jit(f2, e["noise"], jit), wp=e["wp"], nu=e["nu"], w=e["logw"].exp())
            if s < 0:
                d["mu"], d["wp"] = -d["mu"], reflect(d["wp"], 32)
            d["w"] = d["w"] / M
            comps.append(d)
    R = {k: torch.cat([d[k] for d in comps]) for k in comps[0]}
    ge, Fm = mixture_grid(R["mu"], R["var_f"] + R["noise"], R["w"], R["nu"], R["wp"], ("spline", 32, "point"))
    R["quantiles"], R["grid_mean"] = grid_quantiles(ge, Fm, ALPHAS), grid_mean(ge, Fm)
    R["views_x"] = torch.cat([v[0][0] for v in views], 1)
    R["views_sign"] = torch.tensor([v[1] for v in views])
    set_jitter(0.0)
    return {k: v.detach().double().cpu().numpy() for k, v in R.items()}


def research(run: str, xc, ys, xq, jit: float, draws: int, rff: int | None, yt=None) -> dict:
    import tabiclv2.model.tabicl_deepgp as dgp
    from plot_run import load_run
    from tabiclv2.model.tabicl_deepgp import gp_moments, gp_params, gp_warp, strip_warp, t_quantiles
    from tabiclv2.model.warp import warp_inverse
    from tabiclv2.model.warp_hyper_infer import grid_mean, grid_quantiles, mixture_grid
    set_jitter(jit, len(xq))
    cwd = os.getcwd()
    os.chdir(RESEARCH)
    try:
        m = load_run(run, "outputs", torch.device("cpu"))[0]
    finally:
        os.chdir(cwd)
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    y = torch.as_tensor(ys, dtype=torch.float32)[None]
    a = torch.as_tensor(ALPHAS)
    R = {}
    if rff:
        dgp.RFF_DIM[0] = rff
        dgp._RFF.clear()
    with torch.no_grad():
        if rff and type(m).__name__ != "KumoDeepGP":                          # ml_frozen's latent draws through RFF
            from ml_frozen import tp_draws_rff
            from tabiclv2.model.warp import warp_forward
            m.k = draws
            o, out, nu0 = m._cores(x, y)
            b, n = m.base, y.shape[1]
            t = out.shape[1] - n
            wp_t = dgp.gp_warp(out[:, :t], b.gp_rank, b.gp_kernel_prior, b.warp, b.amp_dim)
            z_c, jac_c = warp_forward(y.double().expand(len(out), -1), dgp.gp_warp(out[:, t:], b.gp_rank, b.gp_kernel_prior,
                                                                                  b.warp, b.amp_dim), *b.warp)
            _, mu, epi, tot, ev = (v[0].double() for v in tp_draws_rff(o[None], z_c[None], torch.zeros(1, len(o), t), nu0,
                                                                         b.gp_rank, b.amp_dim))
            R |= dict(mu=mu, var_f=epi, noise=loss_jit(epi, tot - epi, jit), wp=wp_t, nu=nu0 + n,
                      w=torch.log_softmax(ev + jac_c.sum(-1), 0).exp())
            ge, Fm = mixture_grid(mu, epi + R["noise"], R["w"], R["nu"], wp_t, b.warp)
            R["quantiles"], R["grid_mean"] = grid_quantiles(ge, Fm, ALPHAS), grid_mean(ge, Fm)
            set_jitter(0.0)
            return {k: v.detach().double().cpu().numpy() for k, v in R.items()}
        if rff:
            m.gp_kernel_prior = "kvv_rff"                                       # the same head, read through RFF
        if type(m).__name__ == "KumoDeepGP":
            from bayes_risk import split_moments
            out = m._raw(x, y).double()
            R_, ker, amp, w = m.gp_rank_out, m.gp_kernel, m.amp_dim, m.warp
            core = strip_warp(out, R_, ker, amp, w)
            mu, sig = gp_params(core, R_, ker, None, amp)[:2]
            epi = gp_moments(core, R_, ker, None, amp)[1]
            noise = loss_jit(epi ** 2, sig ** 2, jit)
            wp = gp_warp(out, R_, ker, w, amp)
            R |= dict(mu=mu, var_f=epi ** 2, noise=noise, wp=wp, nu=torch.tensor([m._nu_float(y)]), w=torch.ones(1))
            q = t_quantiles(mu, (epi ** 2 + noise).sqrt(), a, m._nu_float(y))
            R["quantiles"] = warp_inverse(q, wp.unsqueeze(-2), *w)[0]
            R |= {k: v.reshape(-1) for k, v in split_moments(m, x, y, jit=jit).items()}
            if yt is not None:                                      # tp_nll: per point, the warp's Jacobian included
                from tabiclv2.model.tabicl_deepgp import tp_nll
                nll = tp_nll(out, torch.as_tensor(yt, dtype=torch.float64)[None], R_, ker, amp, m._nu_float(y), w)
                R["joint"] = -float(nll) * len(yt)
        else:
            m.k = draws                                                             # load_warp_hyper(ckpt, k=draws)
            d = m.draws(x, y)
            noise = loss_jit(d["cov_f"].diagonal(dim1=-2, dim2=-1), d["noise"], jit)
            R |= dict(mu=d["mu"], var_f=d["cov_f"].diagonal(dim1=-2, dim2=-1), noise=noise, wp=d["wp"], nu=d["nu"],
                      w=d["logw"].exp())
            ge, Fm = mixture_grid(d["mu"], R["var_f"] + noise, R["w"], d["nu"], d["wp"], m.base.warp)
            R["quantiles"] = grid_quantiles(ge, Fm, ALPHAS)
            R["grid_mean"] = grid_mean(ge, Fm)
            s = m.compute_sample_predictive(x, y, num_samples=40000)[0].double()     # (S, T), its noise without jitter
            R["mc_mean"], R["mc_var"] = s.mean(0), s.var(0)
    set_jitter(0.0)
    return {k: v.detach().double().cpu().numpy() if torch.is_tensor(v) else v for k, v in R.items()}


def package(size: str, latent: bool, xc, yc, xq, weights: str, draws: int, rff: int | None, M: int = 1, yt=None,
            jit: float | None = None) -> dict:
    from epicl import EpICLRegressor, law
    r = EpICLRegressor(size=size, latent=latent, n_estimators=M, n_draws=draws, rff=rff, weights=weights,
                       device="cpu", jitter=jit).fit(xc, yc)
    o = r._law(xq, joint=True)
    d = o["parts"][0]
    bins = r._net().config["warp_bins"]
    P = {k: d[k] for k in ("mu", "var_f", "noise", "wp", "nu", "w")}
    P["quantiles"] = law.quantiles(d, ALPHAS, bins)
    P |= {k: o[k] for k in ("mean", "epi2", "alea2")}
    if yt is not None:
        P["joint"] = torch.tensor(float(law.joint_logpdf(d, torch.as_tensor(yt), bins)))
    if M > 1:
        P["views_x"] = torch.as_tensor(np.concatenate([np.concatenate([a, b]) for a, b in
                                                       zip(r.views_.xc, r.views_.transform(xq))], 1))
        P["views_sign"] = torch.tensor(r.views_.sign)
    return {k: v.numpy() for k, v in P.items()}


def tol_of(k: str, latent: bool, lat_rff: bool, jit: float = 0.0) -> float:
    """The tolerance of quantity k. float32 head outputs: a latent's draws run in chunks of 4 here, all at once in
    warp_hyper_infer, and the BLAS of some CPUs rounds the two batch shapes differently (seen on one cluster: 4e-6, and 1e-5
    on the weights, a softmax of the evidences). Latent RFF: ml_frozen returns float32. The split of a plain head:
    split_moments puts the block's mean jitter on the noise (module docstring)."""
    if k.startswith("views"):
        return 1e-6
    if k in ("epi2", "alea2"):
        return max(1e-6, 3 * jit)
    if lat_rff or (latent and k == "w"):
        return 1e-4
    return 1e-5 if k == "wp" or latent else 1e-6


def copula_check(size: str, latent: bool, run: str, xc, yc, ys, xq, weights: str, jit: float, M: int, draws: int,
                 yt=None) -> bool:
    import importlib.util
    from epi_eval.label_kumo import Kumo
    from epicl import KumoEpiRegressor
    rel = lambda u, v: float(np.max(np.abs(np.asarray(u) - np.asarray(v))) / max(np.max(np.abs(np.asarray(v))), 1e-12))
    r = KumoEpiRegressor(size=size, latent=latent, n_estimators=M, n_draws=draws, weights=weights, device="cpu",
                         shared_trunk=False, jitter=jit).fit(xc, yc)    # the research runs Kumo-Tabular whole
    o = r._law(xq, joint=True)
    p = o["parts"][0]
    P = dict(q=p["F"].q.numpy(), mean=o["mean"].numpy(), epi2=o["epi2"].numpy(), alea2=o["alea2"].numpy())
    yt_t = torch.as_tensor(yt)[:, None]
    P |= dict(cdf=p["F"].cdf(yt_t)[:, 0].numpy(), logpdf=p["F"].logpdf(yt_t)[:, 0].numpy())
    from epicl import copula as cp
    P["logc"] = np.array(float(cp.joint_logpdf(p["views"], p["F"], torch.as_tensor(yt), 32)) - P["logpdf"].sum())
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    y = torch.as_tensor(ys, dtype=torch.float32)[None]
    spec = importlib.util.spec_from_file_location("br_run", RESEARCH / "nature/new_bayes_risk/run.py")
    br = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(br)
    ok, R = True, {}
    if M == 1 and not latent:                                       # kumo_copula.KumoCopula + copula_split, exact
        from plot_run import load_run
        from tabiclv2.model.kumo_copula import KumoCopula
        set_jitter(jit, len(xq))
        cwd = os.getcwd()
        os.chdir(RESEARCH)
        try:
            head = load_run(run, "outputs", torch.device("cpu"))[0]
            m = KumoCopula(head, Kumo(size, 1, "cpu", fp16=False, reseed=True))
        finally:
            os.chdir(cwd)
        with torch.no_grad():
            q, _, kf, s2 = m._parts(x, y)
        s2 = loss_jit(kf.diagonal(), s2, jit)
        set_jitter(0.0)
        k = kf.diagonal().numpy()
        sp = br.copula_split(q.numpy(), k / (k + s2.numpy()), m._dof)
        R = dict(q=q.numpy(), mean=sp["mean"], epi2=sp["epi2"], alea2=sp["alea2"])
        v = p["views"][0]
        P |= dict(kf=v["cov"][0].numpy(), s2=v["noise"][0].numpy(), dof=v["nu"].numpy())
        R |= dict(kf=kf.numpy(), s2=s2.numpy(), dof=np.array([m._dof]))
        lw = br.law(q.numpy())                                      # TabICLv2's QuantileDistribution, exp tails
        R |= dict(cdf=lw.cdf(torch.as_tensor(yt)).numpy(),
                  logpdf=lw.log_prob(torch.as_tensor(yt)).numpy())
        from scipy.stats import multivariate_t, t as student
        C = kf.numpy() + np.diag(s2.numpy())
        sd = np.sqrt(np.diag(C))
        sc = student.ppf(np.clip(R["cdf"], 1e-12, 1 - 1e-12), m._dof)        # the t copula, closed form
        R["logc"] = np.array(multivariate_t(np.zeros(len(sc)), C / np.outer(sd, sd), df=m._dof).logpdf(sc)
                             - student.logpdf(sc, m._dof).sum())
        tol = dict(q=1e-6, mean=1e-6, epi2=1e-6, alea2=1e-6, kf=1e-6, s2=1e-6, dof=1e-8,    # dof: float32 nu
                   cdf=1e-9, logpdf=1e-9, logc=1e-6)
        # predict_copula against the R and the degrees of freedom of the classification experiments
        # (nature/new_clf_copula: ml_frozen.head_corr at the training jitter, kumo_copula.head_dof)
        import ml_frozen as mf
        import tabiclv2.model.tabicl_deepgp as dgp
        from tabiclv2.model.kumo_copula import head_dof
        gp_dtype = dgp.GP_DTYPE                                     # head_corr switches the research GP code to float64
        mf.jitter(jit)
        with torch.no_grad():
            R["corr"] = mf.head_corr(head, x, y)[0].numpy()
        mf.jitter(0.0)
        dgp.GP_DTYPE = gp_dtype
        R["cdof"] = np.array([head_dof(head, len(xc))])
        P["corr"], P["cdof"] = (v[0] for v in r.predict_copula(xq))
        tol |= dict(corr=max(1e-6, 3 * jit), cdof=1e-8)             # head_corr: the block's mean jitter
    else:                                                           # coverage.py members_copula on the same views
        import coverage as cv
        R["q"] = Kumo(size, M, "cpu", fp16=False, reseed=True)(xc, ys, xq)
        q = P["q"]
        warp = ("spline", 32, "point")
        ds, Hs = [], []
        for v in p["views"]:
            d = dict(mu=v["mu"], s1=v["var_f"].sqrt(), s2=v["noise"].sqrt(), w=v["w"].clone(), nu=v["nu"], wp=v["wp"])
            Hs.append(cv.copula_map(d, warp, q))
            ds.append(d)
        w_max = max(float(d["w"].max()) for d in ds)
        ds = [{k: t[d["w"] > 1e-6 * w_max] for k, t in d.items()} for d in ds]
        ks = [len(d["w"]) for d in ds]
        d = {k: torch.cat([e[k] for e in ds]) for k in ds[0]}
        H = lambda yy, sl: torch.cat([h(t, sl) for h, t in zip(Hs, yy.split(ks))])
        mo = cv.mix_intervals(d, warp, np.zeros(len(xq)), np.zeros((len(xq), len(cv.QB))), H=H, device="cpu",
                              chunk=max(1, 2560 // len(d["w"])))
        km = br.law_moments(q)
        s = km["tot2"] / mo["tot2"]
        R |= dict(mean=km["mean"], epi2=s * mo["epi2"], alea2=s * np.maximum(mo["tot2"] - mo["epi2"], 0))
        lw = br.law(q)
        R |= dict(cdf=lw.cdf(torch.as_tensor(yt)).numpy(), logpdf=lw.log_prob(torch.as_tensor(yt)).numpy())
        tol = dict(q=1e-6, mean=1e-6, epi2=5e-3, alea2=5e-3, cdf=1e-9, logpdf=1e-9)
    for k_, t in tol.items():
        dk = rel(P[k_], R[k_])
        ok &= dk < t
        print(f"  {k_:6s} max relative difference {dk:.2e}  (tolerance {t:g})")
    rho = P["epi2"] / (P["epi2"] + P["alea2"])
    print(f"  rho range {rho.min():.3f} .. {rho.max():.3f}")
    return ok


def tfm_check(size: str, run: str, xc, yc, ys, xq, weights: str, jit: float, yt) -> bool:
    """EpiCopulaRegressor on TabICLv2's marginals against the research TabICLv2-Epi (ml_baselines.EpiCopula's parts):
    TabICLv2 (8 estimators, ml_baselines.TabICLEns) gives the 999 quantiles, its marginal density and CDF are
    QuantileToDistribution's (float32), and the copula term is ml_frozen.copula_part on ml_frozen.head_corr and
    head_dof of the head at its training jitter. One view of a plain head, as in the research code."""
    import ml_baselines as mb
    import ml_frozen as mf
    import tabiclv2.model.tabicl_deepgp as dgp
    from plot_run import load_run
    from tabiclv2.model.quantile_dist import QuantileToDistribution
    from epicl import EpiCopulaRegressor, copula as cp
    rel = lambda u, v: float(np.max(np.abs(np.asarray(u) - np.asarray(v))) / max(np.max(np.abs(np.asarray(v))), 1e-12))
    cwd = os.getcwd()
    os.chdir(RESEARCH)
    try:
        head = load_run(run, "outputs", torch.device("cpu"))[0]
        q = torch.as_tensor(mb.TabICLEns(torch.device("cpu"), n_estimators=8)(xc, ys, xq), dtype=torch.float32)
    finally:
        os.chdir(cwd)
    z = torch.as_tensor(yt, dtype=torch.float32)[None]
    dist = QuantileToDistribution(num_quantiles=999)(q[None])
    lp, u = dist.log_prob(z)[0].double(), dist.cdf(z)[0].double()
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    gp_dtype, es = dgp.GP_DTYPE, mf.ES_S[0]
    mf.jitter(jit)
    mf.ES_S[0] = 0                                                  # the copula term only, no draws
    with torch.no_grad():
        logc = mf.copula_part(mf.head_corr(head, x, torch.as_tensor(ys, dtype=torch.float32)[None]), u, q.double(),
                              mf.head_dof(head, len(xc)))[0]
    mf.jitter(0.0)
    dgp.GP_DTYPE, mf.ES_S[0] = gp_dtype, es
    R = dict(logpdf=lp.numpy(), cdf=u.numpy(), logc=np.array(logc), mean=q.double().mean(1).numpy())
    mu, sd = yc.mean(), yc.std()
    r = EpiCopulaRegressor(marginals=lambda X, a: q.double().numpy() * sd + mu, fit_marginals=False, size=size,
                           n_estimators=1, weights=weights, device="cpu", jitter=jit).fit(xc, yc)
    o = r._law(xq, joint=True)
    f = o["parts"][0]["F"]
    yt_t = torch.as_tensor(yt)[:, None]
    P = dict(logpdf=f.logpdf(yt_t)[:, 0].numpy(), cdf=f.cdf(yt_t)[:, 0].numpy(), mean=f.q.mean(1).numpy())
    P["logc"] = np.array(float(cp.joint_logpdf(o["parts"][0]["views"], f, torch.as_tensor(yt), 32)) - P["logpdf"].sum())
    ok = True
    for k_, t in dict(mean=1e-6, cdf=1e-5, logpdf=1e-4).items():               # float32 marginals on the research side
        dk = rel(P[k_], R[k_])
        ok &= dk < t
        print(f"  {k_:6s} max relative difference {dk:.2e}  (tolerance {t:g})")
    dk = abs(float(P["logc"]) - float(R["logc"])) / len(yt)                    # absolute: the term itself is near 0 here
    ok &= dk < 1e-5
    print(f"  logc   difference {dk:.2e} nats per target  (tolerance 1e-05)")
    print(f"  copula term per target {float(P['logc']) / len(yt):+.4f} nats, epistemic share {float((o['epi2'] / (o['epi2'] + o['alea2'])).mean()):.3f}")
    return ok


def amortised_check(size: str, run: str, xc, yc, ys, xq, weights: str, M: int, yt) -> bool:
    import importlib.util
    import ml_frozen as mf
    import tabiclv2.model.tabicl_deepgp as dgp
    from epi_eval.label_kumo import Kumo
    from epicl import KumoEpiRegressor, copula as cp
    from tabiclv2.model.kumo_copula import KumoCopulaGP
    from tabiclv2.model.kumo_deepgp import kumo_members
    rel = lambda u, v: float(np.max(np.abs(np.asarray(u) - np.asarray(v))) / max(np.max(np.abs(np.asarray(v))), 1e-12))
    r = KumoEpiRegressor(size=size, amortised=True, n_estimators=M, weights=weights, device="cpu").fit(xc, yc)
    o = r._law(xq, joint=True)
    p, v, yt_t = o["parts"][0], r.views_, torch.as_tensor(yt)[:, None]
    bins = r._net().config["warp_bins"]
    P = dict(q=p["F"].q.numpy(), mean=o["mean"].numpy(), epi2=o["epi2"].numpy(), alea2=o["alea2"].numpy(),
             x=np.stack([np.concatenate([a, b]) for a, b in zip(v.xc, v.transform(xq))]), y=np.stack(v.yc),
             cat=np.stack(v.cat).astype(float), sign=np.array(v.sign), scale=np.array([v.m, v.sd]))
    P["corr"], P["dof"] = r.predict_copula(xq)
    lp = p["F"].logpdf(yt_t)[:, 0]
    P["logc"] = np.array(float(cp.joint_logpdf(p["views"], p["F"], torch.as_tensor(yt), bins) - lp.sum()))
    P["logc_trained"] = P["logc"]

    cwd = os.getcwd()
    os.chdir(RESEARCH)
    try:
        ck = torch.load(f"outputs/exp/{run}/seed-42/ckpts/best.ckpt", map_location="cpu", weights_only=False)
        c = ck["config"]
        head = KumoCopulaGP(c["size"], c["unfreeze"], copula=c["copula_type"], cop_jit=c["cop_jit"], cond=c["cond"],
                            kumo_inputs=c["kumo_inputs"])
        head.load_state_dict(ck["state_dict"])
        head.eval()
        kumo = Kumo(size, M, "cpu", fp16=False, reseed=True)
    finally:
        os.chdir(cwd)
    ys32 = ys.astype(np.float32)
    mem, m0, sd0 = kumo_members(xc, ys32, xq, M)
    R = dict(q=np.sort(kumo(xc, ys32, xq), axis=1), x=np.stack([a[0][0].numpy() for a in mem]),
             y=np.stack([a[1][0].numpy() for a in mem]), cat=np.stack([a[2][0].numpy() for a in mem]).astype(float),
             sign=np.array([a[3] for a in mem]), scale=np.array([m0, sd0]))
    x = torch.as_tensor(np.concatenate([xc, xq]), dtype=torch.float32)[None]
    gp_dtype, es, dofs = dgp.GP_DTYPE, mf.ES_S[0], []
    mf.ES_S[0] = 0                                                  # no energy score: the copula term alone
    with torch.no_grad():
        Rs = mf.head_corr(head, x, torch.as_tensor(ys32)[None], M if M > 1 else 0, dofs)     # R + cop_jit I, no other jitter
    dof = mf.member_dof(dofs)
    u = p["F"].cdf(yt_t)[:, 0].clamp(1e-12, 1 - 1e-12)
    R["logc_trained"] = np.array(mf.copula_part(Rs, u, None, dof)[0])
    R["logc"] = np.array(mf.copula_part([a / (1 + c["cop_jit"]) for a in Rs], u, None, dof)[0])
    R["corr"], R["dof"] = np.stack([(a / (1 + c["cop_jit"])).numpy() for a in Rs]), torch.cat(dofs).numpy()
    # x: NaN-free here; logc_trained: R + cop_jit I as the loss used it, not rescaled to a correlation
    tol = dict(x=1e-12, y=1e-12, cat=1e-12, sign=1e-12, scale=1e-6, q=1e-4, corr=1e-6, dof=1e-6, logc=1e-6, logc_trained=1e-3)
    if M == 1:                                                      # the t copula's split, exact
        spec = importlib.util.spec_from_file_location("br_run", RESEARCH / "nature/new_bayes_risk/run.py")
        br = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(br)
        with torch.no_grad():
            out = head(*mem[0][:3]).double()
        _, cov, sigma = dgp._dense_cov(dgp.strip_warp(out, head.gp_rank_out, head.gp_kernel, head.amp_dim, head.warp),
                                       head.gp_rank_out, head.gp_kernel, head.amp_dim)
        k = (cov[0].diagonal() - sigma[0].pow(2)).numpy()
        s2 = sigma[0].pow(2).numpy()
        s2 = s2 + c["cop_jit"] * (k + s2)
        sp = br.copula_split(P["q"], k / (k + s2), float(dof[0]))
        R |= dict(mean=sp["mean"], epi2=sp["epi2"], alea2=sp["alea2"])
        tol |= dict(mean=1e-6, epi2=1e-6, alea2=1e-6)
    dgp.GP_DTYPE, mf.ES_S[0] = gp_dtype, es
    ok = True
    for k_, t in tol.items():
        dk = rel(P[k_], R[k_])
        ok &= dk < t
        print(f"  {k_:12s} max relative difference {dk:.2e}  (tolerance {t:g})")
    rho = P["epi2"] / (P["epi2"] + P["alea2"])
    print(f"  rho range {rho.min():.3f} .. {rho.max():.3f}, dof {P['dof'].min():.1f} .. {P['dof'].max():.1f}, "
          f"copula term {float(P['logc']) / len(yt):+.4f} nats per row")
    return ok


def main() -> None:
    from epicl.weights import AMORTISED, MODELS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--models", nargs="*", default=list(MODELS.values()))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--t", type=int, default=60)
    p.add_argument("--draws", type=int, default=32, help="latent draws (n_draws)")
    p.add_argument("--rff", type=int, default=None, help="random Fourier features (rff); default: the exact kernel")
    p.add_argument("--estimators", type=int, default=1, help="the ensemble (n_estimators), with --rff unset")
    p.add_argument("--copula", action="store_true", help="KumoEpiRegressor against the research copula")
    p.add_argument("--tfm", action="store_true", help="EpiCopulaRegressor on TabICLv2's marginals against TabICLv2-Epi")
    p.add_argument("--amortised", action="store_true", help="KumoEpiRegressor(amortised=True) against its trained copula")
    p.add_argument("--jitter", type=float, default=None, help="both sides at this jitter; default: each model's training jitter")
    a = p.parse_args()
    assert a.n != a.t, "set_jitter tells the block of targets from the context by its size"
    import json
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(a.n + a.t, n_features=6, noise=1.0, random_state=0)
    xc, xq = X[:a.n], X[a.n:]
    ys = (y[:a.n] - y[:a.n].mean()) / y[:a.n].std()          # the package standardises the same way (ddof 0)
    yt = (y[a.n:] - y[:a.n].mean()) / y[:a.n].std()          # the targets, on the same scale
    ok = True
    for size, name in AMORTISED.items() if a.amortised else ():
        cfg = json.loads((Path(a.weights) / name / "config.json").read_text())
        print(f"== Kumo{size[0].upper()}-Epi amortised ({a.estimators}) ({cfg['source']['run']}, copula jitter {cfg['cop_jit']:g})")
        ok &= amortised_check(size, cfg["source"]["run"], xc, y[:a.n], ys, xq, a.weights, a.estimators, yt)
    for (size, latent), name in () if a.amortised else MODELS.items():
        if name not in a.models:
            continue
        cfg = json.loads((Path(a.weights) / name / "config.json").read_text())
        if a.jitter is not None:
            cfg["train_jitter"] = a.jitter
        if a.tfm:
            if not latent:
                print(f"== TabICLv2-Epi (8), copula of {name} ({cfg['source']['run']}, jitter {cfg['train_jitter']:g})")
                ok &= tfm_check(size, cfg["source"]["run"], xc, y[:a.n], ys, xq, a.weights, cfg["train_jitter"], yt)
            continue
        if a.copula:
            print(f"== Kumo{size[0].upper()}-Epi{'-Lat' if latent else ''} ({a.estimators}) ({cfg['source']['run']}, jitter {cfg['train_jitter']:g})")
            ok &= copula_check(size, latent, cfg["source"]["run"], xc, y[:a.n], ys, xq, a.weights, cfg["train_jitter"],
                               a.estimators, a.draws, yt)
            continue
        P = package(size, latent, xc, y[:a.n], xq, a.weights, a.draws, a.rff, a.estimators, yt, cfg["train_jitter"])
        if a.estimators > 1:
            assert not a.rff, "--estimators with the exact kernel only"
            R = members(cfg["source"]["run"], xc, ys, xq, cfg["train_jitter"], a.draws, a.estimators)
            print(f"== {name} ({cfg['source']['run']}, jitter {cfg['train_jitter']:g}, {a.estimators} estimators)")
            rel = lambda u, v: float(np.max(np.abs(u - v)) / max(np.max(np.abs(v)), 1e-12))
            for k in ("views_x", "views_sign", "w", "nu", "mu", "var_f", "noise", "wp", "quantiles"):
                dk = rel(P[k], R[k])
                ok &= dk < tol_of(k, latent, False)
                print(f"  {k:10s} max relative difference {dk:.2e}")
            dk = rel(P["mean"], R["grid_mean"])
            ok &= dk < 1e-3
            print(f"  mean       vs grid_mean: max relative difference {dk:.2e}")
            continue
        R = research(cfg["source"]["run"], xc, ys, xq, cfg["train_jitter"], a.draws, a.rff, yt)
        print(f"== {name} ({cfg['source']['run']}, jitter {cfg['train_jitter']:g}{f', rff {a.rff}' if a.rff else ''})")
        lat_rff = latent and a.rff
        rel = lambda u, v: float(np.max(np.abs(u - v)) / max(np.max(np.abs(v)), 1e-12))
        keys = ("w", "nu", "mu", "var_f", "noise", "wp", "quantiles")
        keys += ("joint",) if "joint" in R and not a.rff else ()                  # tp_nll: the exact kernel
        for k in keys + (("mean", "epi2", "alea2") if not latent else ()):
            dk = rel(P[k], R[k])
            ok &= dk < tol_of(k, latent, bool(lat_rff), cfg["train_jitter"])
            print(f"  {k:9s} max relative difference {dk:.2e}")
        if latent:
            tot = P["epi2"] + P["alea2"]
            dk = rel(P["mean"], R["grid_mean"])
            ok &= dk < 1e-3
            print(f"  mean      vs grid_mean: max relative difference {dk:.2e}")
        if latent and not lat_rff:
            z = np.abs(P["mean"] - R["mc_mean"]) / np.sqrt(tot / 40000)
            zv = np.abs(tot / R["mc_var"] - 1) / np.sqrt(2 / 40000 * 3)       # a loose standard error for the variance
            ok &= z.max() < 5 and zv.max() < 5
            print(f"  mean, var vs 40K research draws: max |z| {z.max():.1f}, {zv.max():.1f}")
        print(f"  rho range {float((P['epi2'] / (P['epi2'] + P['alea2'])).min()):.3f} .. "
              f"{float((P['epi2'] / (P['epi2'] + P['alea2'])).max()):.3f}")
    print("OK: the package matches the research code" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

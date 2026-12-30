"""Build the weight folder of a release (the content of the Hugging Face repository) from the research checkpoints:

    kumo-large.safetensors, kumo-small.safetensors   Kumo-Tabular's regressors (L, S) as released by NVIDIA (OpenMDW-1.1),
                                                     unchanged, revision v1.0.0
    epicl-large/, epicl-small/, epicl-lat-large/, epicl-lat-small/
        model.safetensors   the EpICL tail: the last 2 ICL layers, norm and head, retrained, gp_nu_raw, and zproj for
                            the latent models
        config.json         what epicl.model.EpICLNet needs, plus provenance
    epicl-amort-large/, epicl-amort-small/
        the same two files for the amortised copulas (epicl.model.AmortisedNet): the copy of Kumo's last 2 ICL layers,
        norm and head trained on the copula's likelihood, Kumo's own staying next to it in kumo-<size>.safetensors
    README.md               the model card (hf/README.md)
    LICENSE                 the OpenMDW-1.1 licence of Kumo-Tabular's weights, from its repository

Each head checkpoint holds the whole Kumo network. Its frozen part is checked equal to the released Kumo weights, so
only the retrained tail is stored next to them.

    EPICL_RESEARCH=/path/to/research_repo python scripts/export_weights.py --out release_weights

EPICL_RESEARCH: the research repository (the TabICL fork) whose outputs/exp/ holds the head checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
assert "EPICL_RESEARCH" in os.environ, "set EPICL_RESEARCH to the research repository (its outputs/exp/ holds the heads)"
RESEARCH = Path(os.environ["EPICL_RESEARCH"]).expanduser().resolve()
RUNS = {                                         # the paper's models: run, step
    "epicl-large": ("kumoL_sdm_jitdec_s3_last", 2000),
    "epicl-small": ("kumoS_sdm_jitdec_s3_last", 2000),
    "epicl-lat-large": ("kumoL_lat_sdm_jitdec_s2_last", 20000),
    "epicl-lat-small": ("kumoS_lat_s1", 200000),
}
AMORTISED = {                                    # the amortised t copulas on Kumo's frozen marginals: run, checkpoint
    "epicl-amort-large": ("kumoL_copt_amort_s3", "best"),
    "epicl-amort-small": ("kumoS_copt_amort_s3", "best"),
}
KUMO_REPO, KUMO_REVISION = "nvidia/Kumo-Tabular", "v1.0.0"     # the release our heads were trained on
K_DRAWS, SEED = 32, 0                            # the latent draws z_k of the paper's evaluations (warp_hyper_infer)


def kumo_file(size: str) -> str:
    """Kumo-Tabular's regressor of that size at KUMO_REVISION (the tag, never the latest): from the Hugging Face cache,
    else downloaded."""
    from huggingface_hub import hf_hub_download
    kw = dict(repo_id=KUMO_REPO, filename=f"{size}/regressor.pt", revision=KUMO_REVISION)
    try:
        return hf_hub_download(**kw, local_files_only=True)
    except Exception:                                              # noqa: BLE001 -- not cached yet
        return hf_hub_download(**kw)


def export(name: str, run: str, step: int, kumo: dict, out: Path) -> int:
    ck = torch.load(RESEARCH / f"outputs/exp/{run}/seed-42/ckpts/step-{step}.ckpt", map_location="cpu", weights_only=False)
    c, sd = ck["config"], ck["state_dict"]
    assert c["trunk"] == "kumo" and c.get("kernel", "kvv") == "kvv" and c.get("cond", True), c
    assert not c.get("nu_table") and not c.get("warp_min") and not c.get("nu_fixed") and c.get("nu_min", 3.0) == 3.0, c
    lat = c.get("latent")
    assert lat in (None, "warp_kztrunk_mw"), lat
    rc = ck["run_config"]
    run_args = rc["train_kumo_online_latent"] if lat else rc["train_kumo_online"]
    assert not run_args.get("jit_end"), "a decayed training jitter: store its value at the checkpoint's step"
    if lat:
        a = rc["train_frozen"]
        assert a["nu_shared"] and a["k_max_n"] >= 10 ** 6 and a["kumo_size"] == c["size"], a

    n_layers = 1 + max(int(k.split(".")[2]) for k in kumo if k.startswith("icl_block.layers."))
    u = c["unfreeze"]
    tail = [f"icl_block.layers.{i}." for i in range(n_layers - u, n_layers)] + ["icl_block.norm.", "icl_block.head."]
    frozen = {k[5:]: v for k, v in sd.items() if k.startswith("kumo.") and not k[5:].startswith(tuple(tail))}
    assert frozen.keys() == {k for k in kumo if not k.startswith(tuple(tail))}, f"{run}: not Kumo-{c['size']}'s layout"
    assert all(torch.equal(v, kumo[k]) for k, v in frozen.items()), f"{run}: the frozen trunk differs from the released Kumo"

    rename = {f"icl_block.layers.{n_layers - u + i}.": f"layers.{i}." for i in range(u)}
    rename |= {"icl_block.norm.": "norm.", "icl_block.head.": "head."}
    state = {"gp_nu_raw": sd["gp_nu_raw"]}
    for k, v in sd.items():
        for old, new in rename.items():
            if k.startswith("kumo." + old):
                state[new + k[5 + len(old):]] = v
        if k.startswith("zproj.lin."):
            state["zproj." + k[len("zproj.lin."):]] = v
    assert len(state) == sum(not k.startswith("kumo.") or k[5:].startswith(tuple(tail)) for k in sd), "a tail tensor left out"
    # clones: Kumo's rotary inv_freq buffers share one storage, which safetensors refuses
    (out / name).mkdir(parents=True, exist_ok=True)
    save_file({k: v.clone() for k, v in state.items()}, out / name / "model.safetensors", metadata={"format": "pt"})
    config = {"size": c["size"], "unfreeze": u, "gp_rank": 32, "warp_bins": 32, "kv_fix": bool(c.get("kv_fix")),
              "nu_min": 3.0, "train_jitter": run_args["jit_always"],
              "latent": {"z_dim": state["zproj.weight"].shape[1], "k": K_DRAWS, "seed": SEED} if lat else None,
              "source": {"run": run, "step": ck.get("curr_step"),
                         "kumo": f"{KUMO_REPO} {c['size']}/regressor.pt, revision {KUMO_REVISION}"}}
    (out / name / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    n = sum(v.numel() for v in state.values())
    print(f"{name} ({run}, step {ck.get('curr_step')}): {n / 1e6:.1f} M retrained parameters, jitter {config['train_jitter']:g}")
    return n


def export_amortised(name: str, run: str, ckpt: str, kumo: dict, out: Path) -> int:
    ck = torch.load(RESEARCH / f"outputs/exp/{run}/seed-42/ckpts/{ckpt}.ckpt", map_location="cpu", weights_only=False)
    c, sd, a = ck["config"], ck["state_dict"], ck["run_config"]["train_kumo_online"]
    assert c["trunk"] == "kumo" and c["copula_gp"] and c["copula_type"] == "t" and not c["cond"] and c["kumo_inputs"], c
    assert c["kernel"] == "kvv" and c["kv_fix"] and not c["train_q"] and c["nu_min"] == 3.0 and not c["nu_fixed"], c
    assert a["jit_always"] == c["cop_jit"] and not a["jit_end"], "the copula's jitter is its constant training jitter"
    n_layers = 1 + max(int(k.split(".")[2]) for k in kumo if k.startswith("icl_block.layers."))
    u = c["unfreeze"]
    own = {f"q_layers.{i}.": f"icl_block.layers.{n_layers - u + i}." for i in range(u)}
    own |= {"q_norm.": "icl_block.norm.", "q_head.": "icl_block.head."}
    tail = tuple(own.values())
    # frozen: the trunk under kumo. and Kumo's own last layers, norm and quantile head under q_*
    frozen = {k[5:]: v for k, v in sd.items() if k.startswith("kumo.") and not k[5:].startswith(tail)}
    for k, v in sd.items():
        frozen |= {new + k[len(old):]: v for old, new in own.items() if k.startswith(old)}
    assert frozen.keys() == kumo.keys(), f"{run}: not Kumo-{c['size']}'s layout"
    assert all(torch.equal(v, kumo[k]) for k, v in frozen.items()), f"{run}: the frozen part differs from the released Kumo"
    rename = {f"c_layers.{i}.": f"layers.{i}." for i in range(u)} | {"c_norm.": "norm.", "c_head.": "head."}
    state = {"gp_nu_raw": sd["gp_nu_raw"]}
    for k, v in sd.items():
        state |= {new + k[len(old):]: v for old, new in rename.items() if k.startswith(old)}
    assert len(state) == 1 + sum(k.startswith("c_") for k in sd), "a tail tensor left out"
    assert state["head.2.weight"].shape[0] == 4 + 32, state["head.2.weight"].shape
    (out / name).mkdir(parents=True, exist_ok=True)
    save_file({k: v.clone() for k, v in state.items()}, out / name / "model.safetensors", metadata={"format": "pt"})
    # train_jitter 0: a trained copula is evaluated with its own jitter alone, R + cop_jit I (train_frozen.trained_jitter)
    # warp_bins 2: the copula has no warp, the package carries it as the identity spline (2 bins: the fewest it takes)
    config = {"size": c["size"], "unfreeze": u, "gp_rank": 32, "warp_bins": 2, "kv_fix": True, "nu_min": 3.0,
              "train_jitter": 0.0, "cop_jit": c["cop_jit"], "amortised": True, "latent": None,
              "source": {"run": run, "step": ck.get("curr_step"),
                         "kumo": f"{KUMO_REPO} {c['size']}/regressor.pt, revision {KUMO_REVISION}"}}
    (out / name / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    n = sum(v.numel() for v in state.values())
    print(f"{name} ({run}, step {ck.get('curr_step')}): {n / 1e6:.1f} M trained parameters, jitter {config['cop_jit']:g}")
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="*", default=list(RUNS | AMORTISED), choices=list(RUNS | AMORTISED))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for size in sorted({"large" if "large" in m else "small" for m in a.models}):
        if (out / f"kumo-{size}.safetensors").exists():           # an earlier export: models are added to the folder
            kumo = load_file(out / f"kumo-{size}.safetensors")
        else:
            kumo = torch.load(kumo_file(size), map_location="cpu", weights_only=True)
            save_file({k: v.clone() for k, v in kumo.items()}, out / f"kumo-{size}.safetensors", metadata={"format": "pt"})
        print(f"kumo-{size}: {sum(v.numel() for v in kumo.values()) / 1e6:.1f} M parameters")
        for m in a.models:
            if m.endswith(size):
                export_amortised(m, *AMORTISED[m], kumo, out) if m in AMORTISED else export(m, *RUNS[m], kumo, out)
    shutil.copy(HERE.parent / "hf/README.md", out / "README.md")
    if not (out / "LICENSE").exists():
        from huggingface_hub import hf_hub_download              # the weights' licence: Kumo-Tabular's, at its revision
        kw = dict(repo_id=KUMO_REPO, filename="LICENSE", revision=KUMO_REVISION)
        try:
            shutil.copy(hf_hub_download(**kw, local_files_only=True), out / "LICENSE")
        except Exception:                                          # noqa: BLE001 -- not cached yet
            shutil.copy(hf_hub_download(**kw), out / "LICENSE")
    total = sum(f.stat().st_size for f in out.rglob("*.safetensors"))
    print(f"{out}: {total / 1e9:.2f} GB of weights")


if __name__ == "__main__":
    main()

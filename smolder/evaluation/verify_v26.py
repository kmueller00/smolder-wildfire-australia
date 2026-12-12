"""Reproduce paper verification checks (moving-block bootstrap, distance bands,
score reliability, input lag audit and checkpoint metadata) from stored outputs.

Evaluates stored results only; no model is run and nothing is chosen.

  python -m smolder.evaluation.verify_v26 <repository> <data folder> <output json>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from smolder.data.io import open_zarr_root


def boot_mean_ci(x, n=4000, block_len=7, seed=0):
    rng = np.random.default_rng(seed)
    N = len(x)
    start = rng.integers(0, N - block_len + 1, (n, int(np.ceil(N / block_len))))
    means = np.nanmean(x[start[:, :, None] + np.arange(block_len)].reshape(n, -1)[:, :N], axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def verify_all(repo_dir, data_dir):
    sys.path.insert(0, repo_dir)
    sys.path.insert(0, os.path.join(repo_dir, "figures"))
    from make_event_maps import region_name

    R = os.path.join(repo_dir, "results", "experiments")
    S = os.path.join(R, "smolder", "causal_b_50ep_seed123", "test_2020")
    F = os.path.join(R, "final", "causal_b_50ep_seed123")
    J = lambda p: json.load(open(p))
    out = {}

    daily_paths = {
        (2019, "SMOLDER"): F + "/national_2019_daily.csv",
        (2019, "persistence"): R + "/final/persistence_2019/national_2019_persistence_daily.csv",
        (2020, "SMOLDER"): S + "/national_2020_daily.csv",
        (2020, "persistence"): R + "/final/persistence_2020/national_2020_persistence_daily.csv",
    }
    daily = {k: pd.read_csv(v) for k, v in daily_paths.items()}
    out["A3"] = {}
    for year in (2019, 2020):
        a, b = daily[(year, "SMOLDER")], daily[(year, "persistence")]
        assert (a.date == b.date).all()
        d = (a.auc_pr - b.auc_pr).values
        res = dict(
            n_days=len(a), days_higher=int((d > 0).sum()),
            mean_difference=float(d.mean()), mean_difference_ci=boot_mean_ci(d),
        )
        for name, df in (("SMOLDER", a), ("persistence", b)):
            for col in ("auc_pr", "tpr_0.005", "tpr_new_0.005"):
                res[f"{name} {col}"] = dict(mean=float(np.nanmean(df[col])), ci=boot_mean_ci(df[col].values))
        out["A3"][year] = res

    out["A1"] = {}
    for year, folder in ((2019, F), (2020, S)):
        r = J(f"{folder}/roc_by_distance_{year}.json")["results"]
        out["A1"][year] = {name: {band: r[name][band]["within"]["roc_auc"] for band in r[name]} for name in r}

    out["A2"] = {}
    for year in (2019, 2020):
        z = np.load(os.path.join(repo_dir, "figures", "data", f"pr_curves_{year}.npz"))

        def prec(name, g):
            return z[f"{name}_precision"][np.searchsorted(z[f"{name}_recall"], g).clip(0, len(z[f"{name}_recall"]) - 1)]

        g = np.geomspace(1e-4, 0.999, 20000)
        higher = prec("SMOLDER", g) > prec("persistence", g)
        res = dict(first_recall_where_not_higher=float(g[~higher][0]), higher_at_all_recall_up_to_0_88=bool(higher[g <= 0.88].all()))
        for lo, hi in ((0.01, 0.3), (0.7, 0.8)):
            gg = np.geomspace(lo, hi, 3000)
            ratio = prec("SMOLDER", gg) / prec("persistence", gg)
            res[f"precision_ratio_{lo}_{hi}"] = [float(ratio.min()), float(ratio.max())]
        out["A2"][year] = res

    rd = J(f"{S}/report_derived_2020.json")
    out["A4"] = dict(
        decline_from_2019=rd["decline_from_2019"],
        fire_share_2019=rd["decline_from_2019"]["fire_share_2019"],
        fire_share_2020=rd["fire_share_by_band"],
        fine_bands_2019=J(f"{F}/fine_bands_area_2019.json")["fine_bands"],
        fine_bands_2020=J(f"{S}/fine_bands_area_2020.json")["fine_bands"],
    )

    z = np.load(os.path.join(repo_dir, "figures", "data", "event_maps_2020_final.npz"))
    ev = J(f"{S}/event_maps_2020.json")["events"]
    out["A5"] = dict(events={}, windows=J(f"{S}/event_windows_summary_2020.json"))
    for kind in ("well", "poorly"):
        for i in range(4):
            _, y0, x0, _ = z[f"{kind}{i}_meta"]
            lat, lon = -9.005000113999998 - (y0 + 96) * 0.01, 112.904998779 + (x0 + 96) * 0.01
            e = ev[f"{kind} {i + 1}"]
            out["A5"]["events"][f"{kind} {i + 1}"] = dict(
                date=e["date"], region=region_name(lat, lon), lat=round(float(lat), 1), lon=round(float(lon), 1),
                fire_px=e["fire_px"], persistence_caught=e["persistence"]["caught"], smolder_caught=e["full"]["caught"],
            )

    fire = J(os.path.join(repo_dir, "results", "leak_audit_fire.json"))
    mi = J(os.path.join(repo_dir, "results", "leak_audit_model_inputs_2019.json"))
    shares, shifted, checked = [], [], 0
    for rows in fire.values():
        for key, v in rows.items():
            if isinstance(v, dict) and "share" in v:
                (shifted if "control" in key else shares).append(v["share"])
        checked += rows["target"]["checked"]
    out["A6"] = dict(
        fire_max_share_differing=max(shares), fire_shift_control=shifted, pixels_compared_per_input=checked,
        inputs={k: {n: [t["n_events"], t["max_abs_z_before_fire"], t["clean"]] for n, t in mi[k].items()}
                for k in mi if isinstance(mi[k], dict)},
    )

    alt = {}
    for tag in ("full_model_cos40_seed123", "full_model_perfect_forecast_seed123"):
        d = J(f"{R}/smolder/{tag}/national_2019.json")
        t = [t for t in d["topk_national"] if abs(t["k"] - 0.005) < 1e-9][0]
        alt[tag] = dict(auc_pr=d["pooled_auc_pr"], new_fire_caught_at_0_5=t["tpr_new"])
    s1 = J(f"{R}/stopped_runs_2019_series1.json")["runs"]
    alt["stopped_runs_best_val_ap_first_10_epochs"] = {k: v["best_val_ap_first"] for k, v in s1.items()}
    out["A7"] = alt

    out["A8"] = {}
    for year, folder in ((2019, F), (2020, S)):
        p = J(f"{folder}/pr_reliability_{year}.json")
        z = np.load(os.path.join(repo_dir, "figures", "data", f"pr_curves_{year}.npz"))
        thr, rec, pre = z["SMOLDER_threshold"], z["SMOLDER_recall"], z["SMOLDER_precision"]
        tp = rec * p["rankings"]["SMOLDER"]["fire_px_sampled"]
        n = tp / pre

        def above(s):
            i = max(np.searchsorted(-thr, -s, side="right") - 1, 0)
            return (tp[i], n[i]) if s < 1 else (0.0, 0.0)

        fixed = {}
        for lo, hi in ((0.3, 0.32), (0.32, 0.36), (0.36, 0.45), (0.45, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, 1.0)):
            (t0, n0), (t1, n1) = above(lo), above(hi)
            fixed[f"{lo}-{hi}"] = float((t0 - t1) / (n0 - n1))
        out["A8"][year] = dict(rank_bins=p["reliability_SMOLDER"], burned_fraction_by_score=fixed)

    pr19 = J(f"{F}/pr_reliability_2019.json")
    ratios = []
    for year, folder in ((2019, F), (2020, S)):
        nat = J(f"{folder}/national_{year}.json")["pooled_auc_pr"]
        per = J(f"{R}/final/persistence_{year}/national_{year}_persistence.json")["pooled_auc_pr"]
        full = J(f"{folder}/roc_by_distance_{year}.json")["results"]
        ratios += [nat / per, full["SMOLDER"]["all"]["within"]["auc_pr"] / full["persistence"]["all"]["within"]["auc_pr"]]
        if year == 2019:
            ratios += [e["auc_pr"] / per for e in pr19["sampling_noise_SMOLDER"]["runs"]]
    out["A9"] = dict(sampling_noise_2019=pr19["sampling_noise_SMOLDER"], ratio_min=min(ratios), ratio_max=max(ratios))

    pf = J(f"{S}/prefire_inputs_2020_numbers.json")["prefire_by_outcome"]
    out["A10"] = {v: {o: dict(x=d["x"], mean=d["mean"], ci_lo_last=d["ci95_lo"][-1], ci_hi_last=d["ci95_hi"][-1])
                      for o, d in pf[v].items()} for v in pf}

    os.environ["SMOLDER_DATA"] = data_dir
    land = np.asarray(open_zarr_root(os.path.join(data_dir, "cube_daily_smgrid_2020.zarr"))["landmask"][...]) > 0
    lat = -9.005000114 - (np.arange(land.shape[0]) + 0.5) * 0.009997121616580312
    km2 = (0.009997121616580312 * 110.9) * (0.009997566018978103 * 111.32 * np.cos(np.radians(lat)))
    mean_km2 = float((km2 * land.sum(1)).sum() / land.sum())
    nat = J(f"{S}/national_2020.json")
    ab = J(f"{S}/adaptive_budget_2020.json")["adaptive_best"]
    out["A11"] = dict(land_pixels=int(land.sum()), mean_land_pixel_km2=mean_km2, fire_pixels_per_day=nat["fire_px_total"] / nat["n_days"])
    for name in ("SMOLDER", "persistence"):
        b = ab[name]["f2"]
        px = b["mean_share"] * land.sum()
        out["A11"][name] = dict(
            flagged_pixels=float(px), flagged_km2=float(px * mean_km2),
            burned_pixels=float(b["recall"] * nat["fire_px_total"] / nat["n_days"]),
        )

    c = torch.load(os.path.join(repo_dir, "checkpoints", "smolder_causal_swa.ckpt"), map_location="cpu", weights_only=False)
    h, dm = dict(c["hyper_parameters"]), dict(c["datamodule_hyper_parameters"])
    out["A12"] = dict(
        issue_days={k: v["n_final"] for k, v in J(os.path.join(repo_dir, "results", "issue_day_counts.json")).items()},
        national_days={y: J(f"{f}/national_{y}.json")["n_days"] for y, f in ((2019, F), (2020, S))},
        parameters=int(sum(v.numel() for v in c["state_dict"].values() if v.dtype.is_floating_point)),
        model={k: h[k] for k in ("hidden_dim", "kernel_size", "pos_weight_start", "pos_weight_end", "pos_weight_anneal_epochs",
                                 "dice_end_epoch", "aux_loss_weight", "isolation_gamma", "soft_pos", "soft_neg", "cosine_t_max")},
        data={k: dm[k] for k in ("patch_size", "samples_per_epoch", "min_pos_pixels", "new_fire_frac",
                                 "fire_history_dropout_prob")},
        pos_frac="0.5 (zarr_dual_datamodule.py, DualDataModule.setup)",
        validation_patches=max(1024, dm["samples_per_epoch"] // 4),
        averaged_from=c["averaged_from"],
    )

    slow = open_zarr_root(os.path.join(data_dir, "cube_slow_8day.zarr"))
    thr = J(f"{F}/adaptive_budget_2019.json")["adaptive_best"]["persistence"]["f2"]["threshold"]
    lag = J(os.path.join(repo_dir, "results", "lag_analysis_causal.json"))["summary"]
    out["B"] = dict(
        slow_channels=list(slow.attrs["channels"]),
        slow_aggregation=list(slow.attrs["agg"]),
        persistence_f2_threshold=thr,
        flagged_if_distance_px_at_most=float(np.expm1(-thr)),
        lag_variables=list(lag),
        permutation_fire_history_channels="3 fire history windows and the proximity exp(-d/5 px) "
                                          "(explain_topk.py: range(fh0, fh0 + ds.n_fire_hist_channels))",
    )
    return out


def main():
    repo_dir, data_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    out = verify_all(repo_dir, data_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1, default=float)
    print("wrote", out_path)


if __name__ == "__main__":
    main()

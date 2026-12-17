"""kf_sim2real_mc の実験一式（並列実行）．

段階
  abc     : 実機の 5 本の結果（第28回(2)）に合うパラメータを近似ベイズ計算で探す
  post    : 事後サンプルごとに，新しい走行を多数走らせて期待値を出す
  repro   : n 本の実験をくり返し，改善が統計的に言える確率（検出力）を n ごとに出す
  insample: 倍率補正値を同じ 5 本から求めたときの見かけの良さ（楽観の偏り）
  oat     : 事後中央値から 1 つずつパラメータを動かして，KF の効果が崩れる所を探す
  lhs     : パラメータ空間全体（ラテン超方格）で KF が効く範囲の割合と効いているパラメータ
使い方: python kf_sim2real_experiments.py OUT_DIR [段階 ...]
"""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kf_sim2real_mc as M  # noqa: E402

N_WORKERS = os.cpu_count() or 1

# 実機の観測（第28回(2)：スタート → LAP 直後の灰色の丸，5 本，停止位置のズレ）
OBS = {
    "raw": 12.9,       # オドメトリ（生）
    "off_sc": 9.5,     # ジャイロの補正だけ（3.9〜18.0）
    "kf": 13.7,        # 倍率の補正なしの KF
    "kf_sc": 7.1,      # KF（5.4〜8.2）
    "off_sc_min": 3.9, "off_sc_max": 18.0,
    "kf_sc_min": 5.4, "kf_sc_max": 8.2,
}

# 事前分布（一様）．noise は実機の停止直後の値で固定
PRIOR = {
    "b0": (0.0, 0.12),
    "b0_sd": (0.0, 0.05),
    "drift": (0.0, 0.06),
    "scale": (0.012, 0.024),
    "scale_sd": (0.0, 0.005),
    "wobble": (0.03, 1.0),
    "align": (0.0, 1.0),
    "slip": (0.0, 0.05),
    "wheel": (0.0, 0.03),
    "truth": (0.0, 4.0),  # 地図から推定した「実際の位置」の誤差 [cm]
}
if os.environ.get("KF_MODEL") == "H1":
    # 仮説 H1：曲がるたびにジャイロが不規則に読み違える
    PRIOR["turn_err"] = (0.0, 3.0)
PKEYS = tuple(PRIOR)
FIXED = {"noise": 0.07}


def sample_prior(rng, n):
    return {k: rng.uniform(lo, hi, size=n) for k, (lo, hi) in PRIOR.items()}


def lanes_from(theta: dict, reps: int) -> dict:
    """サンプルごとのパラメータを reps 本ずつ繰り返したレーン配列にする．"""
    keys = [k for k in PKEYS if k != "truth"] + [k for k in FIXED if k in theta]
    p = {k: np.repeat(np.asarray(theta[k]), reps) for k in keys}
    n = len(next(iter(p.values())))
    for k, v in FIXED.items():
        if k not in theta:
            p[k] = np.full(n, v)
    return p


def end_errors(res: dict, truth_cm: np.ndarray, rng) -> dict:
    """真値（地図からの推定）の誤差を全手法に共通で足した終端誤差 [cm]．"""
    n = len(truth_cm)
    ex = truth_cm / 100.0 * rng.standard_normal(n)
    ey = truth_cm / 100.0 * rng.standard_normal(n)
    return {m: 100.0 * np.hypot(res[f"dx_{m}"] + ex, res[f"dy_{m}"] + ey) for m in M.METHODS}


def run_group(theta: dict, reps: int, seed: int, mode: str, n_cal: int = 5):
    """サンプルごとに reps 本走らせる．

    mode='in'  : 倍率を同じ reps 本から求めて評価（実機のやり方）
    mode='out' : 倍率を別の n_cal 本から求め，reps 本で評価
    戻り値: 終端誤差 [cm]（形 (サンプル数, reps)）の dict と KF の更新回数
    """
    ns = len(theta[PKEYS[0]])
    rng = np.random.default_rng(seed + 1)
    if mode == "in":
        p = lanes_from(theta, reps)
        cal = M.simulate(p, ns * reps, seed)
        s_hat = cal["s_run"].reshape(ns, reps).mean(axis=1)
        res = M.simulate(p, ns * reps, seed, s_hat=np.repeat(s_hat, reps))
    else:
        pc = lanes_from(theta, n_cal)
        cal = M.simulate(pc, ns * n_cal, seed + 104729)
        s_hat = cal["s_run"].reshape(ns, n_cal).mean(axis=1)
        p = lanes_from(theta, reps)
        res = M.simulate(p, ns * reps, seed, s_hat=np.repeat(s_hat, reps))
    truth = np.repeat(np.asarray(theta["truth"]), reps)
    e = end_errors(res, truth, rng)
    out = {m: e[m].reshape(ns, reps) for m in M.METHODS}
    out["upd"] = res["kf_updates"].reshape(ns, reps)
    out["s_hat"] = s_hat
    out["true_scale"] = res["true_scale"].reshape(ns, reps)
    return out


# ---------------------------------------------------------------------------
# abc
# ---------------------------------------------------------------------------
def _abc_chunk(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    th = sample_prior(rng, n)
    r = run_group(th, 5, seed * 13 + 1, "in")
    s = {
        "raw": r["raw"].mean(1), "off_sc": r["off_sc"].mean(1), "kf": r["kf"].mean(1),
        "kf_sc": r["kf_sc"].mean(1),
        "off_sc_min": r["off_sc"].min(1), "off_sc_max": r["off_sc"].max(1),
        "kf_sc_min": r["kf_sc"].min(1), "kf_sc_max": r["kf_sc"].max(1),
        "all5": (r["kf_sc"] < r["raw"]).all(1),
    }
    return th, s


def stage_abc(out_dir, n_total=400_000, chunk=2_000):
    t0 = time.time()
    jobs = [(1000 + i, chunk) for i in range(n_total // chunk)]
    with Pool(N_WORKERS) as pool:
        parts = pool.map(_abc_chunk, jobs)
    th = {k: np.concatenate([p[0][k] for p in parts]) for k in PKEYS}
    st = {k: np.concatenate([p[1][k] for p in parts]) for k in parts[0][1]}
    # 距離：平均は 1.5 cm，範囲は 4 cm を 1 とする．5 本とも減った条件は必須
    d = np.zeros(len(th["b0"]))
    for k in ("raw", "off_sc", "kf", "kf_sc"):
        d += ((st[k] - OBS[k]) / 1.5) ** 2
    for k in ("off_sc_min", "off_sc_max", "kf_sc_min", "kf_sc_max"):
        d += ((st[k] - OBS[k]) / 4.0) ** 2
    d = np.sqrt(d)
    d[~st["all5"]] = np.inf
    n_acc = int(0.005 * len(d))
    idx = np.argsort(d)[:n_acc]
    np.savez(os.path.join(out_dir, "abc.npz"), d=d, idx=idx,
             **{f"th_{k}": th[k] for k in PKEYS}, **{f"st_{k}": st[k] for k in st})
    info = {"n_prior": len(d), "n_accept": n_acc, "eps": float(d[idx[-1]]),
            "seconds": time.time() - t0, "lanes": len(d) * 5 * 2}
    json.dump(info, open(os.path.join(out_dir, "abc_info.json"), "w"), indent=1)
    print("abc", info)


def load_post(out_dir):
    z = np.load(os.path.join(out_dir, "abc.npz"))
    idx = z["idx"]
    return {k: z[f"th_{k}"][idx] for k in PKEYS}, z


# ---------------------------------------------------------------------------
# post: 事後サンプルごとの期待値（新しい走行 200 本，倍率は別の 5 本から）
# ---------------------------------------------------------------------------
def _post_chunk(args):
    th, seed, reps = args
    r = run_group(th, reps, seed, "out")
    return r


def split_theta(th, k):
    n = len(th[PKEYS[0]])
    bounds = np.linspace(0, n, k + 1).astype(int)
    return [{kk: th[kk][a:b] for kk in PKEYS} for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def stage_post(out_dir, reps=200):
    t0 = time.time()
    th, _ = load_post(out_dir)
    parts = split_theta(th, 4 * N_WORKERS)
    with Pool(N_WORKERS) as pool:
        res = pool.map(_post_chunk, [(p, 50_000 + i, reps) for i, p in enumerate(parts)])
    out = {m: np.concatenate([r[m] for r in res]) for m in list(M.METHODS) + ["upd", "true_scale"]}
    out["s_hat"] = np.concatenate([r["s_hat"] for r in res])
    np.savez(os.path.join(out_dir, "post.npz"), **out)
    print("post", time.time() - t0, "s", out["raw"].shape)


# ---------------------------------------------------------------------------
# insample: 同じ 5 本で倍率を求めて評価 vs 別の走行で評価
# ---------------------------------------------------------------------------
def _ins_chunk(args):
    th, seed, n_rep = args
    ins, outs = [], []
    for j in range(n_rep):
        a = run_group(th, 5, seed + 17 * j, "in")
        b = run_group(th, 5, seed + 17 * j + 3, "out")
        ins.append({m: a[m].mean(1) for m in M.METHODS})
        outs.append({m: b[m].mean(1) for m in M.METHODS})
    return ({m: np.stack([x[m] for x in ins], 1) for m in M.METHODS},
            {m: np.stack([x[m] for x in outs], 1) for m in M.METHODS})


def stage_insample(out_dir, n_rep=40):
    t0 = time.time()
    th, _ = load_post(out_dir)
    parts = split_theta(th, 4 * N_WORKERS)
    with Pool(N_WORKERS) as pool:
        res = pool.map(_ins_chunk, [(p, 70_000 + 1000 * i, n_rep) for i, p in enumerate(parts)])
    out = {}
    for m in M.METHODS:
        out[f"in_{m}"] = np.concatenate([r[0][m] for r in res])
        out[f"out_{m}"] = np.concatenate([r[1][m] for r in res])
    np.savez(os.path.join(out_dir, "insample.npz"), **out)
    print("insample", time.time() - t0, "s")


# ---------------------------------------------------------------------------
# oat: 事後中央値から 1 つずつ動かす（sim の値 → 実機の 2〜3 倍まで）
# ---------------------------------------------------------------------------
OAT_RANGE = {
    "b0": (0.0, 0.2), "b0_sd": (0.0, 0.1), "drift": (0.0, 0.15),
    "scale": (0.0, 0.05), "scale_sd": (0.0, 0.015), "wobble": (0.02, 1.5),
    "align": (0.0, 2.0), "slip": (0.0, 0.1), "wheel": (0.0, 0.06), "truth": (0.0, 6.0),
    "noise": (0.0015, 0.3), "turn_err": (0.0, 4.0),
}


def _oat_chunk(args):
    key, vals, base, seed, reps = args
    th = {k: np.full(len(vals), base[k]) for k in PKEYS}
    th[key] = vals
    r = run_group(th, reps, seed, "out")
    return key, vals, {m: r[m].mean(1) for m in M.METHODS}, \
        {m: r[m].std(1) for m in M.METHODS}, r["upd"].mean(1), \
        {"p_kfsc_lt_offsc": (r["kf_sc"] < r["off_sc"]).mean(1),
         "p_kfsc_lt_raw": (r["kf_sc"] < r["raw"]).mean(1)}


def stage_oat(out_dir, n_pts=25, reps=3000, wobble=None, name="oat.json"):
    t0 = time.time()
    th, _ = load_post(out_dir)
    base = {k: float(np.median(th[k])) for k in PKEYS}
    if wobble is not None:
        base["wobble"] = wobble
    jobs = []
    for i, (k, (lo, hi)) in enumerate(OAT_RANGE.items()):
        vals = np.linspace(lo, hi, n_pts)
        for j in range(0, n_pts, 5):
            jobs.append((k, vals[j:j + 5], base, 90_000 + 100 * i + j, reps))
    with Pool(N_WORKERS) as pool:
        res = pool.map(_oat_chunk, jobs)
    out = {"base": base}
    for k in OAT_RANGE:
        rs = [r for r in res if r[0] == k]
        out[k] = {
            "vals": np.concatenate([r[1] for r in rs]).tolist(),
            "mean": {m: np.concatenate([r[2][m] for r in rs]).tolist() for m in M.METHODS},
            "sd": {m: np.concatenate([r[3][m] for r in rs]).tolist() for m in M.METHODS},
            "upd": np.concatenate([r[4] for r in rs]).tolist(),
            "p_kfsc_lt_offsc": np.concatenate([r[5]["p_kfsc_lt_offsc"] for r in rs]).tolist(),
            "p_kfsc_lt_raw": np.concatenate([r[5]["p_kfsc_lt_raw"] for r in rs]).tolist(),
        }
    json.dump(out, open(os.path.join(out_dir, name), "w"))
    print(name, time.time() - t0, "s")


def stage_oat_active(out_dir):
    """KF が働く揺れ（0.1°）にして，同じ感度を調べる．"""
    stage_oat(out_dir, wobble=0.1, name="oat_active.json")


def _xunit_chunk(args):
    base, scales, s_cal, seed, reps = args
    th = {k: np.full(len(scales), base[k]) for k in PKEYS}
    th["scale"] = scales
    p = lanes_from(th, reps)
    n = len(scales) * reps
    res = M.simulate(p, n, seed, s_hat=np.full(n, s_cal))
    e = end_errors(res, np.repeat(th["truth"], reps), np.random.default_rng(seed + 1))
    return {m: e[m].reshape(len(scales), reps).mean(1) for m in M.METHODS}, res["kf_updates"].reshape(len(scales), reps).mean(1)


def stage_xunit(out_dir, reps=4000):
    """機体 1 で求めた倍率（事後中央値）を，倍率の違う別の機体に使い回す．"""
    t0 = time.time()
    th, _ = load_post(out_dir)
    base = {k: float(np.median(th[k])) for k in PKEYS}
    s_cal = base["scale"]
    scales = np.linspace(0.0, 0.04, 17)
    out = {"s_cal": s_cal, "scales": scales.tolist()}
    jobs = []
    for w in (0.1, base["wobble"]):
        b = dict(base); b["wobble"] = w
        for j in range(0, len(scales), 3):
            jobs.append((b, scales[j:j + 3], s_cal, 120_000 + int(w * 1000) + j, reps))
    with Pool(N_WORKERS) as pool:
        res = pool.map(_xunit_chunk, jobs)
    half = len(jobs) // 2
    for key, rs in (("active", res[:half]), ("inactive", res[half:])):
        out[key] = {m: np.concatenate([r[0][m] for r in rs]).tolist() for m in M.METHODS}
        out[key]["upd"] = np.concatenate([r[1] for r in rs]).tolist()
    out["wobble_active"] = 0.1
    out["wobble_inactive"] = base["wobble"]
    json.dump(out, open(os.path.join(out_dir, "xunit.json"), "w"))
    print("xunit", time.time() - t0, "s")


# ---------------------------------------------------------------------------
# lhs: 広い範囲（OAT_RANGE）全体での KF の効き方
# ---------------------------------------------------------------------------
LHS_KEYS = tuple(k for k in OAT_RANGE if k != "noise")


def _lhs_chunk(args):
    seed, n, reps = args
    rng = np.random.default_rng(seed)
    th = {}
    for k in LHS_KEYS:
        lo, hi = OAT_RANGE[k]
        u = (rng.permutation(n) + rng.uniform(size=n)) / n
        th[k] = lo + (hi - lo) * u
    r = run_group(th, reps, seed * 7 + 5, "out")
    return th, {m: r[m].mean(1) for m in M.METHODS}, r["upd"].mean(1)


def stage_lhs(out_dir, n_total=20_000, chunk=500, reps=50):
    t0 = time.time()
    jobs = [(300_000 + i, chunk, reps) for i in range(n_total // chunk)]
    with Pool(N_WORKERS) as pool:
        res = pool.map(_lhs_chunk, jobs)
    out = {f"th_{k}": np.concatenate([r[0][k] for r in res]) for k in LHS_KEYS}
    for m in M.METHODS:
        out[f"m_{m}"] = np.concatenate([r[1][m] for r in res])
    out["upd"] = np.concatenate([r[2] for r in res])
    np.savez(os.path.join(out_dir, "lhs.npz"), **out)
    print("lhs", time.time() - t0, "s", n_total * reps * 2, "lanes")


# ---------------------------------------------------------------------------
# sim の名目値での結果（比較用）
# ---------------------------------------------------------------------------
def stage_simnom(out_dir, reps=20_000):
    th = {k: np.array([0.0]) for k in PKEYS}
    for k in GAP_KEYS_SIM:
        th[k] = np.array([M.GAP_PARAMS[k][0]])
    th["truth"] = np.array([0.0])
    th["noise"] = np.array([M.GAP_PARAMS["noise"][0]])
    r = run_group(th, reps, 123, "out")
    np.savez(os.path.join(out_dir, "simnom.npz"), **{m: r[m][0] for m in M.METHODS}, upd=r["upd"][0])
    print("simnom", {m: round(float(r[m].mean()), 2) for m in M.METHODS})


GAP_KEYS_SIM = tuple(k for k in M.GAP_ORDER if k in PKEYS)

STAGES = {"abc": stage_abc, "post": stage_post, "insample": stage_insample,
          "oat": stage_oat, "lhs": stage_lhs, "simnom": stage_simnom,
          "oat_active": stage_oat_active, "xunit": stage_xunit}

if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    for st in sys.argv[2:] or list(STAGES):
        STAGES[st](out_dir)

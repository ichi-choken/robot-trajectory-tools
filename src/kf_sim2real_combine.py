"""H0（曲がりごとの読み違いなし）と H1（あり）の ABC の結果を合わせ，仮説を比べる．

使い方: KF_MODEL=H1 python kf_sim2real_combine.py H0_DIR H1_DIR OUT_DIR
- 2 つの仮説から同じ数（40 万通り）ずつ引いているので，事前の重みは半々
- 距離は 2 通り：full（倍率補正なしの KF の 13.7 cm も合わせる），nokf（合わせない）
- OUT_DIR には nokf で選んだ事後サンプルを abc.npz として書き，後の段階の入力にする
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kf_sim2real_experiments as E  # noqa: E402

ST = ("raw", "off_sc", "kf", "kf_sc", "off_sc_min", "off_sc_max", "kf_sc_min", "kf_sc_max", "all5")


def dist(st, use_kf):
    d = np.zeros(len(st["raw"]))
    for k in ("raw", "off_sc", "kf", "kf_sc"):
        if k == "kf" and not use_kf:
            continue
        d += ((st[k] - E.OBS[k]) / 1.5) ** 2
    for k in ("off_sc_min", "off_sc_max", "kf_sc_min", "kf_sc_max"):
        d += ((st[k] - E.OBS[k]) / 4.0) ** 2
    d = np.sqrt(d)
    d[~st["all5"].astype(bool)] = np.inf
    return d


def main(h0, h1, out):
    os.makedirs(out, exist_ok=True)
    z0 = np.load(os.path.join(h0, "abc.npz"))
    z1 = np.load(os.path.join(h1, "abc.npz"))
    n0 = len(z0["th_b0"]); n1 = len(z1["th_b0"])
    th = {}
    for k in E.PKEYS:
        a = z0[f"th_{k}"] if f"th_{k}" in z0 else np.zeros(n0)
        th[k] = np.concatenate([a, z1[f"th_{k}"]])
    st = {k: np.concatenate([z0[f"st_{k}"], z1[f"st_{k}"]]) for k in ST}
    model = np.concatenate([np.zeros(n0, int), np.ones(n1, int)])
    S = {"n_h0": n0, "n_h1": n1}
    for name, use_kf in (("full", True), ("nokf", False)):
        d = dist(st, use_kf)
        n_acc = int(0.005 * len(d))
        idx = np.argsort(d)[:n_acc]
        g = st["off_sc"][idx] - st["kf_sc"][idx]
        S[name] = {
            "n_accept": n_acc, "eps": float(d[idx[-1]]),
            "p_H1": float(model[idx].mean()),
            "turn_err_q05_50_95": [round(float(x), 3) for x in np.percentile(th["turn_err"][idx], [5, 50, 95])],
            "fit": {k: [round(float(x), 2) for x in np.percentile(st[k][idx], [5, 50, 95])]
                    for k in ("raw", "off_sc", "kf", "kf_sc")},
            "gain_offsc_minus_kfsc_5runs": [round(float(x), 2) for x in np.percentile(g, [5, 50, 95])],
        }
        # 5 本で 2.4 cm 以上の差（実機と同じかそれ以上）が出た割合（受け入れたものの中で）
        S[name]["p_gain_ge_2.4"] = float((g >= 2.4).mean())
        if name == "nokf":
            np.savez(os.path.join(out, "abc.npz"), d=d, idx=idx, model=model,
                     **{f"th_{k}": th[k] for k in E.PKEYS}, **{f"st_{k}": st[k] for k in ST})
            info0 = json.load(open(os.path.join(h0, "abc_info.json")))
            info1 = json.load(open(os.path.join(h1, "abc_info.json")))
            json.dump({"n_prior": len(d), "n_accept": n_acc, "eps": float(d[idx[-1]]),
                       "seconds": info0["seconds"] + info1["seconds"],
                       "lanes": info0["lanes"] + info1["lanes"], "distance": "nokf"},
                      open(os.path.join(out, "abc_info.json"), "w"), indent=1)
    # 事前全体で：倍率補正ありの KF がジャイロ補正より 2.4 cm 以上良かった割合（仮説ごと）
    g_all = st["off_sc"] - st["kf_sc"]
    S["prior_p_gain_ge_2.4"] = {"H0": float((g_all[model == 0] >= 2.4).mean()),
                                "H1": float((g_all[model == 1] >= 2.4).mean())}
    S["prior_p_gain_ge_1"] = {"H0": float((g_all[model == 0] >= 1).mean()),
                              "H1": float((g_all[model == 1] >= 1).mean())}
    json.dump(S, open(os.path.join(out, "model_compare.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

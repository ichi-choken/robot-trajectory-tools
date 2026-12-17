"""kf_sim2real_experiments の結果を集計し，図と要約 JSON を作る．

使い方: python kf_sim2real_report.py RESULT_DIR FIG_DIR
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kf_sim2real_experiments as E  # noqa: E402
import kf_sim2real_mc as M  # noqa: E402

plt.rcParams["font.family"] = ["IPAGothic", "IPAPGothic", "WenQuanYi Zen Hei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["svg.fonttype"] = "none"

LABEL = {"raw": "生データ", "off": "オフセットを引く", "off_sc": "ジャイロ補正（オフセット＋倍率）",
         "kf": "KF（倍率補正なし）", "kf_sc": "KF（倍率補正あり）"}
COLOR = {"raw": "#3b6fb6", "off": "#8aa", "off_sc": "#e08a1e", "kf": "#9b59b6", "kf_sc": "#c0392b"}
PNAME = {"b0": "オフセット [°/s]", "b0_sd": "オフセットの走行ごとのばらつき [°/s]",
         "drift": "走行中のオフセットの変化 [°/s]", "scale": "ジャイロの倍率の誤差 [-]",
         "scale_sd": "倍率の走行ごとのばらつき [-]", "wobble": "ライントレースの揺れ [°]",
         "align": "線と地図の向きのずれ [°]", "slip": "曲がる間の滑り [-]",
         "wheel": "車輪の半径の誤差 [-]", "truth": "実際の位置（地図推定）の誤差 [cm]",
         "noise": "ジャイロの雑音 [°/s]", "turn_err": "曲がりごとの読み違い [°]"}


def q(a, ps=(5, 50, 95)):
    return [round(float(x), 3) for x in np.percentile(a, ps)]


def main(rd, fd):
    os.makedirs(fd, exist_ok=True)
    S = {}

    # ------------------------------------------------------------- ABC
    th, z = E.load_post(rd)
    info = json.load(open(os.path.join(rd, "abc_info.json")))
    S["abc"] = info
    mc = os.path.join(rd, "model_compare.json")
    if os.path.exists(mc):
        S["model_compare"] = json.load(open(mc))
    S["posterior"] = {k: {"prior": list(E.PRIOR[k]), "q05_50_95": q(th[k])} for k in E.PKEYS}
    idx = z["idx"]
    S["abc_fit"] = {k: q(z[f"st_{k}"][idx]) for k in ("raw", "off_sc", "kf", "kf_sc")}

    fig, axs = plt.subplots(2, 6, figsize=(17, 5.4))
    for ax in list(axs.flat)[len(E.PKEYS):]:
        ax.axis("off")
    for ax, k in zip(axs.flat, E.PKEYS):
        lo, hi = E.PRIOR[k]
        ax.hist(th[k], bins=30, range=(lo, hi), color="#c0392b", alpha=0.75, density=True, label="実機に合う値")
        ax.axhline(1 / (hi - lo), color="gray", ls="--", lw=1, label="事前（一様）")
        if k in M.GAP_PARAMS:
            ax.axvline(M.GAP_PARAMS[k][0], color="#3b6fb6", lw=1.5, label="sim の値")
        ax.set_title(PNAME[k], fontsize=9)
        ax.set_yticks([])
    axs.flat[0].legend(fontsize=7)
    fig.suptitle("実機の 5 本（第28回(2)）に合うパラメータの分布（近似ベイズ計算）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図1_実機に合うパラメータ.png")); fig.savefig(os.path.join(fd, "図1_実機に合うパラメータ.svg"))
    plt.close(fig)

    # ------------------------------------------------------------- post
    P = np.load(os.path.join(rd, "post.npz"))
    sim = np.load(os.path.join(rd, "simnom.npz"))
    means = {m: P[m].mean(1) for m in M.METHODS}
    S["post_mean_cm"] = {m: q(means[m]) for m in M.METHODS}
    S["sim_mean_cm"] = {m: round(float(sim[m].mean()), 2) for m in M.METHODS}
    S["sim_upd"] = float(sim["upd"].mean())
    S["post_upd"] = q(P["upd"].mean(1))
    S["p_mean_kfsc_lt_raw"] = float((means["kf_sc"] < means["raw"]).mean())
    S["p_mean_kfsc_lt_offsc"] = float((means["kf_sc"] < means["off_sc"]).mean())
    S["p_mean_kf_lt_raw"] = float((means["kf"] < means["raw"]).mean())
    S["p_run_kfsc_lt_raw"] = q((P["kf_sc"] < P["raw"]).mean(1))
    S["p_run_kfsc_lt_offsc"] = q((P["kf_sc"] < P["off_sc"]).mean(1))
    red = 1 - means["kf_sc"] / means["raw"]
    S["reduction_vs_raw"] = q(red)
    S["reduction_sim"] = round(float(1 - sim["kf_sc"].mean() / sim["raw"].mean()), 3)
    S["p_reduction_ge_30pct"] = float((red >= 0.30).mean())

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ms = ("raw", "off_sc", "kf", "kf_sc")
    ax = axs[0]
    pos = np.arange(len(ms))
    vp = ax.violinplot([means[m] for m in ms], positions=pos, showmedians=True, widths=0.8)
    for b, m in zip(vp["bodies"], ms):
        b.set_facecolor(COLOR[m]); b.set_alpha(0.55)
    ax.scatter(pos, [sim[m].mean() for m in ms], marker="D", color="k", zorder=3, label="sim の名目値")
    ax.scatter(pos, [E.OBS[m] for m in ms], marker="*", s=140, color="gold", edgecolor="k", zorder=3,
               label="実機の 5 本（観測）")
    ax.set_xticks(pos); ax.set_xticklabels([LABEL[m] for m in ms], fontsize=8, rotation=12)
    ax.set_ylabel("停止位置のズレの期待値 [cm]")
    ax.set_title(f"新しい走行での期待値（実機に合う世界 {len(means['raw']):,} 通り × 200 本）", fontsize=10)
    ax.legend(fontsize=8)
    ax = axs[1]
    ax.hist(100 * red, bins=40, color="#c0392b", alpha=0.75)
    ax.axvline(100 * (1 - 7.1 / 12.9), color="gold", lw=2, label=f"実機 5 本：{100*(1-7.1/12.9):.0f}%")
    ax.axvline(100 * S["reduction_sim"], color="k", lw=1.5, ls="--", label=f"sim：{100*S['reduction_sim']:.0f}%")
    ax.set_xlabel("KF（倍率補正あり）で生データから減る割合 [%]")
    ax.set_title("ズレが減る割合の分布（実機に合う世界ごと）", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図2_simと実機の期待値.png")); fig.savefig(os.path.join(fd, "図2_simと実機の期待値.svg"))
    plt.close(fig)

    # ------------------------------------------------------------- repro
    rng = np.random.default_rng(0)
    ns = (3, 5, 8, 10, 15, 20, 30, 50)
    B = 200
    rep = {}
    nsamp, R = P["raw"].shape
    for comp, base in (("vs_raw", "raw"), ("vs_offsc", "off_sc")):
        d_all = P[base] - P["kf_sc"]  # 正なら KF が良い
        rep[comp] = {}
        for n in ns:
            sel = np.argsort(rng.random((nsamp, B, R)), axis=2)[:, :, :n]
            d = np.take_along_axis(np.repeat(d_all[:, None, :], B, 1), sel, 2)
            mu = d.mean(2); sd = d.std(2, ddof=1) + 1e-12
            tval = mu / (sd / np.sqrt(n))
            p = stats.t.sf(tval, n - 1)
            power = (p < 0.05).mean()
            allpos = (d > 0).all(2).mean()
            hw = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            rep[comp][n] = {"power": float(power), "all_improve": float(allpos),
                            "ci_halfwidth_cm": q(hw.ravel()),
                            "sign_wrong": float((mu < 0).mean())}
    S["repro"] = rep
    # 平均ズレ（kf_sc）の 95% 信頼区間の幅
    ci = {}
    for n in ns:
        sel = np.argsort(rng.random((nsamp, B, R)), axis=2)[:, :, :n]
        x = np.take_along_axis(np.repeat(P["kf_sc"][:, None, :], B, 1), sel, 2)
        hw = stats.t.ppf(0.975, n - 1) * x.std(2, ddof=1) / np.sqrt(n)
        ci[n] = q(hw.ravel())
    S["ci_kfsc_mean"] = ci

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axs[0]
    for comp, lab, c in (("vs_raw", "生データより小さい", COLOR["raw"]),
                         ("vs_offsc", "ジャイロ補正より小さい", COLOR["off_sc"])):
        ax.plot(ns, [rep[comp][n]["power"] for n in ns], "o-", color=c, label=f"KF が{lab}と言える確率")
    ax.axhline(0.8, color="gray", ls=":", lw=1)
    ax.axvline(5, color="gold", lw=2, alpha=0.6, label="今の本数（5 本）")
    ax.set_xlabel("走行の本数 n"); ax.set_ylabel("片側 t 検定 p<0.05 になる確率（検出力）")
    ax.set_ylim(0, 1.02); ax.legend(fontsize=8)
    ax.set_title("何本走らせれば「KF で減った」と言えるか", fontsize=10)
    ax = axs[1]
    med = [ci[n][1] for n in ns]; lo = [ci[n][0] for n in ns]; hi = [ci[n][2] for n in ns]
    ax.fill_between(ns, lo, hi, color="#c0392b", alpha=0.2, label="世界ごとの 5〜95%")
    ax.plot(ns, med, "o-", color="#c0392b", label="中央値")
    ax.set_xlabel("走行の本数 n"); ax.set_ylabel("平均ズレの 95% 信頼区間の半幅 [cm]")
    ax.set_title("KF（倍率補正あり）の平均ズレの精度", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図3_本数と検出力.png")); fig.savefig(os.path.join(fd, "図3_本数と検出力.svg"))
    plt.close(fig)

    # ------------------------------------------------------------- insample
    I = np.load(os.path.join(rd, "insample.npz"))
    ins = {}
    for m in ("off_sc", "kf_sc"):
        bias = I[f"in_{m}"] - I[f"out_{m}"]
        ins[m] = {"bias_cm": q(bias.ravel()), "mean_bias_cm": round(float(bias.mean()), 3),
                  "rel_bias": round(float(bias.mean() / I[f"out_{m}"].mean()), 3)}
    S["insample"] = ins
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in ("off_sc", "kf_sc"):
        bias = (I[f"in_{m}"] - I[f"out_{m}"]).ravel()
        ax.hist(bias, bins=60, range=(-8, 8), alpha=0.55, color=COLOR[m], label=LABEL[m], density=True)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("同じ 5 本で補正値を求めた評価 − 別の 5 本で評価 [cm]（負＝良く見える）")
    ax.set_title("補正値を同じ 5 本から求めたときの見かけの差", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図4_同じ走行で補正値を求める影響.png")); fig.savefig(os.path.join(fd, "図4_同じ走行で補正値を求める影響.svg"))
    plt.close(fig)

    # ------------------------------------------------------------- oat
    O = json.load(open(os.path.join(rd, "oat_active.json")))
    base = json.load(open(os.path.join(rd, "oat.json")))["base"]
    S["oat_base"] = {k: round(v, 4) for k, v in base.items()}
    keys = list(E.OAT_RANGE)
    fig, axs = plt.subplots(3, 5, figsize=(19, 10))
    for ax in list(axs.flat)[len(keys):-1]:
        ax.axis("off")
    oat_sum = {}
    for ax, k in zip(axs.flat, keys):
        d = O[k]; x = np.array(d["vals"])
        for m in ("raw", "off_sc", "kf_sc"):
            y = np.array(d["mean"][m])
            ax.plot(x, y, color=COLOR[m], label=LABEL[m])
        ax2 = ax.twinx()
        ax2.plot(x, d["upd"], color="gray", ls=":", lw=1)
        ax2.set_ylim(0, max(30, max(d["upd"]) * 1.1)); ax2.tick_params(labelsize=7, colors="gray")
        if k in M.GAP_PARAMS:
            ax.axvline(M.GAP_PARAMS[k][0], color="#3b6fb6", lw=1, ls="--")
        ax.axvline(base.get(k, M.GAP_PARAMS["noise"][1] if k == "noise" else 0) if k != "wobble" else 0.1,
                   color="gold", lw=2, alpha=0.7)
        ax.set_title(PNAME[k], fontsize=9); ax.tick_params(labelsize=7)
        gain = np.array(d["mean"]["off_sc"]) - np.array(d["mean"]["kf_sc"])
        oat_sum[k] = {"vals": [round(v, 4) for v in x.tolist()],
                      "kf_sc": [round(v, 2) for v in d["mean"]["kf_sc"]],
                      "off_sc": [round(v, 2) for v in d["mean"]["off_sc"]],
                      "raw": [round(v, 2) for v in d["mean"]["raw"]],
                      "upd": [round(v, 1) for v in d["upd"]],
                      "p_kfsc_lt_offsc": [round(v, 3) for v in d["p_kfsc_lt_offsc"]],
                      "gain_vs_offsc": [round(v, 2) for v in gain.tolist()]}
    axs.flat[-1].axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    axs.flat[-1].legend(h + [plt.Line2D([], [], color="gray", ls=":"), plt.Line2D([], [], color="#3b6fb6", ls="--"),
                             plt.Line2D([], [], color="gold", lw=2)],
                        l + ["KF の更新回数（右軸）", "sim の値", "基準点（実機に合う値の中央値．揺れだけ 0.1°）"], fontsize=9, loc="center")
    fig.suptitle("KF が働く揺れ（0.1°）で，1 つずつ差を広げたときの停止位置のズレの期待値 [cm]（各点 3000 本，他は実機に合う値の中央値）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図5_差を1つずつ広げる.png")); fig.savefig(os.path.join(fd, "図5_差を1つずつ広げる.svg"))
    plt.close(fig)
    S["oat"] = oat_sum

    # ------------------------------------------------------------- lhs
    L = np.load(os.path.join(rd, "lhs.npz"))
    gain_raw = L["m_raw"] - L["m_kf_sc"]
    gain_off = L["m_off_sc"] - L["m_kf_sc"]
    S["lhs"] = {
        "n_configs": int(len(gain_raw)),
        "p_kfsc_better_than_raw": float((gain_raw > 0).mean()),
        "p_kfsc_better_than_offsc": float((gain_off > 0).mean()),
        "p_kfsc_worse_than_offsc_by_1cm": float((gain_off < -1).mean()),
        "spearman_gain_vs_offsc": {k: round(float(stats.spearmanr(L[f"th_{k}"], gain_off)[0]), 3)
                                   for k in E.LHS_KEYS},
        "spearman_gain_vs_raw": {k: round(float(stats.spearmanr(L[f"th_{k}"], gain_raw)[0]), 3)
                                 for k in E.LHS_KEYS},
        "spearman_upd": {k: round(float(stats.spearmanr(L[f"th_{k}"], L["upd"])[0]), 3) for k in E.LHS_KEYS},
    }
    # 揺れと線のずれの 2 次元の地図
    wb = L["th_wobble"]; al = L["th_align"]
    be = np.linspace(0, 1.5, 11); ba = np.linspace(0, 2.0, 11)
    grid = np.full((10, 10), np.nan); grid_raw = np.full((10, 10), np.nan)
    for i in range(10):
        for j in range(10):
            s = (wb >= be[i]) & (wb < be[i + 1]) & (al >= ba[j]) & (al < ba[j + 1])
            if s.sum() > 10:
                grid[j, i] = (gain_off[s] > 0.1).mean()
                grid_raw[j, i] = (gain_raw[s] > 0).mean()
    S["lhs_grid"] = {"wobble_edges": be.tolist(), "align_edges": ba.tolist(),
                     "p_better_offsc": np.round(grid, 3).tolist(), "p_better_raw": np.round(grid_raw, 3).tolist()}
    # 「保証される範囲」：揺れ・線のずれ・倍率の誤差の上限ごとに，KF がジャイロ補正以上になる割合
    cond = (wb <= 0.3) & (al <= 0.5)
    S["lhs_region"] = {"wobble<=0.3&align<=0.5": {"n": int(cond.sum()),
                                                  "p_ge_offsc": float((gain_off[cond] > -0.2).mean()),
                                                  "p_better_raw": float((gain_raw[cond] > 0).mean())},
                       "else": {"n": int((~cond).sum()),
                                "p_ge_offsc": float((gain_off[~cond] > -0.2).mean()),
                                "p_better_raw": float((gain_raw[~cond] > 0).mean())}}

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, g, t in ((axs[0], grid_raw, "KF（倍率補正あり）が生データより小さい割合"),
                     (axs[1], grid, "KF がジャイロ補正より 0.1 cm 以上小さい割合（赤＝差なし．KF が更新されない）")):
        im = ax.imshow(g, origin="lower", extent=(0, 1.5, 0, 2.0), aspect="auto", vmin=0, vmax=1, cmap="RdYlGn")
        ax.set_xlabel("ライントレースの揺れ [°]"); ax.set_ylabel("線と地図の向きのずれ [°]")
        ax.set_title(t, fontsize=10)
        ax.scatter([M.GAP_PARAMS["wobble"][0]], [M.GAP_PARAMS["align"][0]], marker="D", color="k", label="sim")
        ax.scatter([base["wobble"]], [base["align"]], marker="*", s=150, color="gold", edgecolor="k",
                   label="実機に合う値")
        ax.legend(fontsize=8, loc="upper right")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"広い範囲（{len(gain_raw):,} 通り × 50 本）での KF の効き方", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図6_KFが効く範囲.png")); fig.savefig(os.path.join(fd, "図6_KFが効く範囲.svg"))
    plt.close(fig)

    # ------------------------------------------------------------- xunit
    X = json.load(open(os.path.join(rd, "xunit.json")))
    S["xunit"] = X
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    sc = 100 * np.array(X["scales"])
    for key, ls, lab in (("active", "-", f"KF が働く（揺れ {X['wobble_active']}°）"),
                         ("inactive", "--", f"KF がほぼ働かない（揺れ {X['wobble_inactive']:.2f}°）")):
        for m in ("off_sc", "kf_sc", "kf"):
            if key == "inactive" and m == "kf":
                continue
            ax.plot(sc, X[key][m], ls=ls, color=COLOR[m], label=f"{LABEL[m]}：{lab}")
    ax.axvline(100 * X["s_cal"], color="gold", lw=2, alpha=0.7, label=f"機体 1 で求めた倍率 {100*X['s_cal']:.1f}%")
    ax.set_xlabel("使い回した先の機体の本当の倍率の誤差 [%]"); ax.set_ylabel("停止位置のズレの期待値 [cm]")
    ax.set_title("倍率の補正値を別の機体に使い回したとき（各点 4000 本）", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fd, "図7_補正値を別の機体に使い回す.png")); fig.savefig(os.path.join(fd, "図7_補正値を別の機体に使い回す.svg"))
    plt.close(fig)

    json.dump(S, open(os.path.join(rd, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(S, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

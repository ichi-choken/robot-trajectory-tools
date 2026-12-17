"""KF の sim→実機 適用の保証度・再現性を調べるモンテカルロ・シミュレータ．

ライントレースでスタートから LAP 直後の灰色の丸まで走る間の
「オドメトリ推定位置」と「真の位置」のズレを，向きの推定方法ごとに比べる．

向きの推定方法（第28回・第28回(2)の手法に合わせた）
- raw    : ジャイロを積分しただけ
- off    : 走り出す前に止まって測ったオフセットを引く
- off_sc : off ＋ ジャイロの倍率（スケール）補正
- kf     : 観測を「線の向き（一番近い 90° の倍数）」にした KF（倍率補正なし）
- kf_sc  : kf ＋ ジャイロの倍率補正

真の走行はコース上の線（＋ライントレースの揺れ）に沿うので，
推定値が走行そのものを変えることはない（走行後ログへの適用と同じ）．

全パラメータは「レーン」ごとの配列で持ち，numpy でまとめて計算する．
"""

from __future__ import annotations

import numpy as np

DEG = np.pi / 180.0
METHODS = ("raw", "off", "off_sc", "kf", "kf_sc")

# ---------------------------------------------------------------------------
# コース（代わりの形．実際の L コースの寸法ではない）
# ---------------------------------------------------------------------------
STRAIGHTS_M = (1.4, 1.0, 1.2, 0.6)  # 直線の長さ [m]
TURNS_DEG = (90.0, -90.0, 90.0)  # 直線の間の曲がり [deg]（左が +）
TURN_RADIUS_M = 0.30
SPEED_MPS = 0.20
DT = 0.01  # ジャイロのサンプル間隔 [s]
T_PRE = 3.0  # 走り出す前に止まってオフセットを測る時間 [s]


def build_profile():
    """名目の角速度・速度の時系列と，各曲がりの区間（ステップ番号）を返す．"""
    omega, speed, turn_windows, straight_id = [], [], [], []
    n_pre = int(round(T_PRE / DT))
    omega += [0.0] * n_pre
    speed += [0.0] * n_pre
    straight_id += [-1] * n_pre
    for i, length in enumerate(STRAIGHTS_M):
        n = int(round(length / SPEED_MPS / DT))
        omega += [0.0] * n
        speed += [SPEED_MPS] * n
        straight_id += [i] * n
        if i < len(TURNS_DEG):
            ang = TURNS_DEG[i] * DEG
            arc = abs(ang) * TURN_RADIUS_M
            n_t = int(round(arc / SPEED_MPS / DT))
            w = ang / (n_t * DT)
            start = len(omega)
            omega += [w] * n_t
            speed += [SPEED_MPS] * n_t
            straight_id += [-2] * n_t
            turn_windows.append((start, start + n_t, ang))
    return (np.asarray(omega), np.asarray(speed), turn_windows,
            np.asarray(straight_id), n_pre)


OMEGA_NOM, SPEED_NOM, TURN_WINDOWS, STRAIGHT_ID, N_PRE = build_profile()
N_STEPS = len(OMEGA_NOM)
ROUTE_LEN_M = float(SPEED_NOM.sum() * DT)

# ---------------------------------------------------------------------------
# sim と実機の差を表すパラメータ（名目値）
# 出典：Notion 第26〜28回(2)．不明なものは仮の値（「仮」と書いた）．
# ---------------------------------------------------------------------------
GAP_PARAMS = {
    #  名前            : (sim の値, 実機らしい値, 単位, 説明)
    "b0":        (0.0216, 0.067, "deg/s", "ジャイロのオフセット（第28回：sim 0.0216，実機の停止時 0.067）"),
    "b0_sd":     (0.0,    0.02,  "deg/s", "オフセットの走行ごとのばらつき（仮）"),
    "drift":     (0.0,    0.02,  "deg/s", "走行中のオフセットの変化（走行の終わりまでの直線的な変化．仮）"),
    "noise":     (0.0015, 0.07,  "deg/s", "ジャイロの白色雑音（sim √R=2.7e-5 rad/s，実機 止まった直後 1.1〜1.4e-3 rad/s）"),
    "scale":     (0.0,    0.018, "-",     "ジャイロの倍率の誤差（第28回(2)：機体1 は約 1.8% 大きく読む）"),
    "scale_sd":  (0.0,    0.002, "-",     "倍率の走行ごとのばらつき（仮）"),
    "wobble":    (0.10,   0.15,  "deg",   "ライントレースの向きの揺れの振幅（仮）"),
    "align":     (0.0,    0.3,   "deg",   "線の向きと地図の縦横のずれ（布のヨレなど．直線ごと．仮）"),
    "slip":      (0.0,    0.02,  "-",     "曲がる間の車輪の滑り（距離の目減り．仮）"),
    "wheel":     (0.0,    0.01,  "-",     "車輪の半径の誤差（距離の倍率．仮）"),
    "turn_err":  (0.0,    0.0,   "deg",   "曲がるたびにジャイロが不規則に読み違える量（傾きの変換・振動など．H1 だけで使う．仮）"),
}
GAP_ORDER = tuple(GAP_PARAMS)


def nominal(kind: str) -> dict:
    idx = 0 if kind == "sim" else 1
    return {k: v[idx] for k, v in GAP_PARAMS.items()}


# KF の設計値（sim で決めて，実機でもそのまま使う＝ここは変えない）
KF_OBS_SIGMA = 1.0 * DEG  # 線の向きの観測ノイズ
KF_Q_THETA = (0.05 * DEG) ** 2  # 向きのプロセスノイズ [rad^2/s]
KF_Q_B = (2e-5) ** 2  # オフセットの変わりやすさ [(rad/s)^2/s]
KF_P_B0 = (0.006 * DEG) ** 2  # オフセットの初期の不確かさ
KF_UPDATE_EVERY = int(round(1.0 / DT))  # 1 秒に 1 回
KF_STRAIGHT_RANGE = 0.4 * DEG  # 直前 1 秒の向きの幅がこれ未満なら直線とみなす


def _lane_params(p: dict, n: int) -> dict:
    """スカラーまたは配列のパラメータを長さ n の配列にそろえる．"""
    out = {}
    for k in GAP_ORDER:
        v = np.asarray(p.get(k, GAP_PARAMS[k][0]), dtype=float)
        out[k] = np.broadcast_to(v, (n,)).copy() if v.ndim == 0 else v.astype(float)
    return out


def simulate(params: dict, n: int, seed: int, s_hat=None, return_traj: bool = False):
    """n 本（レーン）をまとめて走らせる．

    params : GAP_PARAMS のキーごとにスカラーか長さ n の配列
    s_hat  : 倍率補正に使う推定値（長さ n）．None なら 0（補正なし）
    戻り値 : dict（各手法の終端誤差・RMS 誤差 [m]，倍率の推定値 s_run など）
    """
    rng = np.random.default_rng(seed)
    P = _lane_params(params, n)
    s_hat = np.zeros(n) if s_hat is None else np.broadcast_to(np.asarray(s_hat, float), (n,)).copy()

    # 走行ごとの真の値
    b0 = (P["b0"] + P["b0_sd"] * rng.standard_normal(n)) * DEG
    drift = P["drift"] * DEG * rng.choice([-1.0, 1.0], size=n)
    scale = P["scale"] + P["scale_sd"] * rng.standard_normal(n)
    noise = P["noise"] * DEG
    wob_amp = P["wobble"] * DEG
    wob_f = rng.uniform(0.6, 1.2, size=n)
    wob_ph = rng.uniform(0, 2 * np.pi, size=n)
    n_str = len(STRAIGHTS_M)
    align = P["align"][:, None] * DEG * rng.standard_normal((n, n_str))
    slip = P["slip"]
    wheel = P["wheel"] * rng.choice([-1.0, 1.0], size=n)
    # 曲がりごとの読み違い（その曲がりの間に一様に乗せる）
    turn_err = (P["turn_err"][:, None] * DEG
                * rng.standard_normal((n, len(TURN_WINDOWS))))
    turn_of_step = np.full(N_STEPS, -1, dtype=int)
    for i, (s0, s1, _a) in enumerate(TURN_WINDOWS):
        turn_of_step[s0:s1] = i
    turn_len = np.array([(s1 - s0) * DT for (s0, s1, _a) in TURN_WINDOWS])

    t_move_total = (N_STEPS - N_PRE) * DT

    # 真の向き：名目の向き＋直線ごとのずれ＋揺れ
    theta_nom = np.concatenate([[0.0], np.cumsum(OMEGA_NOM[:-1] * DT)])

    # 状態
    x_true = np.zeros(n); y_true = np.zeros(n)
    est = {m: dict(th=np.zeros(n), x=np.zeros(n), y=np.zeros(n), se=np.zeros(n)) for m in METHODS}
    th_prev_true = np.zeros(n)
    gyro_pre_sum = np.zeros(n)
    b_stat = np.zeros(n)

    # KF の状態（kf と kf_sc の 2 つ）
    kf = {m: dict(th=np.zeros(n), b=np.zeros(n), p11=np.zeros(n), p12=np.zeros(n), p22=np.zeros(n),
                  buf=np.zeros((KF_UPDATE_EVERY, n)), n_upd=np.zeros(n)) for m in ("kf", "kf_sc")}

    # 倍率の推定（曲がりの前後の向きの差から）
    win = int(round(0.5 / DT))
    th_off_hist_marks = {}
    for (s0, s1, _ang) in TURN_WINDOWS:
        th_off_hist_marks[(s0 - 2 * win, s0 - win)] = None
        th_off_hist_marks[(s1 + win, s1 + 2 * win)] = None
    mark_acc = {k: np.zeros(n) for k in th_off_hist_marks}

    traj = [] if return_traj else None
    th_true_prev = np.zeros(n)

    for k in range(N_STEPS):
        t_move = max(0.0, (k - N_PRE) * DT)
        moving = k >= N_PRE
        sid = STRAIGHT_ID[k]

        # 真の向き
        wob = (wob_amp * (1.0 - np.exp(-t_move / 0.5))
               * np.sin(2 * np.pi * wob_f * t_move + wob_ph)) if moving else 0.0
        if sid >= 0:
            al = align[:, sid]
        else:
            # 曲がり中は前後の直線のずれを線形に補間しないで，前の直線の値を使う
            al = align[:, _prev_straight(k)]
        th_true = theta_nom[k] + al + wob if moving else np.zeros(n)
        # 真の角速度（このステップで向きが変わる量 / DT）
        omega_true = (th_true - th_true_prev) / DT if k > 0 else np.zeros(n)
        th_true_prev = th_true

        # 真の位置
        v = SPEED_NOM[k]
        d_true = v * DT
        x_true += d_true * np.cos(th_true)
        y_true += d_true * np.sin(th_true)

        # センサ
        b_t = b0 + drift * (t_move / t_move_total)
        gyro = (1.0 + scale) * omega_true + b_t + noise * rng.standard_normal(n)
        ti = turn_of_step[k]
        if ti >= 0:
            gyro = gyro + turn_err[:, ti] / turn_len[ti]
        in_turn = sid == -2
        d_meas = d_true * (1.0 + wheel) * (1.0 - (slip if in_turn else 0.0))

        if not moving:
            gyro_pre_sum += gyro
            if k == N_PRE - 1:
                b_stat = gyro_pre_sum / N_PRE
                for m in ("kf", "kf_sc"):
                    kf[m]["b"] = b_stat.copy()
                    kf[m]["p22"] = np.full(n, KF_P_B0)
            continue

        # 向きの推定
        th_new = {
            "raw": est["raw"]["th"] + gyro * DT,
            "off": est["off"]["th"] + (gyro - b_stat) * DT,
            "off_sc": est["off_sc"]["th"] + (gyro / (1.0 + s_hat) - b_stat) * DT,
        }
        for m, sc in (("kf", np.zeros(n)), ("kf_sc", s_hat)):
            f = kf[m]
            f["th"] = f["th"] + (gyro / (1.0 + sc) - f["b"]) * DT
            # P = F P F' + Q, F = [[1,-dt],[0,1]]
            p11 = f["p11"] - 2 * DT * f["p12"] + DT * DT * f["p22"] + KF_Q_THETA * DT
            p12 = f["p12"] - DT * f["p22"]
            p22 = f["p22"] + KF_Q_B * DT
            f["p11"], f["p12"], f["p22"] = p11, p12, p22
            step_in = k - N_PRE
            f["buf"][step_in % KF_UPDATE_EVERY] = f["th"]
            if step_in > 0 and step_in % KF_UPDATE_EVERY == 0:
                rng_th = f["buf"].max(axis=0) - f["buf"].min(axis=0)
                ok = rng_th < KF_STRAIGHT_RANGE
                if ok.any():
                    z = np.round(f["th"] / (np.pi / 2)) * (np.pi / 2)
                    yv = z - f["th"]
                    S = f["p11"] + KF_OBS_SIGMA ** 2
                    k1 = f["p11"] / S
                    k2 = f["p12"] / S
                    okf = ok.astype(float)
                    f["th"] = f["th"] + okf * k1 * yv
                    f["b"] = f["b"] + okf * k2 * yv
                    n11 = f["p11"] - okf * k1 * f["p11"]
                    n12 = f["p12"] - okf * k1 * f["p12"]
                    n22 = f["p22"] - okf * k2 * f["p12"]
                    f["p11"], f["p12"], f["p22"] = n11, n12, n22
                    f["n_upd"] += okf
            th_new[m] = f["th"]

        for m in METHODS:
            e = est[m]
            th_mid = 0.5 * (e["th"] + th_new[m])
            e["x"] = e["x"] + d_meas * np.cos(th_mid)
            e["y"] = e["y"] + d_meas * np.sin(th_mid)
            e["th"] = th_new[m]
            err2 = (e["x"] - x_true) ** 2 + (e["y"] - y_true) ** 2
            e["se"] += err2

        for (a, b_) in mark_acc:
            if a <= k < b_:
                mark_acc[(a, b_)] += est["off"]["th"]

        if return_traj:
            traj.append((x_true.copy(), y_true.copy(),
                         {m: (est[m]["x"].copy(), est[m]["y"].copy()) for m in METHODS}))

    n_move = N_STEPS - N_PRE
    out = {}
    for m in METHODS:
        e = est[m]
        out[f"dx_{m}"] = e["x"] - x_true
        out[f"dy_{m}"] = e["y"] - y_true
        out[f"end_{m}"] = np.hypot(out[f"dx_{m}"], out[f"dy_{m}"])
        out[f"rms_{m}"] = np.sqrt(e["se"] / n_move)
    # 倍率の推定（走行ごと）
    s_list = []
    for (s0, s1, ang) in TURN_WINDOWS:
        before = mark_acc[(s0 - 2 * win, s0 - win)] / win
        after = mark_acc[(s1 + win, s1 + 2 * win)] / win
        s_list.append((after - before) / ang - 1.0)
    out["s_run"] = np.mean(s_list, axis=0)
    out["kf_updates"] = kf["kf_sc"]["n_upd"]
    out["true_scale"] = scale
    if return_traj:
        out["traj"] = traj
    return out


_PREV_STRAIGHT = None


def _prev_straight(k: int) -> int:
    global _PREV_STRAIGHT
    if _PREV_STRAIGHT is None:
        arr = np.zeros(N_STEPS, dtype=int)
        last = 0
        for i in range(N_STEPS):
            if STRAIGHT_ID[i] >= 0:
                last = STRAIGHT_ID[i]
            arr[i] = last
        _PREV_STRAIGHT = arr
    return int(_PREV_STRAIGHT[k])


def calibrate_and_test(params: dict, n_cal: int, n_test: int, seed: int, in_sample: bool = False):
    """倍率を n_cal 本から求め，n_test 本で評価する（params はスカラーのみ）．

    in_sample=True のときは，倍率を求めた同じ走行で評価する（第28回(2) の実機と同じやり方）．
    """
    cal = simulate(params, n_cal, seed)
    s_hat = float(np.mean(cal["s_run"]))
    if in_sample:
        res = simulate(params, n_cal, seed, s_hat=np.full(n_cal, s_hat))
    else:
        res = simulate(params, n_test, seed + 7919, s_hat=np.full(n_test, s_hat))
    res["s_hat"] = s_hat
    return res

"""Ⅱ第10回 オプション課題：スマートフォンの加速度から「誰のパンチか」を当てる．

    from common.c2punch import load_team, split_by_session, features, knn_predict, PunchTransformer, train_tf

データの置き方（phyphox の CSV をそのまま入れる）：
    assets/c2punch/<人の記号>/<計測の番号>.csv     例 assets/c2punch/A/1.csv・2.csv・3.csv
1 つの CSV ＝ 1 回の計測（続けて 15 発ほど打つ）．計測ごとにスマートフォンを置いて，持ち直す．
最後の番号の計測をテスト（評価）用，それより前を学習用にする（計測で分ける）．
"""
import csv
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import ASSETS, RESULTS

DATA = ASSETS / "c2punch"
EXAMPLE = ASSETS / "c2punch_example"
FS = 100                    # 1 秒に 100 回にそろえる
WIN = 100                   # 1 発 ＝ 打つ瞬間をはさむ 1 秒（前後 0.5 秒・100 コマ）
PRE = 50                    # 打つ瞬間より前のコマ数
PATCH = 10                  # 10 コマ（0.1 秒）を 1 語にする → 10 語
N_TOK = WIN // PATCH
THRESH = 12.0               # 打った瞬間とみなす加速度の大きさ（m/s²）
GAP = 1.0                   # 次の 1 発まで最低 1 秒あける
MIN_PEOPLE, MIN_SESSIONS, MIN_PUNCH = 3, 2, 5
AXES = ["x", "y", "z"]


# ---------------------------------------------------------------- 読み込み
def _find_cols(header):
    """phyphox の見出し（例 "Linear Acceleration x (m/s^2)"）から，時間と x・y・z の列を探す．"""
    low = [h.lower() for h in header]
    t = next((i for i, h in enumerate(low) if h.startswith("time")), None)
    ax = [next((i for i, h in enumerate(low) if "accel" in h and f" {a} " in f" {h.replace('(', ' ')} "), None) for a in AXES]
    if t is None or None in ax or len({t, *ax}) != 4:
        raise ValueError(f"時間と加速度 x・y・z の列が見つからない．見出し：{header}．phyphox の「加速度（重力なし）」を CSV で書き出す")
    linear = "linear" in low[ax[0]] or "without" in low[ax[0]]
    return t, ax, linear


def _read_text(path: Path) -> str:
    """CSV はそのまま，phyphox が書き出した ZIP は中の CSV（meta/ 以外）を読む．"""
    if path.suffix.lower() != ".zip":
        return path.read_text(encoding="utf-8-sig")
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("meta/")]
        if len(names) != 1:
            raise ValueError(f"{path.name}：中の CSV が 1 つに決まらない（{names}）")
        return z.read(names[0]).decode("utf-8-sig")


def read_csv(path) -> tuple:
    """phyphox の CSV（または書き出した ZIP）を読み，(時間 秒, 加速度 (コマ数, 3) m/s²) を 1 秒 100 コマにそろえて返す．"""
    path = Path(path)
    lines = _read_text(path).splitlines()
    delim = max(["\t", ";", ","], key=lines[0].count)       # 数を含まない見出しの行で区切りを決める
    num = (lambda v: float(v.replace(",", "."))) if delim != "," else float   # 区切りがカンマ以外なら小数カンマもありうる
    rows = list(csv.reader(lines, delimiter=delim))
    if len(rows) < FS:
        raise ValueError(f"{path.name}：行が少なすぎる（{len(rows)} 行）．計測が 1 秒以上あるか確かめる")
    t_i, ax_i, linear = _find_cols(rows[0])
    try:
        vals = np.array([[num(r[t_i])] + [num(r[i]) for i in ax_i] for r in rows[1:] if r and r[t_i].strip()])
    except ValueError as e:
        raise ValueError(f"{path.name}：数でない値がある（{e}）") from e
    t, acc = vals[:, 0], vals[:, 1:]
    if np.abs(acc).max() > 70:
        print(f"注意：{path.name} に 70 m/s² を超える値がある（センサの上限で頭打ちのおそれ．7 割の力で打つ）")
    if not linear:
        print(f"注意：{path.name} は重力ありの記録．重力を近似で除く（精度が落ちる．「加速度（重力なし）」で取り直すのがよい）")
    grid = np.arange(t[0], t[-1], 1 / FS)
    acc = np.stack([np.interp(grid, t, acc[:, k]) for k in range(3)], 1)
    if not linear:                       # 1 秒の移動平均を引いて重力を除く（端は近似）
        k = np.ones(FS) / FS
        acc = acc - np.stack([np.convolve(acc[:, j], k, mode="same") for j in range(3)], 1)
    return grid - grid[0], acc


def cut_punches(acc) -> np.ndarray:
    """加速度の大きさが THRESH を超えた山ごとに，一番大きい所を中心に 1 秒を切り出す → (発数, 100, 3)．"""
    mag = np.linalg.norm(acc, axis=1)
    out, i, last = [], 0, -10 ** 9
    while i < len(mag):
        if mag[i] > THRESH and i - last > GAP * FS:
            j = i + int(np.argmax(mag[i:i + FS // 4]))
            if j - PRE >= 0 and j - PRE + WIN <= len(mag):
                out.append(acc[j - PRE:j - PRE + WIN])
            last, i = j, j + int(GAP * FS)
            continue
        i += 1
    return np.array(out).reshape(-1, WIN, 3)


def load_team(example: bool = False):
    """チームの記録を読む．(X (発数, 100, 3), 人の番号 y, 計測の番号 s, 人の記号の一覧, 表) を返す．"""
    root = EXAMPLE if example else DATA
    if example and not root.exists():
        make_example()
    people = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    if len(people) < MIN_PEOPLE:
        raise FileNotFoundError(f"{root} に人の記号のフォルダ（A・B・C …）が {MIN_PEOPLE} つ以上要る．いまは {len(people)} つ．"
                                "自分たちの記録がまだなら example=True で例のデータを使う")
    X, y, s, rows = [], [], [], []
    for pi, p in enumerate(people):
        files = sorted([f for f in p.iterdir() if f.suffix.lower() in (".csv", ".zip")], key=lambda f: (len(f.stem), f.stem))
        if len(files) < MIN_SESSIONS:
            raise FileNotFoundError(f"{p.name}：計測（CSV）が {MIN_SESSIONS} つ以上要る．いまは {len(files)} つ")
        for si, f in enumerate(files):
            seg = cut_punches(read_csv(f)[1])
            if len(seg) < MIN_PUNCH:
                raise ValueError(f"{p.name}/{f.name}：打った瞬間が {len(seg)} 回しか見つからない（{MIN_PUNCH} 回以上）．"
                                 "強めに打つ・1 発ごとに 1 秒以上止める")
            X.append(seg); y += [pi] * len(seg); s += [si] * len(seg)
            rows.append({"人": p.name, "計測": f.name, "発数": len(seg)})
    import pandas as pd
    return np.concatenate(X).astype(np.float32), np.array(y), np.array(s), [p.name for p in people], pd.DataFrame(rows)


def split_by_session(y, s):
    """人ごとに最後の計測をテスト（評価）用，それより前を学習用にする．"""
    last = np.array([s[y == c].max() for c in y])
    ev = np.where(s == last)[0]
    return np.setdiff1d(np.arange(len(y)), ev), ev


def split_random(y, frac: float = 0.33, seed: int = 0):
    """わざと間違えた分け方：計測を無視して，発ごとにばらばらに分ける．"""
    rng = np.random.default_rng(seed)
    ev = np.sort(np.concatenate([rng.permutation(np.where(y == c)[0])[:round(frac * (y == c).sum())] for c in np.unique(y)]))
    return np.setdiff1d(np.arange(len(y)), ev), ev


# ---------------------------------------------------------------- 例のデータ（説明用に作った 3 人）
_STYLE = {   # 引きの深さ・打つ速さ（秒）・止める強さ・手首のひねり・腕の上がり・戻しの早さ（秒）
    "A": dict(wind=5, width=0.045, brake=0.9, twist=0.15, lift=4, back=0.30),
    "B": dict(wind=2, width=0.055, brake=0.7, twist=0.45, lift=2, back=0.36),
    "C": dict(wind=4, width=0.038, brake=1.05, twist=-0.15, lift=6, back=0.26),
}
JITTER, NOISE, GRIP = 0.18, 1.3, 0.45     # 1 発ごとの癖のぶれ・センサの雑音・計測ごとの持ち方（ラジアン）


def _punch(st, rng, rot, scale):
    st = {k: v + rng.normal(0, JITTER / 2) if k == "twist" else v * rng.uniform(1 - JITTER, 1 + JITTER) for k, v in st.items()}
    t = np.arange(WIN) / FS - PRE / FS
    g = lambda c, w: np.exp(-((t - c) / w) ** 2)
    w = st["width"] * rng.uniform(0.9, 1.1)
    amp = 32 * scale * rng.uniform(0.9, 1.1)
    x = (-st["wind"] * g(-0.18 + rng.normal(0, 0.02), 0.06) + amp * g(0, w)
         - amp * st["brake"] * g(1.8 * w + 0.03, w) - 3 * g(st["back"] + rng.normal(0, 0.02), 0.07))
    y = st["twist"] * amp * g(0.02, w * 1.3) - st["twist"] * 8 * g(st["back"], 0.08)
    z = st["lift"] * g(-0.05, 0.08) - 0.5 * st["lift"] * g(0.15, 0.1)
    a = np.stack([x, y, z], 1)
    c, s_ = np.cos(rot), np.sin(rot)                      # 持ち方：x 軸のまわりに少し回す
    a = a @ np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]).T
    return a + rng.normal(0, 0.8, a.shape) + rng.normal(0, NOISE, a.shape)


def make_example(n_sessions: int = 3, n_punch: int = 15, seed: int = 0) -> None:
    """例のデータ（3 人 × 3 回の計測 × 15 発）を phyphox と同じ形の CSV で assets/c2punch_example/ に書く．"""
    rng = np.random.default_rng(seed)
    for name, st in _STYLE.items():
        (EXAMPLE / name).mkdir(parents=True, exist_ok=True)
        for k in range(n_sessions):
            rot, scale = rng.normal(0, GRIP), rng.uniform(0.85, 1.15)     # 計測ごとの持ち方・調子
            parts = [rng.normal(0, 0.3, (FS, 3))]
            for _ in range(n_punch):
                parts.append(_punch(st, rng, rot, scale))
                parts.append(rng.normal(0, 0.3, (int(FS * rng.uniform(1.2, 2.0)), 3)))
            acc = np.concatenate(parts)
            t = np.arange(len(acc)) / FS
            with open(EXAMPLE / name / f"{k + 1}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["Time (s)"] + [f"Linear Acceleration {a} (m/s^2)" for a in AXES] + ["Absolute acceleration (m/s^2)"])
                for ti, row in zip(t, acc):
                    w.writerow([f"{ti:.4f}"] + [f"{v:.4f}" for v in row] + [f"{np.linalg.norm(row):.4f}"])


# ---------------------------------------------------------------- 数値＋kNN
FEAT_NAMES = [f"{a} の{k}" for a in AXES for k in ("最大", "最小", "ばらつき")] + ["大きさの最大", "強く動いた時間", "最大から最小までの時間（主な軸）"]


def features(X) -> np.ndarray:
    """1 発から数値 12 個（軸ごとの最大・最小・ばらつき，大きさの最大，強く動いた時間，
    一番大きく振れた軸での最大から最小までの時間）．持ち方で打つ向きの軸が変わっても使えるようにする．"""
    mag = np.linalg.norm(X, axis=2)
    per_axis = np.concatenate([X.max(1), X.min(1), X.std(1)], 1)[:, [0, 3, 6, 1, 4, 7, 2, 5, 8]]
    strong = (mag > mag.max(1, keepdims=True) / 2).sum(1) / FS
    main = X[np.arange(len(X)), :, np.abs(X).max(1).argmax(1)]          # 発ごとに一番大きく振れた軸
    gap = (main.argmin(1) - main.argmax(1)) / FS
    return np.column_stack([per_axis, mag.max(1), strong, gap]).astype(np.float64)


def knn_predict(F_tr, y_tr, F_ev) -> np.ndarray:
    """数値を学習用の平均と SD でそろえ，一番近い学習用の 1 発の人を答える（k＝1）．"""
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-9
    a, b = (F_tr - mu) / sd, (F_ev - mu) / sd
    d = ((b[:, None, :] - a[None, :, :]) ** 2).sum(2)
    return y_tr[d.argmin(1)]


# ---------------------------------------------------------------- 小さな Transformer
def ref_attention(q, k):
    return torch.softmax(q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5, dim=-1)


class PunchTransformer(nn.Module):
    """1 発（100 コマ × 3 軸）を 0.1 秒ずつ 10 語に切り，CLS ＋ 位置の情報を足して，Attention 1 層で人を当てる．
    attn：Attention の重みを計算する関数 attn(q, k) → A（演習1 問5 と同じ式を自分で書いて渡す）．"""

    def __init__(self, n_class, attn=ref_attention, d=32, heads=4):
        super().__init__()
        self.attn, self.h, self.d = attn, heads, d
        self.embed = nn.Linear(PATCH * 3, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, N_TOK + 1, d) * 0.1)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.head = nn.Linear(d, n_class)

    def tokens(self, x):
        b = x.shape[0]
        tok = self.embed(x.reshape(b, N_TOK, PATCH * 3))
        return torch.cat([self.cls.expand(b, -1, -1), tok], 1) + self.pos

    def forward(self, x, return_attn=False):
        h = self.tokens(x)
        b, n, _ = h.shape
        q, k, v = self.qkv(self.norm1(h)).view(b, n, 3, self.h, self.d // self.h).permute(2, 0, 3, 1, 4)
        A = self.attn(q, k)                                    # (発数, ヘッド, 11 語, 11 語)
        h = h + self.proj((A @ v).transpose(1, 2).reshape(b, n, self.d))
        h = h + self.mlp(self.norm2(h))
        out = self.head(h[:, 0])
        return (out, A) if return_attn else out


def check_attention(attn) -> None:
    """受講者が書いた attn(q, k) を確かめる．"""
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(2, 4, 11, 8, generator=g), torch.randn(2, 4, 11, 8, generator=g)
    got = attn(q, k)
    if not torch.is_tensor(got) or tuple(got.shape) != (2, 4, 11, 11):
        raise RuntimeError(f"A の形は（発数 × ヘッド × 11 語 × 11 語）．いまは {getattr(got, 'shape', type(got))}．転置は k.transpose(-2, -1)")
    if (got - ref_attention(q, k)).abs().max() > 1e-5:
        raise RuntimeError("値がちがう．演習1 問5 と同じ：softmax(q @ kᵀ / √(1 語の数の個数), dim=-1)．√ の中は q.shape[-1]")
    print("attention OK：演習1 問5 と同じ式（1 つのヘッドは 8 個の数なので √8 で割る）")


def check_cls(cls, A) -> None:
    if tuple(cls.shape) != (A.shape[0], A.shape[1], N_TOK):
        raise RuntimeError(f"cls の形は（発数 × ヘッド × {N_TOK} 語）．A[:, :, 0, 1:]（CLS の行，CLS 自身の列を除く）")
    if not torch.allclose(cls, A[:, :, 0, 1:]):
        raise RuntimeError("値がちがう．A[:, :, 0, 1:]")
    print(f"cls OK：CLS が {N_TOK} 個の時間区間（0.1 秒ずつ）をどれだけ見たか")


def _norm(X_tr, X):
    mu, sd = X_tr.mean((0, 1)), X_tr.std((0, 1)) + 1e-6
    return torch.tensor((X - mu) / sd, dtype=torch.float32)


def train_tf(attn, X_tr, y_tr, n_class, seed: int, epochs: int = 300, lr: float = 3e-3):
    """Transformer を学習して返す（全部の発をいっぺんに・Adam）．"""
    torch.manual_seed(seed)
    m = PunchTransformer(n_class, attn)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    x, y = _norm(X_tr, X_tr), torch.tensor(y_tr)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    m.eval()
    m.X_tr = X_tr
    return m


@torch.no_grad()
def predict_tf(m, X, return_attn=False):
    out, A = m(_norm(m.X_tr, X), return_attn=True)
    pred = out.argmax(1).numpy()
    return (pred, A) if return_attn else pred


def shuffle_tokens(X, order) -> np.ndarray:
    """0.1 秒ずつの区間（語）の順番を order のとおりに並べ替える．"""
    return X.reshape(len(X), N_TOK, PATCH, 3)[:, order].reshape(len(X), WIN, 3)


def hide_tokens(X, idx) -> np.ndarray:
    """idx の区間（語）を 0（静止）にする．"""
    Z = X.reshape(len(X), N_TOK, PATCH, 3).copy()
    Z[:, idx] = 0
    return Z.reshape(len(X), WIN, 3)


# ---------------------------------------------------------------- 計測を 1 つずつテストにする（交差検証）
def session_folds(s):
    """計測の番号ごとに，その番号の計測をテスト（評価）用，ほかを学習用にする（番号の数だけ通り）．"""
    return [(np.where(s != k)[0], np.where(s == k)[0]) for k in np.unique(s)]


def run_cv(attn, X, y, s, n_class, seeds=range(5)):
    """どの発も「自分の計測を学習に使っていないモデル」で 1 回ずつ予測する．
    kNN（発ごとの当たり外れ）と Transformer（シード × 発）と，通りごとのモデルを返す．"""
    F = features(X)
    knn = np.zeros(len(y), bool)
    tf = np.zeros((len(seeds), len(y)), bool)
    folds = []
    for tr, ev in session_folds(s):
        knn[ev] = knn_predict(F[tr], y[tr], F[ev]) == y[ev]
        ms = [train_tf(attn, X[tr], y[tr], n_class, sd) for sd in seeds]
        for i, m in enumerate(ms):
            tf[i, ev] = predict_tf(m, X[ev]) == y[ev]
        folds.append((ev, ms))
    return {"knn": knn, "tf": tf, "folds": folds, "y": y, "s": s}


def cv_correct(cv, Xt):
    """入れ方を変えた Xt を，それぞれの発の通りのモデルで予測した当たり外れ（シード × 発）．"""
    out = np.zeros_like(cv["tf"])
    for ev, ms in cv["folds"]:
        for i, m in enumerate(ms):
            out[i, ev] = predict_tf(m, Xt[ev]) == cv["y"][ev]
    return out


def cv_attention(cv, X):
    """どの発も自分の通りの 5 モデルで，CLS が 10 区間を見た割合（4 ヘッド・5 シードの平均）→ (発数, 10)．"""
    out = np.zeros((len(X), N_TOK))
    for ev, ms in cv["folds"]:
        out[ev] = np.mean([predict_tf(m, X[ev], return_attn=True)[1][:, :, 0, 1:].mean(1).numpy() for m in ms], 0)
    return out


def boot_sd_sessions(a, b, y, s, n: int = 2000, seed: int = 0) -> float:
    """差 a − b（ポイント）の SD．人ごとに計測を丸ごと選び直し（同じ計測の発は似ているので，かたまりで選ぶ），シードも選び直す．
    a・b は（シード × 発）か（発）の当たり外れ．同じ形なら同じシードで比べる．"""
    a2, b2 = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float))
    groups = {c: [np.where((y == c) & (s == k))[0] for k in np.unique(s[y == c])] for c in np.unique(y)}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([gs[j] for gs in groups.values() for j in rng.integers(0, len(gs), len(gs))])
        sa = rng.integers(0, len(a2))
        sb = sa if len(b2) == len(a2) else rng.integers(0, len(b2))
        vals.append((a2[sa, idx].mean() - b2[sb, idx].mean()) * 100)
    return float(np.std(vals, ddof=1))


def leak_test(attn, X, y, n_class, F, splits=range(5)):
    """わざと間違えた分け方（発ごとにばらばら）を 5 通り試し，kNN と Transformer の正解率（%）を返す．"""
    knn, tf = [], []
    for k in splits:
        tr, ev = split_random(y, seed=k)
        knn.append((knn_predict(F[tr], y[tr], F[ev]) == y[ev]).mean() * 100)
        tf.append((predict_tf(train_tf(attn, X[tr], y[tr], n_class, k), X[ev]) == y[ev]).mean() * 100)
    return np.array(knn), np.array(tf)


# ---------------------------------------------------------------- 図
TICKS = [f"{(i * PATCH - PRE) / FS:+.1f}" for i in range(N_TOK)]


def plot_punches(X, y, names, path) -> None:
    """人ごとに x・y・z の波形を重ねる（細い線＝1 発，太い線＝平均）．"""
    import matplotlib.pyplot as plt
    t = (np.arange(WIN) - PRE) / FS
    fig, ax = plt.subplots(3, len(names), figsize=(3.2 * len(names), 6), sharex=True, sharey="row", squeeze=False)
    for c, nm in enumerate(names):
        for a in range(3):
            for seg in X[y == c][:12]:
                ax[a, c].plot(t, seg[:, a], color=f"C{c}", alpha=0.25, lw=0.8)
            ax[a, c].plot(t, X[y == c][:, :, a].mean(0), color=f"C{c}", lw=2.2)
            ax[a, c].axvline(0, color="gray", lw=0.6, ls="--")
            if c == 0:
                ax[a, c].set_ylabel(f"{AXES[a]}（m/s²）")
        ax[0, c].set_title(f"{nm}（{(y == c).sum()} 発）")
        ax[2, c].set_xlabel("打つ瞬間からの時間（秒）")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.show()


def plot_attention(X, y, cls_mean, names, path) -> None:
    """人ごとに：平均の大きさの波形（線）と，CLS が各 0.1 秒を見た割合（棒）．"""
    import matplotlib.pyplot as plt
    t = (np.arange(WIN) - PRE) / FS
    fig, ax = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.2), sharey=True, squeeze=False)
    for c, nm in enumerate(names):
        a = ax[0, c]
        a.bar((np.arange(N_TOK) * PATCH - PRE + PATCH / 2) / FS, cls_mean[c] * 100, width=0.09, color="tab:orange", alpha=0.7, label="CLS の Attention（%）")
        a2 = a.twinx()
        a2.plot(t, np.linalg.norm(X[y == c], axis=2).mean(0), color=f"C{c}", lw=2, label="大きさ")
        a2.set_yticks([])
        a.set_title(nm); a.set_xlabel("打つ瞬間からの時間（秒）")
        if c == 0:
            a.set_ylabel("CLS の Attention（%）")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.show()

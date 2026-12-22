"""Ⅱ第12回 オプション課題：最適化手法を部品に分け，組み合わせて新しい手法（レシピ）を作る．

    from common.c2tune_opt import run_recipe, recipe_name, NEW_SEEDS
    res = run_recipe({"向き": "慣性", "形": "ぶれで割る", "予定": "一定", "平均": "なし", "学習率": 0.001}, f_tr, y_tr)

レシピ ＝ 向き × 形 × 予定 × 平均（3 × 4 × 3 × 2 ＝ 72 通り）と学習率．
「慣性 × ぶれで割る × 一定 × なし」は torch.optim.Adam と同じ計算（初期の重み・写真の順番も演習1 と同じ）．
5 シードをまとめて計算するので，1 レシピは 1 秒前後．
"""
import math

import numpy as np
import torch
import torch.nn as nn

from .c2transfer import split_val
from .c2tune import NEW_SEEDS, NUM_EPOCHS, SEEDS, Result

DIRECTIONS = ["勾配", "慣性", "先読み"]
SHAPES = ["そのまま", "符号", "ぶれで割る", "直交化"]
SCHEDULES = ["一定", "だんだん小さく", "温めてから下げる"]
AVERAGES = ["なし", "後半の平均"]
CHOICES = {"向き": DIRECTIONS, "形": SHAPES, "予定": SCHEDULES, "平均": AVERAGES}
LR_RANGE = (1e-5, 1.0)
ADAM = {"向き": "慣性", "形": "ぶれで割る", "予定": "一定", "平均": "なし", "学習率": 0.001}
BATCH = 16

KNOWN = {   # 向き × 形 で名前のついている手法（予定が「一定」・平均が「なし」のとき）
    ("勾配", "そのまま"): "SGD", ("慣性", "そのまま"): "Momentum_SGD",
    ("勾配", "符号"): "signSGD", ("慣性", "符号"): "Signum", ("先読み", "符号"): "Lion",
    ("勾配", "ぶれで割る"): "RMSProp", ("慣性", "ぶれで割る"): "Adam", ("慣性", "直交化"): "Muon",
}


def check_recipe(recipe):
    """レシピの部品の名前と学習率を確かめ，新しい辞書で返す．"""
    for part, options in CHOICES.items():
        if recipe.get(part) not in options:
            raise RuntimeError(f"「{part}」は {options} のどれか（いまは {recipe.get(part)!r}）")
    lr = recipe.get("学習率")
    if not isinstance(lr, float) or not LR_RANGE[0] <= lr <= LR_RANGE[1]:
        raise RuntimeError(f"「学習率」は {LR_RANGE[0]}〜{LR_RANGE[1]} の小数（いまは {lr!r}）")
    return {k: recipe[k] for k in (*CHOICES, "学習率")}


def recipe_name(recipe):
    """名前のついている組み合わせならその名前，なければ「名前なし」．予定・平均を足したものは後ろに書く．"""
    base = KNOWN.get((recipe["向き"], recipe["形"]), "名前なし")
    extra = [x for x, plain in ((recipe["予定"], "一定"), (recipe["平均"], "なし")) if x != plain]
    return "＋".join([base, *extra])


def recipe_text(recipe):
    return "・".join(recipe[k] for k in CHOICES) + f"・{recipe['学習率']:.2g}"


# ---------------------------------------------------------------- 部品
def orthogonalize(d):
    """行列の「強い向き」だけが目立たないように，どの向きも同じ強さにそろえる（Muon の部品）．"""
    lead = d.shape[:-2]
    flat = d.reshape(-1, *d.shape[-2:])
    val, vec = torch.linalg.eigh(flat @ flat.transpose(-1, -2))
    keep = val > val.amax(-1, keepdim=True).clamp_min(1e-30) * 1e-6      # 強さ 0 の向きは使わない
    inv = torch.where(keep, val.clamp_min(1e-30).rsqrt(), torch.zeros_like(val))
    out = vec @ (inv.unsqueeze(-1) * (vec.transpose(-1, -2) @ flat))
    return out.reshape(*lead, *d.shape[-2:]) * math.sqrt(d.shape[-1])


def step_direction(recipe, g, state, t):
    """勾配 g と記憶 state から，動く向き d と新しい記憶を返す．t は 1 から数えた歩数．"""
    m, v = state
    if recipe["向き"] == "勾配":
        d = g
    elif recipe["向き"] == "慣性":
        m = 0.9 * m + 0.1 * g
        d = m / (1 - 0.9 ** t)
    else:                                       # 先読み：Lion と同じ混ぜ方
        d = 0.9 * m + 0.1 * g
        m = 0.99 * m + 0.01 * g
    if recipe["形"] == "符号":
        d = torch.sign(d)
    elif recipe["形"] == "ぶれで割る":
        v = 0.999 * v + 0.001 * g * g
        d = d / ((v / (1 - 0.999 ** t)).sqrt() + 1e-8)
    elif recipe["形"] == "直交化":
        d = orthogonalize(d)
    return d, (m, v)


def lr_scale(schedule, t, total):
    """t 歩目の学習率の倍率（0〜1）．"""
    if schedule == "一定":
        return 1.0
    warm = max(1, round(total * 0.1)) if schedule == "温めてから下げる" else 0
    if t <= warm:
        return t / warm
    return 0.5 * (1 + math.cos(math.pi * (t - warm - 1) / max(1, total - warm)))


# ---------------------------------------------------------------- 学習（シードをまとめて）
def _init(seeds, dim, n_class):
    """演習1 と同じ初期の重みと，写真を選ぶ乱数．"""
    heads = []
    for s in seeds:
        torch.manual_seed(s)
        h = nn.Linear(dim, n_class)
        heads.append(torch.cat([h.weight.detach(), h.bias.detach()[:, None]], dim=1))
    return torch.stack(heads), [torch.Generator().manual_seed(s) for s in seeds]


def _train(recipe, fits, tests, seeds, epochs):
    """fits・tests はシードごとの (特徴, 正解)．当たり外れ（シード × 写真）とエポックごとの検証用の正解率・損失を返す．"""
    xs, ts, xv, tv = [], [], [], []
    for (f, y), (fv, yv) in zip(fits, tests):
        mu, sd = f.mean(0), f.std(0) + 1e-6
        one = lambda a: np.concatenate([(a - mu) / sd, np.ones((len(a), 1))], axis=1)   # noqa: E731  最後の列はバイアス
        xs.append(torch.tensor(one(f), dtype=torch.float32))
        xv.append(torch.tensor(one(fv), dtype=torch.float32))
        ts.append(torch.as_tensor(y, dtype=torch.long))
        tv.append(torch.as_tensor(yv, dtype=torch.long))
    x, t_all, x_val, t_val = map(torch.stack, (xs, ts, xv, tv))
    n_class = int(max(t_all.max(), t_val.max())) + 1
    target = nn.functional.one_hot(t_all, n_class).float()
    w, gens = _init(seeds, x.shape[2] - 1, n_class)
    state = (torch.zeros_like(w), torch.zeros_like(w))
    n, row = x.shape[1], torch.arange(len(seeds))[:, None]
    total, t = epochs * math.ceil(n / BATCH), 0
    mean, count = torch.zeros_like(w), 0
    accs, losses = [], []
    for _ in range(epochs):
        order = torch.stack([torch.randperm(n, generator=g) for g in gens])
        for idx in order.split(BATCH, dim=1):
            t += 1
            xb = x[row, idx]
            p = torch.softmax(xb @ w.transpose(1, 2), dim=-1)
            g = (p - target[row, idx]).transpose(1, 2) @ xb / idx.shape[1]        # 交差エントロピーの勾配
            d, state = step_direction(recipe, g, state, t)
            w = w - recipe["学習率"] * lr_scale(recipe["予定"], t, total) * d
            if t > total // 2:
                mean, count = mean + w, count + 1
        use = mean / count if recipe["平均"] == "後半の平均" and count else w
        logits = x_val @ use.transpose(1, 2)
        hit = logits.argmax(-1) == t_val
        accs.append(hit.float().mean(1) * 100)
        losses.append(nn.functional.cross_entropy(logits.reshape(-1, n_class), t_val.reshape(-1)).item())
    return hit.numpy().astype(float), torch.stack(accs).mean(1).numpy(), np.array(losses)


def run_recipe(recipe, f_tr, y_tr, seeds=SEEDS, epochs=NUM_EPOCHS):
    """学習用を 3/4 と検証用 1/4 に分けて（演習1 と同じ分け方），シードごとに学習する．"""
    recipe, seeds = check_recipe(recipe), list(seeds)
    parts = [split_val(y_tr, s) for s in seeds]
    hits, acc, loss = _train(recipe, [(f_tr[a], y_tr[a]) for a, _ in parts],
                             [(f_tr[b], y_tr[b]) for _, b in parts], seeds, epochs)
    return Result({"val_acc": acc, "val_loss": loss}, hits.mean(1) * 100, hits, 0.0)


def test_recipe(recipe, f_tr, y_tr, f_ev, y_ev, seeds=SEEDS):
    """学習用すべてで学習し，テスト（評価）用の当たり外れ（シード × 枚数）を返す．"""
    seeds = list(seeds)
    return _train(check_recipe(recipe), [(f_tr, y_tr)] * len(seeds), [(f_ev, y_ev)] * len(seeds), seeds, NUM_EPOCHS)[0]


# ---------------------------------------------------------------- 自動の探索
def search(objective, n_trials, seed, f_tr, y_tr, mlflow, exp_name, floor=0.0):
    """objective(trial) が返すレシピを Optuna で n_trials 個試し，MLflow に記録する．(表, 探すのにかかった秒) を返す．
    MLflow の画面で読みやすいように，log10_lr（学習率の桁：0.001 なら -3）と，val_acc_zoom（floor より低い値は floor とみなす）も記録する．
    「新しいシード」の値は答え合わせ用で，Optuna には渡さない（時間にも入れない）．"""
    import time

    import optuna
    import pandas as pd
    mlflow.set_experiment(exp_name)
    rows, spent = [], [0.0]

    def _objective(trial):
        t0 = time.perf_counter()
        recipe = objective(trial)
        if not isinstance(recipe, dict) or set(trial.params) != {*CHOICES, "学習率"}:
            raise RuntimeError(f"5 つの部品 {[*CHOICES, '学習率']} を，同じ名前の trial.suggest_… で選ぶ（いまは {list(trial.params)}）")
        res = run_recipe(recipe, f_tr, y_tr)
        spent[0] += time.perf_counter() - t0
        new = run_recipe(recipe, f_tr, y_tr, NEW_SEEDS).accs.mean()
        val = float(res.accs.mean())
        rows.append({**check_recipe(recipe), "検証用": val, "新しいシード": float(new)})
        with mlflow.start_run(run_name=f"{trial.number:03d}_{recipe_name(recipe)}"):
            mlflow.log_params({"direction": recipe["向き"], "shape": recipe["形"], "schedule": recipe["予定"],
                               "average": recipe["平均"], "learning_rate": recipe["学習率"],
                               "log10_lr": round(math.log10(recipe["学習率"]), 2)})
            mlflow.log_metrics({"val_acc": val, "val_acc_zoom": max(val, float(floor)), "val_loss": float(res.curves["val_loss"][-1]), "new_seed_acc": float(new)})
        if (trial.number + 1) % 25 == 0:
            print(f"  {trial.number + 1} 個まで試した：いまの一番 {max(r['検証用'] for r in rows):.1f}%", flush=True)
        return val

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(_objective, n_trials=n_trials)
    return pd.DataFrame(rows), spent[0]


def check_space(space, reason):
    """TODO 4：絞った範囲を確かめる．"""
    for part, options in CHOICES.items():
        got = list(space.get(part, []))
        if not got or any(g not in options for g in got):
            raise RuntimeError(f"TODO 4：「{part}」は {options} から 1 つ以上を選んだリスト（いまは {got}）")
    low, high = space["学習率"]
    if not LR_RANGE[0] <= low < high <= LR_RANGE[1]:
        raise RuntimeError(f"TODO 4：「学習率」は（下の端, 上の端）．{LR_RANGE[0]}〜{LR_RANGE[1]} の中で，下 < 上")
    if (low, high) == LR_RANGE and all(set(space[p]) == set(CHOICES[p]) for p in CHOICES):
        raise RuntimeError("TODO 4：1 回目と同じ範囲のまま．学習率か部品のどれかを絞る")
    if len(reason.strip()) < 20:
        raise RuntimeError("TODO 4：SPACE_REASON に，画面のどこを見て決めたかを 20 文字以上で書く")
    width = math.log10(high / low) / math.log10(LR_RANGE[1] / LR_RANGE[0]) * 100
    n = math.prod(len(set(space[p])) for p in CHOICES)
    print(f"TODO 4 OK：組み合わせ 72 → {n} 通り・学習率の幅（桁で数えて）100% → {width:.0f}%")


def search_summary(parts):
    """探索ごとの，はずれの割合と一番の値．はずれ ＝ 1 回目の一番より 3 ポイント以上低い．"""
    import pandas as pd
    best = next(iter(parts.values()))["検証用"].max()
    return pd.DataFrame([{"探索": k, "試した数": len(t), "はずれの割合（%）": (t["検証用"] <= best - 3).mean() * 100,
                          "検証用の平均": t["検証用"].mean(), "一番（検証用）": t["検証用"].max()} for k, t in parts.items()]).round(1)


def cost_table(battle, sec, n_found, lora_sec=5.0, n_seeds=5):
    """選手ごとの，試すのにかけた時間とテスト（評価）用の正解率．sec は n_found 個を探した秒．"""
    import pandas as pd
    base = battle["テスト（評価）用"].iloc[0]
    return pd.DataFrame([{"選手": r["選手"], "試した数": r["試した数"], "学習の回数": r["試した数"] * n_seeds,
                          "今日の時間（秒）": round(sec / n_found * r["試した数"], 1),
                          "LoRA なら（分）": round(r["試した数"] * n_seeds * lora_sec / 60, 1),
                          "テスト（評価）用": r["テスト（評価）用"], "初期設定との差": round(r["テスト（評価）用"] - base, 1)}
                         for _, r in battle.iterrows()])


# ---------------------------------------------------------------- 谷を下る道すじ（2 つの重みだけの小さな問題）
VALLEY = (1.0, 20.0)          # 横はゆるい坂・縦は急な坂
START = (-4.0, 1.2)


def valley_loss(w):
    return 0.5 * (VALLEY[0] * w[..., 0] ** 2 + VALLEY[1] * w[..., 1] ** 2)


def valley_path(step, lr, n=40):
    """step(w, m, g, lr) → (新しい w, 新しい m) を n 歩くり返した道すじ．"""
    w, m = torch.tensor([START]), torch.zeros(1, 2)
    out = [w[0]]
    for _ in range(n):
        w, m = step(w, m, w * torch.tensor(VALLEY), lr)
        out.append(w[0])
    return torch.stack(out).numpy()


def recipe_path(recipe, n=40):
    w, state = torch.tensor([START]), (torch.zeros(1, 2), torch.zeros(1, 2))
    out = [w[0]]
    for t in range(1, n + 1):
        d, state = step_direction(recipe, w * torch.tensor(VALLEY), state, t)
        w = w - recipe["学習率"] * lr_scale(recipe["予定"], t, n) * d
        out.append(w[0])
    return torch.stack(out).numpy()


def best_in_valley(recipe):
    """谷を 40 歩下ったとき，いちばん低い所に着く学習率にしたレシピ（手法どうしを公平に比べるため）．"""
    options = [{**recipe, "学習率": float(lr)} for lr in np.logspace(-2.5, 0, 26)]
    return min(options, key=lambda r: float(np.nan_to_num(valley_loss(recipe_path(r)[-1]), nan=1e9, posinf=1e9)))


def check_lion(step):
    """TODO 1：受講者の Lion の 1 歩を，3 歩ぶんの手本と比べる．"""
    torch.manual_seed(0)
    w = w0 = torch.randn(3, 5)
    m = m0 = torch.zeros(3, 5)
    for i in range(1, 4):
        g = torch.randn(3, 5)
        res = step(w, m, g, 0.1)
        if not (isinstance(res, tuple) and len(res) == 2 and all(isinstance(r, torch.Tensor) for r in res)):
            raise RuntimeError("TODO 1：新しい w と新しい m の 2 つを返す（return w, m）")
        d = 0.9 * m0 + 0.1 * g
        w0, m0 = w0 - 0.1 * torch.sign(d), 0.99 * m0 + 0.01 * g
        w, m = res
        if not torch.allclose(m, m0, atol=1e-6):
            raise RuntimeError(f"TODO 1：{i} 歩目の記憶 m が違う．③ は「前の m の 0.99 倍 ＋ g の 0.01 倍」")
        if not torch.allclose(w, w0, atol=1e-5):
            raise RuntimeError(f"TODO 1：{i} 歩目の重み w が違う．① は m を直す前の値で d を作る．② は d の符号だけを使い，w から引く")
    print("TODO 1 OK：Lion の 1 歩を自分で書けた（Google の探索プログラムが見つけた式・2023 年）")


# ---------------------------------------------------------------- 図
def plot_valley(paths, path=None):
    """paths：名前 → 道すじ．左：谷を上から見た道すじ，右：歩数と損失．"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    gx, gy = np.meshgrid(np.linspace(-4.6, 1.8, 200), np.linspace(-1.7, 1.7, 200))
    ax[0].contour(gx, gy, 0.5 * (VALLEY[0] * gx ** 2 + VALLEY[1] * gy ** 2), levels=np.logspace(-1.5, 1.6, 12), colors="lightgray", linewidths=0.8)
    for name, p in paths.items():
        ax[0].plot(p[:, 0], p[:, 1], marker="o", ms=2.5, lw=1.2, label=name)
        ax[1].plot(np.maximum(valley_loss(p), 1e-8), label=name)
    ax[0].plot(0, 0, marker="*", ms=14, color="black")
    ax[0].set(xlim=(-4.6, 1.8), ylim=(-1.7, 1.7), title="谷を上から見た道すじ（★＝谷底）")
    ax[1].set(yscale="log", xlabel="歩数", title="損失（低いほど谷底に近い）")
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=120)
    plt.show()


def plot_map(trials, best, path):
    """向き × 形 の地図：探した中で一番高い検証用の正解率と，手法の名前．"""
    import matplotlib.pyplot as plt
    top = trials.groupby(["向き", "形"])["検証用"].max()
    grid = np.array([[top.get((d, s), np.nan) for s in SHAPES] for d in DIRECTIONS])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(grid, cmap="YlGnBu", vmin=np.nanmin(grid) - 1, vmax=np.nanmax(grid) + 1, aspect="auto")
    mid = (np.nanmin(grid) + np.nanmax(grid)) / 2
    n = trials.groupby(["向き", "形"]).size()
    for i, d in enumerate(DIRECTIONS):
        for j, s in enumerate(SHAPES):
            v = grid[i, j]
            star = "★ " if (d, s) == (best["向き"], best["形"]) else ""
            text = f"{star}{KNOWN.get((d, s), '名前なし')}\n" + ("まだ試していない" if np.isnan(v) else f"{v:.1f}%（{n[(d, s)]} 回）")
            ax.text(j, i, text, ha="center", va="center", fontsize=9, color="white" if v > mid else "black")
    ax.set_xticks(range(len(SHAPES)), SHAPES)
    ax.set_yticks(range(len(DIRECTIONS)), DIRECTIONS)
    ax.set(xlabel="形", ylabel="向き", title="レシピの地図：ますごとの一番高い検証用の正解率（★＝見つけたレシピ）")
    plt.colorbar(im, ax=ax, label="%")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def plot_scatter(trials, floor, path):
    """学習率と検証用の正解率（色＝形）．floor より低い点は，下の線の上に置く．"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for shape, d in trials.groupby("形"):
        ax.scatter(d["学習率"], d["検証用"].clip(lower=floor), s=26, alpha=0.75, label=shape)
    ax.axhline(floor, color="gray", lw=0.8, ls="--")
    ax.set(xscale="log", xlim=LR_RANGE, xlabel="学習率（1 めもりで 10 倍）", ylabel="検証用の正解率（%）")
    ax.set_title(f"100 個のレシピ（{floor:.0f}% より低い点は，下の点線の上）", fontsize=10)
    ax.legend(title="形", fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def optimism_by_n(val, new, sizes=(1, 2, 5, 10, 20, 50, 100), n_rep=2000, seed=0):
    """試したレシピから n 個をでたらめに選び，検証用で一番のものを取る → 選んだときの値と新しいシードの値（どちらも平均）．"""
    val, new = np.asarray(val, dtype=float), np.asarray(new, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for n in [s for s in sizes if s <= len(val)]:
        idx = np.array([rng.choice(len(val), n, replace=False) for _ in range(n_rep)])
        pick = idx[np.arange(n_rep), val[idx].argmax(1)]
        rows.append((n, val[pick].mean(), new[pick].mean()))
    return np.array(rows)


def plot_optimism(rows, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(rows[:, 0], rows[:, 1], marker="o", color="tab:orange", label="選んだときの値（シード 0〜4）")
    ax.plot(rows[:, 0], rows[:, 2], marker="o", color="tab:blue", label="同じレシピを新しいシード 5〜9 で")
    ax.fill_between(rows[:, 0], rows[:, 2], rows[:, 1], color="tab:red", alpha=0.15, label="楽観の差")
    ax.set(xscale="log", xlabel="試したレシピの数（この中から一番を選ぶ）", ylabel="検証用の正解率（%）")
    ax.set_xticks(rows[:, 0], [f"{int(n)}" for n in rows[:, 0]])
    ax.minorticks_off()
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def discovery_card(title, recipe, table, verdicts, code, path):
    """発見カード：名前・レシピ・谷の道すじ・成績を 1 枚の絵にする（スライドに貼る）．"""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10, 5.2), facecolor="#fffdf5")
    fig.text(0.04, 0.91, f"新しい最適化手法「{title}」", fontsize=20, weight="bold")
    fig.text(0.04, 0.85, f"いちばん近い手法：{recipe_name(recipe)}", fontsize=11, color="dimgray")
    for i, k in enumerate([*CHOICES, "学習率"]):
        v = recipe[k] if k != "学習率" else f"{recipe[k]:.2g}"
        fig.text(0.05, 0.75 - i * 0.075, k, fontsize=12, color="tab:blue", weight="bold")
        fig.text(0.14, 0.75 - i * 0.075, v, fontsize=12)
    ax = fig.add_axes((0.42, 0.42, 0.54, 0.42))
    for name, r, c in ((title, best_in_valley(recipe), "tab:red"), ("Adam", best_in_valley(ADAM), "gray")):
        p = recipe_path(r)
        ax.plot(p[:, 0], p[:, 1], marker="o", ms=2.5, lw=1.2, color=c, label=name)
    ax.plot(0, 0, marker="*", ms=14, color="black")
    ax.set(xlim=(-4.6, 1.8), ylim=(-1.7, 1.7), xticks=[], yticks=[])
    ax.set_title("小さな谷での 40 歩（学習率はそれぞれにちょうどよい値・★＝谷底）", fontsize=10)
    ax.legend(fontsize=9)
    ax2 = fig.add_axes((0.04, 0.14, 0.92, 0.22))
    ax2.axis("off")
    cells = [[f"{v:.1f}" if isinstance(v, float) else str(v) for v in row] for row in table.to_numpy()]
    tb = ax2.table(cellText=cells, colLabels=list(table.columns), loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.auto_set_column_width(range(len(table.columns)))
    tb.scale(1, 1.35)
    for i, v in enumerate(verdicts):
        fig.text(0.04, 0.075 - i * 0.045, f"テスト（評価）用の判定：{v}", fontsize=10.5, weight="bold")
    fig.text(0.96, 0.93, f"確認コード {code}", fontsize=10, color="dimgray", ha="right")
    plt.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.show()

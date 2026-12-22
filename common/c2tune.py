"""Ⅱ第12回：ハイパーパラメータ（最適化手法・バッチサイズ・学習率）を自分で選んで比べ，MLflow に記録する．

    from common.c2tune import DEFAULT, load_features, train_seeds, runs_table
    f_tr, f_ev, y_tr, y_ev, classes = load_features(device)
    res = train_seeds({"optimizer": "Adam", "batch_size": 16, "learning_rate": 0.001}, f_tr, y_tr, make_optimizer)

本体（DINOv2）は凍結し，最後の線形層だけを学習する（第9回と同じ形．エポック数だけ 100 → 10．教科書第11章に合わせた）．
写真を本体に通すのは 1 回だけ．
学習は CPU で行う（線形層 1 枚なら 1 回 1 秒未満）．教科書第11章の形（set_experiment・start_run・log_param・log_metric）で記録する．
教科書との違い：記録先は sqlite:///…/mlflow.db（MLflow 3 はフォルダ mlruns への記録をエラーで止める）．
"""
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from . import RESULTS
from .c2transfer import split_val

DB = RESULTS / "c2_d12_mlflow.db"
TRACKING = f"sqlite:///{DB}"
UI = "mlflow ui --backend-store-uri sqlite:///results/c2_d12_mlflow.db"   # AI_TD の一番上のフォルダで実行
FEATS = RESULTS / "c2_d12_feats.npz"
HITS = RESULTS / "c2_d12_val.npz"
EXP_TEST = "第12回_テスト（評価）用"
MODEL_NAME = "AITD2_第12回"

NUM_EPOCHS = 10      # 教科書第11章と同じ
LONG_EPOCHS = 100    # 第9回と同じ．演習1 の (6) で，10 エポックで足りているかを確かめる
DEFAULT = {"optimizer": "Adam", "batch_size": 16, "learning_rate": 0.001}   # 初期設定（第9回と同じ．エポック数だけ違う）
OPTIMIZERS = ["Adam", "SGD", "Momentum_SGD", "RMSProp", "Adagrad", "AdamW"]
SETTINGS = {"optimizer": "最適化手法", "batch_size": "バッチサイズ", "learning_rate": "学習率"}
SEEDS = range(5)
NEW_SEEDS = range(5, 10)     # 選んだ後に回し直すシード（選ぶのに使っていない検証用の分け方）


def _ok(n, msg):
    print(f"問{n} OK：{msg}")


def check_filled(n, value):
    if value is None or (isinstance(value, str) and not value.strip()):
        raise RuntimeError(f"問{n} がまだ書かれていません．問{n} のセルを書いて実行してから進む")


# ---------------------------------------------------------------- 写真の特徴
def load_features(device):
    """写真を DINOv2 に 1 回だけ通して特徴を results/ に保存する（2 回目からは読むだけ）．
    (学習用の特徴, テスト（評価）用の特徴, 学習用の正解, テスト（評価）用の正解, クラス名) を返す．"""
    from .c2data import load_split
    from .c2transfer import features
    tr, classes = load_split("train")
    ev, _ = load_split("eval")
    y_tr = np.array([c for _, c in tr])
    y_ev = np.array([c for _, c in ev])
    names = np.array([str(p) for p, _ in tr + ev])
    if FEATS.exists():
        z = np.load(FEATS)
        if np.array_equal(z["names"], names):
            return z["tr"], z["ev"], y_tr, y_ev, classes
    print("DINOv2 に写真を通している（1 回だけ・1 分ほど）…", flush=True)
    f_tr = features("DINOv2", [p for p, _ in tr], device)
    f_ev = features("DINOv2", [p for p, _ in ev], device)
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez(FEATS, tr=f_tr, ev=f_ev, names=names)
    return f_tr, f_ev, y_tr, y_ev, classes


# ---------------------------------------------------------------- 問1：最適化手法
def check_q1(make_optimizer):
    """受講者が書いた make_optimizer を確かめる．"""
    want = {"Adam": (torch.optim.Adam, 0), "SGD": (torch.optim.SGD, 0), "Momentum_SGD": (torch.optim.SGD, 0.9),
            "RMSProp": (torch.optim.RMSprop, None), "Adagrad": (torch.optim.Adagrad, None), "AdamW": (torch.optim.AdamW, None)}
    for name, (cls, momentum) in want.items():
        opt = make_optimizer(name, nn.Linear(2, 2).parameters(), 0.01)
        if type(opt) is not cls:
            raise RuntimeError(f"問1：'{name}' のときは torch.optim.{cls.__name__} を返す（いまは {type(opt).__name__}）")
        g = opt.param_groups[0]
        if g["lr"] != 0.01:
            raise RuntimeError(f"問1：'{name}' の学習率は引数の lr をそのまま渡す（いまは {g['lr']}）")
        if momentum is not None and g.get("momentum", 0) != momentum:
            raise RuntimeError(f"問1：'{name}' の momentum は {momentum}（いまは {g.get('momentum', 0)}）")
    try:
        make_optimizer("Nadam", nn.Linear(2, 2).parameters(), 0.01)
    except ValueError:
        pass
    else:
        raise RuntimeError("問1：一覧にない名前のときは raise ValueError(...) で止める（最後の else）")
    _ok(1, f"{len(want)} 種類の最適化手法を名前で切り替えられる")


# ---------------------------------------------------------------- 問2：比べる設定と値
def check_setting(setting, values, base=None):
    """比べる設定と値を確かめ，基準の値（初期設定）が入っていなければ足した一覧を返す．"""
    base = dict(DEFAULT if base is None else base)
    if setting not in SETTINGS:
        raise RuntimeError(f"SETTING は {list(SETTINGS)} のどれか（いまは {setting!r}）")
    vals = list(values)
    if not 3 <= len(vals) <= 6 or len(set(map(str, vals))) != len(vals):
        raise RuntimeError(f"VALUES は違う値を 3〜6 個（いまは {vals}）")
    for v in vals:
        if setting == "optimizer" and v not in OPTIMIZERS:
            raise RuntimeError(f"最適化手法は {OPTIMIZERS} から選ぶ（{v!r} は使えない）")
        if setting == "batch_size" and not (isinstance(v, int) and 1 <= v <= 64):
            raise RuntimeError(f"バッチサイズは 1〜64 の整数（{v!r} は使えない）")
        if setting == "learning_rate" and not (isinstance(v, float) and 0 < v <= 10):
            raise RuntimeError(f"学習率は 0 より大きい小数（例 0.001．{v!r} は使えない）")
    if base[setting] not in vals:
        vals = [base[setting], *vals]
        print(f"比べる相手として，基準の値 {base[setting]} を先頭に足した")
    print(f"比べる設定：{SETTINGS[setting]}（{setting}）＝ {vals}｜ほかは {({k: v for k, v in base.items() if k != setting})}")
    return vals


# ---------------------------------------------------------------- 学習
@dataclass(frozen=True)
class SeedResult:
    curves: dict          # 名前 → (エポック数,) の値．train_loss・train_acc・val_loss・val_acc（正解率は %）
    correct: np.ndarray   # 最後のエポックの写真ごとの当たり外れ
    sec: float


def train_one(cfg, make_optimizer, f_fit, y_fit, f_test, y_test, seed, epochs=NUM_EPOCHS, keep=False):
    """最後の線形層を cfg の設定で 1 回学習する．エポックごとに学習用・検証用の損失と正解率を測る．"""
    t0 = time.perf_counter()
    mu, sd = f_fit.mean(0), f_fit.std(0) + 1e-6
    x_fit = torch.tensor((f_fit - mu) / sd, dtype=torch.float32)
    x_test = torch.tensor((f_test - mu) / sd, dtype=torch.float32)
    t_fit, t_test = torch.as_tensor(y_fit, dtype=torch.long), torch.as_tensor(y_test, dtype=torch.long)
    torch.manual_seed(seed)
    head = nn.Linear(x_fit.shape[1], int(max(t_fit.max(), t_test.max())) + 1)
    optimizer = make_optimizer(cfg["optimizer"], head.parameters(), cfg["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    curves = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    for _ in range(epochs):
        head.train()
        loss_sum, hit = 0.0, 0
        for idx in torch.randperm(len(t_fit), generator=g).split(int(cfg["batch_size"])):
            optimizer.zero_grad()
            out = head(x_fit[idx])
            loss = criterion(out, t_fit[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
            hit += (out.argmax(1) == t_fit[idx]).sum().item()
        head.eval()
        with torch.no_grad():
            out = head(x_test)
            correct = (out.argmax(1) == t_test).numpy()
            val_loss = criterion(out, t_test).item()
        for k, v in (("train_loss", loss_sum / len(t_fit)), ("train_acc", hit / len(t_fit) * 100),
                     ("val_loss", val_loss), ("val_acc", correct.mean() * 100)):
            curves[k].append(v)
    res = SeedResult({k: np.array(v) for k, v in curves.items()}, correct, time.perf_counter() - t0)
    return (res, head, (mu, sd)) if keep else res


@dataclass(frozen=True)
class Result:
    curves: dict          # 名前 → (エポック数,)：5 シードの平均
    accs: np.ndarray      # シードごとの最後の検証用の正解率（%）
    hits: np.ndarray      # 当たり外れ（シード × 検証用の枚数）
    sec: float            # 1 回の秒（平均）

    @property
    def sd(self):
        return float(self.accs.std(ddof=1))


def train_seeds(cfg, f_tr, y_tr, make_optimizer, seeds=SEEDS, epochs=NUM_EPOCHS):
    """学習用を「学習に使う 3/4」と「検証用 1/4」に分けて（第9回と同じ），シードごとに学習する．"""
    runs = []
    for seed in seeds:
        fit, val = split_val(y_tr, seed)
        runs.append(train_one(cfg, make_optimizer, f_tr[fit], y_tr[fit], f_tr[val], y_tr[val], seed, epochs))
    curves = {k: np.mean([r.curves[k] for r in runs], axis=0) for k in runs[0].curves}
    return Result(curves, np.array([r.curves["val_acc"][-1] for r in runs]),
                  np.array([r.correct for r in runs], dtype=float), float(np.mean([r.sec for r in runs])))


def test_runs(cfg, make_optimizer, f_tr, y_tr, f_ev, y_ev, seeds=SEEDS):
    """学習用すべてで学習し，テスト（評価）用を測る．当たり外れ（シード × テスト（評価）用の枚数）を返す．"""
    return np.array([train_one(cfg, make_optimizer, f_tr, y_tr, f_ev, y_ev, s).correct for s in seeds], dtype=float)


def label(cfg):
    """設定を 1 行の名前にする（例 Adam・16・0.001）．"""
    return f"{cfg['optimizer']}・{cfg['batch_size']}・{cfg['learning_rate']:.3g}"


# ---------------------------------------------------------------- MLflow
def setup_mlflow():
    """記録先を results/c2_d12_mlflow.db にする（教科書の tracking_dir の代わり）．"""
    import logging
    import os
    import warnings
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="mlflow")
    RESULTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING)
    if mlflow.active_run() is not None:
        mlflow.end_run()
    return mlflow


def use_experiment(name):
    """モデルを保存する実験を，保存先 results/c2_d12_artifacts/ で作って選ぶ（ノートブックのフォルダに mlruns を作らない）．"""
    import mlflow
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(RESULTS / "c2_d12_artifacts").as_uri())
    return mlflow.set_experiment(name)


def check_q3(exp_name, values, setting):
    """問3：MLflow に設定（param）とエポックごとの値（metric）が記録されたかを確かめる．"""
    import mlflow
    from mlflow.tracking import MlflowClient
    runs = mlflow.search_runs(experiment_names=[exp_name])
    if len(runs) < len(values):
        raise RuntimeError(f"問3：Run が {len(runs)} 個しかない（値の数 {len(values)} だけ必要）．for 文の中で start_run しているか")
    for k in DEFAULT:
        if f"params.{k}" not in runs:
            raise RuntimeError(f"問3：log_param で「{k}」が記録されていない．cfg の 3 つを全部 log_param する")
    client = MlflowClient()
    rid = runs.run_id.iloc[0]
    for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
        if len(client.get_metric_history(rid, k)) != NUM_EPOCHS:
            raise RuntimeError(f"問3：「{k}」が {NUM_EPOCHS} エポック分（step=epoch）記録されていない．"
                               f"log_metric(名前, 値, step=epoch) をエポックの for 文の中に書く")
    _ok(3, f"「{exp_name}」に {len(runs)} 個の Run（{SETTINGS[setting]}ごと）．設定 3 つとエポックごとの 4 つの値を記録した")


def runs_table(exp_names):
    """MLflow から Run の一覧を読み，設定・検証用の平均と SD・最後の損失の表にする（記録した順）．"""
    import mlflow
    import pandas as pd
    runs = mlflow.search_runs(experiment_names=list(exp_names), order_by=["attributes.start_time ASC"])
    if runs.empty:
        raise RuntimeError("MLflow に Run がない．演習1 の問3 を最後まで実行する")
    exp = {e.experiment_id: e.name for e in mlflow.search_experiments()}
    return pd.DataFrame({
        "実験": runs.experiment_id.map(exp), "Run": runs["tags.mlflow.runName"],
        "optimizer": runs["params.optimizer"], "batch_size": runs["params.batch_size"].astype(int),
        "learning_rate": runs["params.learning_rate"].astype(float),
        "検証用の平均": runs["metrics.val_acc"].round(1), "SD（シード）": runs["metrics.val_acc_sd"].round(1),
        "val_loss": runs["metrics.val_loss"].round(3), "train_loss": runs["metrics.train_loss"].round(3),
    })


def pick_best(table):
    """検証用の平均が一番高い行．同点なら val_loss が小さい行．"""
    t = table.sort_values(["検証用の平均", "val_loss"], ascending=[False, True])
    return t.iloc[0]


# ---------------------------------------------------------------- 当たり外れの保存（演習2 の差÷SD で使う）
def save_hits(results, path=HITS):
    old = dict(np.load(path)) if path.exists() else {}
    np.savez(path, **{**old, **{label(cfg): r.hits for cfg, r in results}})


def load_hits(cfg, path=HITS):
    if not path.exists():
        raise FileNotFoundError("results/c2_d12_val.npz がない．演習1 を最後まで実行する")
    z = np.load(path)
    if label(cfg) not in z:
        raise KeyError(f"{label(cfg)} の検証用の結果がない．演習1 で比べた設定か確かめる")
    return z[label(cfg)]


def cfg_of(row):
    return {"optimizer": str(row["optimizer"]), "batch_size": int(row["batch_size"]),
            "learning_rate": float(row["learning_rate"])}


# ---------------------------------------------------------------- 10 エポックで足りているか
def longer(setting, values, base, f_tr, y_tr, make_optimizer):
    """同じ設定を LONG_EPOCHS 回まで続け，NUM_EPOCHS の時点と最後の検証用の正解率を比べる．(表, 曲線) を返す．"""
    import pandas as pd
    rows, curves = [], {}
    for v in values:
        acc = train_seeds({**base, setting: v}, f_tr, y_tr, make_optimizer, epochs=LONG_EPOCHS).curves["val_acc"]
        curves[str(v)] = acc
        rows.append({setting: v, f"{NUM_EPOCHS} エポック": acc[NUM_EPOCHS - 1], f"{LONG_EPOCHS} エポック": acc[-1],
                     "動いた分": acc[-1] - acc[NUM_EPOCHS - 1]})
    return pd.DataFrame(rows).round({f"{NUM_EPOCHS} エポック": 1, f"{LONG_EPOCHS} エポック": 1, "動いた分": 1}), curves


def plot_longer(curves, setting, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for name, acc in curves.items():
        ax.plot(np.arange(1, len(acc) + 1), acc, label=name)
    ax.axvline(NUM_EPOCHS, color="gray", ls="--")
    low, high = min(a.min() for a in curves.values()), max(a.max() for a in curves.values())
    ax.set_ylim(max(0, low - 3), min(101, high + 3))
    ax.text(NUM_EPOCHS * 0.95, min(101, high + 3) - 0.5, f"ここまでが演習1（{NUM_EPOCHS} エポック）", fontsize=9, color="gray", ha="right", va="top")
    ax.set(xscale="log", xlabel="エポック（右へ行くほど長く学習）", ylabel="検証用の正解率（%）")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.legend(title=SETTINGS[setting], fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


# ---------------------------------------------------------------- 一番を選ぶと高めに出る（演習2 の体験）
def pick_the_best_demo(n_settings=6, skill=90, n_photos=30, n_rep=2000, seed=0):
    """実力がどれも skill% の設定を n_settings 個測り，一番を選んで測り直す．最初の 5 回と，n_rep 回の平均を表で返す．"""
    import pandas as pd
    rng = np.random.default_rng(seed)
    first = rng.binomial(n_photos, skill / 100, size=(n_rep, n_settings)).max(1) / n_photos * 100
    again = rng.binomial(n_photos, skill / 100, size=n_rep) / n_photos * 100
    rows = [{"回": f"{i + 1} 回目", "一番の値": first[i], "測り直した値": again[i], "楽観の差": first[i] - again[i]} for i in range(5)]
    rows.append({"回": f"{n_rep} 回の平均", "一番の値": first.mean(), "測り直した値": again.mean(), "楽観の差": (first - again).mean()})
    return pd.DataFrame(rows).round(1)


# ---------------------------------------------------------------- モデルの保存（英語の注意書きを出さない）
def quiet():
    """log_model の間だけ，torch と MLflow が出す英語の注意書きを止める（エラーは止めない）．"""
    import contextlib
    import logging
    import warnings

    @contextlib.contextmanager
    def _quiet():
        old = logging.root.manager.disable
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            logging.disable(logging.WARNING)
            try:
                yield
            finally:
                logging.disable(old)
    return _quiet()


# ---------------------------------------------------------------- 図
def plot_curves(results, setting, path):
    """値ごとの検証用の正解率と損失（5 シードの平均）をエポックごとに描く（MLflow のグラフと同じもの）．"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for cfg, r in results:
        x = np.arange(1, len(r.curves["val_acc"]) + 1)
        ax[0].plot(x, r.curves["val_acc"], marker="o", ms=3, label=f"{cfg[setting]}")
        ax[1].plot(x, r.curves["val_loss"], marker="o", ms=3, label=f"{cfg[setting]}")
    ax[0].set_ylabel("検証用の正解率（%）")
    ax[1].set_ylabel("検証用の損失（val_loss）")
    for a in ax:
        a.set_xlabel("エポック")
    accs = np.concatenate([r.curves["val_acc"] for _, r in results])
    ax[0].set_ylim(max(0, accs.min() - 3), min(101, accs.max() + 3))      # 違いが見えるように，縦軸は 0 から始めない
    ax[1].legend(title=SETTINGS[setting], fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()

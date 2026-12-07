"""Ⅱ第9回：学習済みモデル 3 つ（CNN 1 つ・Transformer 2 つ）を凍結して特徴を取り出し，最後の層だけ学習する．

    from common.c2transfer import MODELS, features, split_val, train_head, knn_predict
    f_tr, f_ev = features("DINOv2", paths_tr, device), features("DINOv2", paths_ev, device)
    acc, correct = train_head(head, f_tr, y_tr, f_ev, y_ev, seed=0)

本体は凍結するので，写真を本体に通すのは 1 回だけ（特徴を先に計算して results/ に保存する）．
左右反転などの水増しは使わない（向き・左右がクラスになっている課題があるため）．
"""
from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

from . import RESULTS
from .c2data import open_image

FEATS = RESULTS / "c2_d9_feats.npz"       # 演習1 で保存し，演習2 で読む
CORRECT = RESULTS / "c2_d9_correct.npy"   # 演習1 の最後の層の当たり外れ（シード × テスト（評価）用）

# モデル名 → (特徴の次元, 説明)
MODELS = {
    "ResNet18": (512, "CNN・ImageNet の 128 万枚にラベルを付けて学習（第5回と同じ）"),
    "ViT-B": (768, "Transformer・ImageNet の 128 万枚にラベルを付けて学習"),
    "DINOv2": (384, "Transformer・1 億 4 千万枚をラベルなしで学習（第8回 演習1 で使った）"),
}
SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EPOCHS, LR, BATCH = 100, 0.001, 16
VAL_FRAC = 0.25


@lru_cache(maxsize=1)
def _backbone(name: str, device):
    """学習済みの本体を読み，最後の層を外す（出力が特徴になる）．"""
    from torchvision import models
    if name == "ResNet18":
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        return net.to(device).eval(), lambda x: net(x)
    if name == "ViT-B":
        net = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        net.heads.head = nn.Identity()
        return net.to(device).eval(), lambda x: net(x)
    if name == "DINOv2":
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        net = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
        return net, lambda x: net(pixel_values=x).pooler_output
    raise ValueError(f"モデル名は {list(MODELS)} のどれか")


@torch.no_grad()
def features(name: str, paths, device) -> np.ndarray:
    """写真を学習済みモデルに通し，特徴（枚数 × 次元）を返す．"""
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    _, forward = _backbone(name, device)
    out = []
    for i in range(0, len(paths), 32):
        x = torch.stack([tf(open_image(p)) for p in paths[i:i + 32]]).to(device)
        out.append(forward(x).float().cpu())
    return torch.cat(out).numpy()


def split_val(y: np.ndarray, seed: int, frac: float = VAL_FRAC):
    """学習用を「学習に使う分」と「検証用」（各クラスの frac）に分ける．シードで分け方が変わる．"""
    rng = np.random.default_rng(seed)
    val = np.concatenate([rng.permutation(np.where(y == c)[0])[:max(1, round(frac * (y == c).sum()))]
                          for c in np.unique(y)])
    fit = np.setdiff1d(np.arange(len(y)), val)
    return fit, np.sort(val)


def check_head(head, dim: int, n_class: int) -> None:
    """受講者が書いた最後の層を確かめる．"""
    if not isinstance(head, nn.Linear):
        raise RuntimeError("head は nn.Linear(入力の数, 出力の数) で作る")
    if (head.in_features, head.out_features) != (dim, n_class):
        raise RuntimeError(f"入力の数は特徴の数 {dim}，出力の数はクラスの数 {n_class}．"
                           f"いまは nn.Linear({head.in_features}, {head.out_features})")


def train_head(head: nn.Linear, f_fit, y_fit, f_test, y_test, seed: int):
    """最後の層だけを学習し，(正解率 %, 写真ごとの当たり外れ) を返す．特徴は学習に使う分の平均と標準偏差でそろえる．"""
    torch.manual_seed(seed)
    head.reset_parameters()                       # シードごとに初期値を決め直す
    mu, sd = f_fit.mean(0), f_fit.std(0) + 1e-6
    x = torch.tensor((f_fit - mu) / sd, dtype=torch.float32)
    y = torch.tensor(y_fit, dtype=torch.long)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    head.train()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y), generator=g).split(BATCH):
            opt.zero_grad()
            loss_fn(head(x[idx]), y[idx]).backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        pred = head(torch.tensor((f_test - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
    correct = pred == np.asarray(y_test)
    return float(correct.mean() * 100), correct


def save_features(feats: dict, y_tr, y_ev) -> None:
    """演習1 の特徴（モデル名 → (学習用, テスト（評価）用)）を results/ に保存する．"""
    arrays = {"y_tr": y_tr, "y_ev": y_ev}
    for name, (f_tr, f_ev) in feats.items():
        arrays[f"{name}_tr"], arrays[f"{name}_ev"] = f_tr, f_ev
    np.savez(FEATS, **arrays)
    print(f"→ {FEATS.name} に保存した（演習2 で使う）")


def load_features(name: str):
    """演習1 で保存した特徴を読む．(学習用の特徴, テスト（評価）用の特徴, 学習用の正解, テスト（評価）用の正解) を返す．"""
    if not FEATS.exists():
        raise FileNotFoundError("results/c2_d9_feats.npz がありません．演習1 を最後まで実行する")
    z = np.load(FEATS)
    return z[f"{name}_tr"], z[f"{name}_ev"], z["y_tr"], z["y_ev"]


def load_ex1():
    """演習1 の結果を読む．(選んだモデル, 学習用の特徴, テスト（評価）用の特徴, 学習用の正解, テスト（評価）用の正解, 最後の層の当たり外れ) を返す．"""
    import pandas as pd
    path = RESULTS / "c2_d9_ex1.csv"
    if not (path.exists() and FEATS.exists() and CORRECT.exists()):
        raise FileNotFoundError("演習1 の結果がありません．演習1 を (5) まで実行する")
    d9 = pd.read_csv(path)
    best = d9[d9.metric_name == "eval_acc"].condition.iloc[-1]
    f_tr, f_ev, y_tr, y_ev = load_features(best)
    return best, f_tr, f_ev, y_tr, y_ev, np.load(CORRECT)


def plot_val(val_runs, best: str, base_train: float, base_name: str, path) -> None:
    """検証用の正解率：棒＝5 シードの平均，点＝1 シード，赤い線＝第8回のラベル文を学習用の写真で測った正解率．
    検証用は学習用の一部（同じ部屋）なので，比べる線も学習用の写真で測った値にする．"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, name in enumerate(MODELS):
        v = val_runs[val_runs["モデル"] == name]["検証用の正解率"].to_numpy()
        ax.bar(i, v.mean(), color="tab:orange" if name == best else "tab:blue", alpha=0.6)
        ax.scatter(i + np.linspace(-0.2, 0.2, len(v)), v, color="dimgray", zorder=3, s=18)
    ax.axhline(base_train, color="red", ls="--", label=f"第8回（{base_name}）を学習用の写真で {base_train:.1f}%")
    ax.set_xticks(range(len(MODELS)), list(MODELS))
    ax.set_ylabel("検証用の正解率（%）")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def plot_knn(tr, ev, nearest, top, correct_knn, classes, path) -> None:
    """上段＝テスト（評価）用，下段＝一番似ている学習用と類似度．左 4 組＝似ている順，右＝kNN が外した写真（赤字・最大 4 組）．"""
    import matplotlib.pyplot as plt
    most = list(np.argsort(-top)[:4])
    missed = [j for j in np.where(~correct_knn)[0] if j not in most][:4]
    order = most + missed
    fig, ax = plt.subplots(2, len(order), figsize=(2 * len(order), 4.4), squeeze=False)
    for k, j in enumerate(order):
        p_ev, c_ev = ev[j]
        p_tr, c_tr = tr[nearest[j]]
        ax[0, k].imshow(open_image(p_ev))
        ax[0, k].set_title(f"テスト（評価） {classes[c_ev]}", fontsize=8)
        ax[1, k].imshow(open_image(p_tr))
        ax[1, k].set_title(f"学習 {classes[c_tr]}　{top[j]:.2f}", fontsize=8, color="black" if correct_knn[j] else "red")
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def check_knn(nearest, sim) -> None:
    """受講者が書いた「一番似ている学習用の写真の番号」を確かめる．"""
    nearest = np.asarray(nearest)
    if nearest.shape != (sim.shape[1],):
        raise RuntimeError(f"nearest はテスト（評価）用 1 枚につき 1 つの番号（{sim.shape[1]} 個）．いまの形は {nearest.shape}．"
                           "sim は（学習用 × テスト（評価）用）なので，学習用の向き（axis=0）で一番大きい番号を取る")
    if not np.array_equal(nearest, sim.argmax(0)):
        raise RuntimeError("番号が違う．テスト（評価）用の写真ごと（sim の列ごと）に，一番大きい値の行の番号を取る")
    print(f"nearest OK：テスト（評価）用 {len(nearest)} 枚それぞれの，一番似ている学習用の写真の番号")


def unit(f: np.ndarray) -> np.ndarray:
    """特徴の長さを 1 にそろえる（内積がコサイン類似度になる）．"""
    f = np.asarray(f, dtype=np.float64)        # float32 のままだと macOS で行列の積に無害な警告が出る
    return f / np.linalg.norm(f, axis=1, keepdims=True)

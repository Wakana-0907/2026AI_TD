"""Ⅱ（第8回〜）：自分の課題の写真を「学習用」と「テスト（評価）用」に分けてそろえ，テスト（評価）用を決める（第14回まで変えない）．

    python setup/prepare_mydata.py --c2     # assets/c2photos/{train,eval}/<クラス名>/ → assets/c2data/
    from common.c2data import data_dir, load_split, fix_split

テスト（評価）用は第8回で決めて，第14回まで変えない（results/c2_split.csv に一覧と指紋を残す）．
"""
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import ASSETS, RESULTS
from .mydata import _classes, prepare

PHOTOS = ASSETS / "c2photos"     # 自分で撮った写真：train/<クラス>/・eval/<クラス>/
DATA = ASSETS / "c2data"         # そろえたもの（長い辺 256 画素の JPEG）
SUBSTITUTE = ASSETS / os.environ.get("C2_DEMO_DATA", "woof3")    # 教員の動作確認用（既定は犬 3 種）．環境変数 C2_DEMO=1 のときだけ使う
SPLIT_CSV = RESULTS / "c2_split.csv"
SPLITS = {"train": (20, 40), "eval": (10, 20)}   # 分け方：(最低枚数, 勧める枚数)
N_CLASSES = 3


def prepare_c2(src=PHOTOS, dst=DATA):
    """train/・eval/ をそれぞれそろえる．クラスの数と名前が両方で同じかも確かめる．"""
    src, dst = Path(src), Path(dst)
    for split in SPLITS:
        if not (src / split).exists():
            raise SystemExit(f"{src / split} がありません．{src}/train/<クラス名>/ と {src}/eval/<クラス名>/ を作ってください")
    names = {s: [c.name for c in _classes(src / s)] for s in SPLITS}
    if names["train"] != names["eval"]:
        raise SystemExit(f"train と eval のクラス名がそろっていません：train={names['train']}　eval={names['eval']}")
    if len(names["train"]) != N_CLASSES:
        raise SystemExit(f"クラスが {len(names['train'])} 個です．{N_CLASSES} クラスにしてください")
    for split, (low, good) in SPLITS.items():
        print(f"[{split}]")
        prepare(src / split, dst / split, min_per_class=low, good_per_class=good)


def data_dir():
    """自分で撮った写真をそろえたフォルダ（assets/c2data/）を返す．"""
    dirs = (DATA, SUBSTITUTE) if os.environ.get("C2_DEMO") == "1" else (DATA,)
    for d in dirs:
        if all((d / s).exists() and len(_classes(d / s)) == N_CLASSES for s in SPLITS):
            return d
    raise FileNotFoundError("自分で撮った写真がありません．assets/c2photos/train/<クラス名>/ と "
                            "assets/c2photos/eval/<クラス名>/ に 3 クラスを入れて，演習1 の (1) から実行する")


def load_split(split, root=None):
    """(ファイルのパス, クラス番号) の一覧と，クラス名の一覧を返す．"""
    root = Path(root or data_dir()) / split
    classes = [c.name for c in _classes(root)]
    items = [(p, i) for i, c in enumerate(classes) for p in sorted((root / c).glob("*.jpg"))]
    return items, classes


def open_image(path):
    return Image.open(path).convert("RGB")


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _read_split():
    with open(SPLIT_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fix_split(root=None, force=False):
    """学習用・テスト（評価）用の一覧と指紋（md5）を results/c2_split.csv に書く．第14回まで変えないテスト（評価）用の記録．
    記録が既にあり中身が違うときは上書きしない（撮り直したときだけ force=True）．"""
    root = Path(root or data_dir())
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        items, classes = load_split(split, root)
        rows += [{"split": split, "class": classes[y], "file": p.name, "md5": _md5(p)} for p, y in items]
    same = {r["md5"] for r in rows if r["split"] == "train"} & {r["md5"] for r in rows if r["split"] == "eval"}
    if same:
        print(f"注意：学習用とテスト（評価）用にまったく同じ写真が {len(same)} 枚ある（リーク）．どちらかから消して (1) からやり直す")
    if SPLIT_CSV.exists():
        if _read_split() == rows:
            print(f"テスト（評価）用は記録どおり（{SPLIT_CSV.name}・{len(rows)} 枚）")
            return rows
        if not force:
            raise RuntimeError("テスト（評価）用はもう決めて記録してある（写真が記録と違う）．今日撮り直したときだけ fix_split(root, force=True) で書き直す")
    with open(SPLIT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "file", "md5"])
        w.writeheader()
        w.writerows(rows)
    print(f"→ {SPLIT_CSV} に {len(rows)} 枚を記録した（記録したテスト（評価）用を第14回まで使う）")
    return rows


def check_fixed(root=None):
    """テスト（評価）用が第8回の記録から変わっていないかを確かめる（第9回以降の最初に呼ぶ）．"""
    if not SPLIT_CSV.exists():
        raise FileNotFoundError("results/c2_split.csv がありません．第8回 演習1 の (5) を実行する")
    saved = {(r["class"], r["file"]): r["md5"] for r in _read_split() if r["split"] == "eval"}
    items, classes = load_split("eval", root)
    now = {(classes[y], p.name): _md5(p) for p, y in items}
    if now != saved:
        raise RuntimeError("テスト（評価）用の写真が第8回から変わっています．テスト（評価）用は入れ替えない（変えたなら第8回 演習1 からやり直す）")
    print(f"テスト（評価）用は第8回のまま（{len(now)} 枚）")


# ---------------------------------------------------------------- リークの点検（似た写真を探す）
SIM_WARN = 0.80   # 目で確かめる目安（教員の検証：同じ写真を加工したものの多くは 0.85 以上だが，寄る・傾けると 0.74 まで下がる．別の写真の 99% は 0.69 以下）


def embed(paths, device):
    """DINOv2-small で写真を 384 次元の特徴ベクトルにし，長さを 1 にそろえて返す（形：枚数 × 384）．"""
    import torch
    from torchvision import transforms
    from transformers import AutoModel
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([tf(open_image(p)) for p in paths[i:i + 32]]).to(device)
            out.append(torch.nn.functional.normalize(model(pixel_values=x).pooler_output, dim=1).cpu())
    return torch.cat(out).numpy()


def check_sim(sim, f_tr, f_ev):
    """受講者が書いた類似度の表を確かめる：形が（学習用 × テスト（評価）用）で，値が −1〜1 か．"""
    sim = np.asarray(sim)
    if sim.shape != (len(f_tr), len(f_ev)):
        raise RuntimeError(f"sim の形は（学習用の枚数 {len(f_tr)} × テスト（評価）用の枚数 {len(f_ev)}）．いまは {sim.shape}．.T を付けたか")
    if not np.allclose(sim[0, 0], float(f_tr[0] @ f_ev[0]), atol=1e-4) or sim.max() > 1.0001:
        raise RuntimeError("値が違う．長さ 1 にそろえた特徴どうしの内積（@）がコサイン類似度になる")
    print(f"sim OK：{sim.shape[0]} × {sim.shape[1]} の表．値は {sim.min():.2f}〜{sim.max():.2f}")


def close_pairs(sim, root=None):
    """テスト（評価）用の写真ごとに一番似ている学習用の写真を選び，その組を似ている順に返す（テスト（評価）用 1 枚につき 1 組）．
    同じテスト（評価）用の写真が何組も並ぶと，ほかのテスト（評価）用を点検できないため．"""
    tr, classes = load_split("train", root)
    ev, _ = load_split("eval", root)
    best = np.asarray(sim).argmax(0)
    order = np.argsort(-np.asarray(sim).max(0))
    return [(tr[best[b]][0], ev[b][0], float(sim[best[b], b]), classes[tr[best[b]][1]], classes[ev[b][1]]) for b in order]

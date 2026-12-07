"""Ⅱ第9回 オプション課題：楽譜（MIDI）をピアノロールのテンソルにして，作曲家を当てる．

    from common.c2music import download, make_rolls, split_by_id, stat_features, roll_features, boot_sd_groups
    X, y, group = make_rolls()                 # 10 秒ずつのピアノロール（88 鍵 × 100 コマ）
    tr, ev = split_by_id(STUDENT_ID, y, group) # テスト（評価）用の作品は学籍番号で決まる（一人ひとり違う）

データ：MAESTRO v3（Google Magenta，CC BY-NC-SA 4.0）
    https://magenta.tensorflow.org/datasets/maestro
"""
import hashlib
import re
import unicodedata
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from . import ASSETS, RESULTS

URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
DATA = ASSETS / "data" / "maestro"
ROOT = DATA / "maestro-v3.0.0"
CACHE = RESULTS / "c2_d9_opt_rolls.npz"
COMPOSERS = {"Johann Sebastian Bach": "バッハ", "Ludwig van Beethoven": "ベートーヴェン", "Frédéric Chopin": "ショパン"}
FS, WIN, PER = 10, 100, 12      # 1 秒 10 コマ・10 秒・1 演奏から最大 12 区間
EVAL_FRAC = 0.25


# ---------- データ ----------
def download() -> None:
    """MAESTRO の MIDI（約 60MB）を assets/data/maestro/ にダウンロードして展開する．"""
    if (ROOT / "maestro-v3.0.0.csv").exists():
        print("ダウンロード済み：", ROOT)
        return
    DATA.mkdir(parents=True, exist_ok=True)
    zpath = DATA / "maestro-v3.0.0-midi.zip"
    if not zpath.exists():                     # ブラウザで落として置いた zip があれば，それを使う
        print("ダウンロード中（約 60MB）：", URL)
        try:
            urllib.request.urlretrieve(URL, zpath)
        except OSError as e:
            zpath.unlink(missing_ok=True)
            raise RuntimeError(f"ダウンロードできません（{e}）．ブラウザで上の URL を開き，zip を {DATA} に置いて，もう一度実行する") from e
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA)
    zpath.unlink()
    print("展開した：", ROOT)


def _ascii(title: str) -> str:
    return unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()


def _work_key(composer: str, title: str) -> str:
    """曲名から作品番号（BWV・WoO・Op.）を取り出す．なければ記号を除いた曲名．"""
    t = _ascii(title)
    for pat in [r"bwv\.?\s*(\d+)", r"woo\.?\s*(\d+)", r"\bop(?:us)?\.?\s*(\d+)"]:
        m = re.search(pat, t)
        if m:
            return f"{composer}|{pat[:3]}|{m.group(1)}"
    return f"{composer}|title|{' '.join(re.sub(r'[(].*?[)]|complete|[^a-z0-9 ]', ' ', t).split())}"


GENRES = {"prelude and fugue": "pf", "prelude & fugue": "pf", "wtc": "pf", "wtk": "pf", "english suite": "es",
          "french suite": "fs", "partita": "pa", "sonata": "so", "variations": "va", "etude": "et",
          "nocturne": "no", "ballade": "ba", "scherzo": "sc", "polonaise": "po", "mazurka": "ma",
          "waltz": "wa", "impromptu": "im", "prelude": "pr"}


def _tonality(title: str):
    t = _ascii(title).replace("b-moll", "b-flat minor").replace("-moll", " minor").replace("-dur", " major")
    m = re.search(r"\bin ([a-g])\s*(-?flat|-?sharp|#|b(?=[\s,]|$))?\s*-?\s*(major|minor)?", t)
    if not m:
        return None
    acc = {"flat": "b", "-flat": "b", "b": "b", "sharp": "#", "-sharp": "#", "#": "#"}.get((m.group(2) or "").strip(), "")
    return f"{m.group(1)}{acc} {m.group(3) or 'major'}"


def group_ids(composers, titles) -> list:
    """同じ作品（作品番号が同じ，または「曲の種類＋調」が同じ）の演奏に同じ番号を付ける．
    曲名の書き方が違っても，同じ作品は必ず学習用かテスト（評価）用のどちらか一方に入る．"""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            a = parent[a]
        return a

    rows = []
    for i, (c, t) in enumerate(zip(composers, titles)):
        keys = [f"row{i}", _work_key(c, t)]
        genre = next((g for g in GENRES if g in _ascii(t)), None)
        if genre and _tonality(t):
            keys.append(f"{c}|{GENRES[genre]}|{_tonality(t)}")
        for k in keys[1:]:
            parent[find(keys[0])] = find(k)
        rows.append(keys[0])
    roots = {}
    return [roots.setdefault(find(r), len(roots)) for r in rows]


def make_rolls(seed: int = 0):
    """3 人の作曲家の演奏を 10 秒ずつ切り，(ピアノロール, 作曲家の番号, 作品の番号, 作品名) を返す．
    ピアノロール＝(区間数, 88 鍵, 100 コマ) の 0/1 テンソル．1 回目だけ数分かかり，results/ に保存する．"""
    if CACHE.exists():
        z = np.load(CACHE)
        return z["X"], z["y"], z["group"], z["title"]
    import pandas as pd
    import pretty_midi
    if not (ROOT / "maestro-v3.0.0.csv").exists():
        raise FileNotFoundError("MAESTRO がありません．先に download() を実行する")
    d = pd.read_csv(ROOT / "maestro-v3.0.0.csv")
    d = d[d.canonical_composer.isin(COMPOSERS)].reset_index(drop=True)
    d["group"] = group_ids(d.canonical_composer, d.canonical_title)
    code = {c: i for i, c in enumerate(COMPOSERS)}
    rng = np.random.default_rng(seed)
    X, y, group, title = [], [], [], []
    for r in d.itertuples():
        roll = pretty_midi.PrettyMIDI(str(ROOT / r.midi_filename)).get_piano_roll(fs=FS)[21:109] > 0
        n_start = roll.shape[1] - WIN
        if n_start < WIN:
            continue
        for s in rng.choice(n_start, size=min(PER, n_start // 20), replace=False):
            seg = roll[:, s:s + WIN]
            if seg.sum() >= 20:                       # ほとんど無音の区間は使わない
                X.append(seg); y.append(code[r.canonical_composer]); group.append(r.group); title.append(r.canonical_title)
    out = dict(X=np.array(X, dtype=np.uint8), y=np.array(y), group=np.array(group), title=np.array(title))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out["X"], out["y"], out["group"], out["title"]


# ---------- 一人ひとりの分け方 ----------
def id_seed(student_id: str) -> int:
    """学籍番号から分け方の番号を作る．"""
    sid = str(student_id).strip().lower()
    if not re.fullmatch(r"[0-9a-z]{6,12}", sid):
        raise ValueError("STUDENT_ID に自分の学籍番号（半角英数字）を入れる")
    return int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)


def split_by_id(student_id: str, y, group, frac: float = EVAL_FRAC):
    """作曲家ごとに，作品の約 frac をテスト（評価）用にする．どの作品がテスト（評価）用になるかは学籍番号で決まる．
    返り値：(学習用の区間の番号, テスト（評価）用の区間の番号)"""
    rng = np.random.default_rng(id_seed(student_id))
    eval_groups = []
    for c in np.unique(y):
        gs = rng.permutation(np.unique(group[y == c]))
        sizes = np.array([(group == g).sum() for g in gs])
        n = np.searchsorted(np.cumsum(sizes), frac * sizes.sum()) + 1   # 区間数で約 frac になるまで
        eval_groups.extend(gs[:n])
    ev = np.isin(group, eval_groups)
    return np.where(~ev)[0], np.where(ev)[0]


def split_by_title(student_id: str, y, title, frac: float = EVAL_FRAC):
    """わざと間違えた分け方：曲名の文字列で分ける（同じ作品が別の書き方で両側に入りうる）．"""
    _, codes = np.unique(title, return_inverse=True)
    return split_by_id(student_id, y, codes, frac)


# ---------- 特徴 ----------
STAT_NAMES = ["ド", "ド#", "レ", "レ#", "ミ", "ファ", "ファ#", "ソ", "ソ#", "ラ", "ラ#", "シ",
              "音の高さの平均", "音の高さの散らばり", "音の出だしの数", "同時に鳴る音の数"]


def stat_features(X) -> np.ndarray:
    """機械学習用の統計量 16 個：12 音の割合・音の高さの平均と散らばり・音の出だしの数・同時に鳴る音の数．"""
    X = X.astype(np.float32)
    on = X.sum(2)                                                    # 鍵ごとに鳴っていたコマ数
    pc = np.stack([on[:, (k + 3) % 12::12].sum(1) for k in range(12)], 1)   # 88 鍵の左端はラ → ドから並べる
    pc = pc / (pc.sum(1, keepdims=True) + 1e-6)
    w = on / (on.sum(1, keepdims=True) + 1e-6)
    pitch = np.arange(88)
    mean_p = (w * pitch).sum(1)
    std_p = np.sqrt((w * (pitch - mean_p[:, None]) ** 2).sum(1))
    onsets = (np.diff(X, axis=2) > 0).sum((1, 2))
    poly = X.sum(1).mean(1)
    return np.c_[pc, mean_p, std_p, onsets, poly].astype(np.float64)   # float32 だと macOS で警告が出る


@torch.no_grad()
def roll_features(name: str, X, device) -> np.ndarray:
    """ピアノロールを 224×224 の白黒画像（高い音が上）にして学習済みモデルに通し，特徴を返す．"""
    from .c2transfer import MEAN, STD, _backbone
    _, forward = _backbone(name, device)
    m, s = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    out = []
    for i in range(0, len(X), 64):
        a = torch.tensor(X[i:i + 64], dtype=torch.float32)[:, None].flip(2)
        a = F.interpolate(a, size=(224, 224), mode="nearest").repeat(1, 3, 1, 1)
        out.append(forward(((a - m) / s).to(device)).float().cpu())
    return torch.cat(out).numpy()


# ---------- ぶれ ----------
def boot_sd_groups(correct_a, group_ev, correct_b=None, n: int = 2000, seed: int = 0) -> float:
    """テスト（評価）用の「作品」とシードを選び直したときの正解率（b があれば差）の SD．
    同じ作品の区間どうしは似ているので，区間ではなく作品を 1 件として数える．"""
    a = np.atleast_2d(correct_a).astype(float)
    b = None if correct_b is None else np.atleast_2d(correct_b).astype(float)
    ug = np.unique(group_ev)
    members = [np.where(group_ev == g)[0] for g in ug]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        v = a[rng.integers(0, len(a)), idx].mean()
        if b is not None:
            v -= b[rng.integers(0, len(b)), idx].mean()
        vals.append(v * 100)
    return float(np.std(vals, ddof=1))


def check_code(student_id: str, ev) -> str:
    """学籍番号とテスト（評価）用の区間から，6 文字の確認コードを作る（スライドに書く）．
    同じ学籍番号なら，どのパソコンで実行しても同じコードになる．"""
    text = str(student_id).strip().lower() + "|" + ",".join(map(str, np.sort(ev)))
    return hashlib.sha256(text.encode()).hexdigest()[:6].upper()


# ---------- 図 ----------
def plot_rolls(X, idx, labels, path) -> None:
    """ピアノロールを横に並べて描く（縦＝音の高さ，横＝時間）．idx：区間の番号，labels：各図の見出し．"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(idx), figsize=(3.4 * len(idx), 3), squeeze=False)
    for ax, i, label in zip(axes[0], idx, labels):
        ax.imshow(X[i][::-1], aspect="auto", cmap="Greys", interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("時間（秒）")
        ax.set_xticks([0, 50, 99], ["0", "5", "10"])
        ax.set_yticks([0, 87], ["高い音", "低い音"])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.show()

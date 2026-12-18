"""Ⅱ第10回：Attention を 1 行ずつ組み立てる 11 問．

    from common.c2attn import toy, check_q1, ...

演習1（問1〜6）は 5 語の文「ねこ が さかな を たべた」で，Attention を手で計算する．
演習2（問7〜11）は Q・K・V・マスク・マルチヘッド・パッチを作り，最後に本物の DINOv2 の Attention を自分の 1 行で再現する．
問題ごとに check_qN(...) が答え合わせをし，正解なら進み具合を表示する（results/c2_d10_progress.json に残す）．
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from . import RESULTS

N_Q = 11
PROGRESS = RESULTS / "c2_d10_progress.json"
TOKENS = ["ねこ", "が", "さかな", "を", "たべた"]
DIMS = ["動物", "食べ物", "つなぎ", "動作"]


# ---------------------------------------------------------------- 進み具合
def _load():
    try:
        return set(json.loads(PROGRESS.read_text())["cleared"])
    except Exception:
        return set()


def clear(n, msg=""):
    done = _load() | {n}
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({"cleared": sorted(done)}))
    bar = "".join("■" if i in done else "□" for i in range(1, N_Q + 1))
    print(f"🎉 問{n} クリア！ {msg}")
    print(f"   {bar}  {len(done)}/{N_Q}")


def progress():
    done = _load()
    return {"cleared": sorted(done), "n": len(done)}


def _fail(n, msg):
    raise RuntimeError(f"問{n}：{msg}")


def _close(a, b, tol=1e-4):
    a = np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, dtype=float)
    b = np.asarray(b.detach().cpu() if torch.is_tensor(b) else b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, atol=tol)


def _shape(x):
    return tuple(x.shape) if hasattr(x, "shape") else type(x).__name__


# ---------------------------------------------------------------- サンプルデータ（5 語の文）
def toy():
    """「ねこ が さかな を たべた」の K（答える側）・V（中身）・q（たべた の問いかけ）を返す．
    列の意味は DIMS（動物・食べ物・つなぎ・動作）．"""
    K = np.array([[1, 0, 0, .2],    # ねこ：動物
                  [0, 0, 1, 0],     # が：つなぎ
                  [0, 1, 0, .2],    # さかな：食べ物
                  [0, 0, 1, 0],     # を：つなぎ
                  [0, 0, 0, 1]], dtype=float)   # たべた：動作
    V = np.eye(4)[[0, 2, 1, 2, 3]].astype(float)   # 中身：それぞれの単語の意味（1 つだけ 1）
    q = np.array([1.5, 1.5, 0, 0])   # たべた の問いかけ「だれが？ なにを？」＝ 動物と食べ物を探す
    return K, V, q


def toy_Q():
    """5 語それぞれの問いかけ（Q）．ねこ・さかな は「何をした？」，が は動物（名詞），を は食べ物，たべた は「だれが？なにを？」．"""
    return np.array([[0, 0, 0, 1.5],
                     [1.5, 0, 0, 0],
                     [0, 0, 0, 1.5],
                     [0, 1.5, 0, 0],
                     [1.5, 1.5, 0, 0]], dtype=float)


def _softmax(s, axis=-1):
    e = np.exp(s - s.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _attn(Q, K, V, mask=None):
    S = Q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5
    if mask is not None:
        S = S.masked_fill(mask, float("-inf"))
    A = torch.softmax(S, dim=-1)
    return A @ V, A


# ---------------------------------------------------------------- 演習1
def check_q1(scores):
    K, _, q = toy()
    if _shape(scores) != (5,):
        _fail(1, f"scores は 5 個の数（単語ごとの内積）．いまの形は {_shape(scores)}．掛ける順番を確かめる（5 × 4 と 4 個 → 5 個）")
    if not _close(scores, K @ q):
        _fail(1, "値がちがう．K の各行（各単語）と q の内積を 5 個並べる")
    best = [TOKENS[i] for i in np.where(np.isclose(scores, scores.max()))[0]]
    for t, s in zip(TOKENS, scores): print(f"  {t:4s} {s:4.1f}")
    clear(1, f"「たべた」の問いかけと一番相性がよいのは {'・'.join(best)}")


def check_q2(w, scores):
    if _shape(w) != (5,):
        _fail(2, f"w は 5 個の重み．いまの形は {_shape(w)}")
    if not np.isclose(np.sum(w), 1):
        _fail(2, f"重みの合計が {np.sum(w):.3f}．exp を合計で割って，合計を 1 にする")
    if not _close(w, _softmax(np.asarray(scores, dtype=float))):
        _fail(2, "値がちがう．exp をとってから，exp の合計で割る")
    for t, x in zip(TOKENS, w): print(f"  {t:4s} {x:5.3f} " + "█" * int(round(x * 40)))
    clear(2, "内積を「合計 1 の重み」に変えた（softmax）")


def check_q3(out, w):
    _, V, _ = toy()
    if _shape(out) != (4,):
        _fail(3, f"out は 4 個の数（意味の 4 つの列）．いまの形は {_shape(out)}．掛ける順番を確かめる（5 個と 5 × 4 → 4 個）")
    if not _close(out, np.asarray(w) @ V):
        _fail(3, "値がちがう．重み w で V の行を足し合わせる")
    for d, x in zip(DIMS, out): print(f"  {d:4s} {x:5.3f} " + "█" * int(round(x * 40)))
    clear(3, "「たべた」の新しいベクトルに，動物（ねこ）と食べ物（さかな）の情報が流れ込んだ")


def big_vectors(d=256, seed=0):
    """問4 用：次元 d の q と K（8 単語）を乱数で作る．"""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(d), rng.standard_normal((8, d)), d


def check_q4(scores, q, K, d):
    raw = _softmax(K @ q)
    if _shape(scores) == (5,):
        _fail(4, "scores が 5 個になっている．K・q は問1 の 5 語のもの．この問では K256・q256（8 単語・256 次元）を使う")
    if _shape(scores) != (8,):
        _fail(4, f"scores は 8 個．いまの形は {_shape(scores)}")
    if not _close(scores, K @ q / np.sqrt(d)):
        _fail(4, "値がちがう．K256 と q256 の内積を，np.sqrt(d) で割る")
    w = _softmax(np.asarray(scores))
    print(f"  割らないとき：一番大きい重み {raw.max():.3f}（ほぼ 1 語だけに集中）")
    print(f"  √d で割る　：一番大きい重み {w.max():.3f}（ほかの単語にも重みが残る）")
    clear(4, f"d={d} のとき，内積のばらつきは約 √{d}={np.sqrt(d):.0f} 倍．割ってそろえると softmax が極端にならない")


def check_q5(attention):
    Q, (K, V, _) = toy_Q(), toy()
    Q, K, V = (torch.tensor(x, dtype=torch.float32) for x in (Q, K, V))
    try:
        Y, A = attention(Q, K, V)
    except Exception as e:
        _fail(5, f"attention(Q, K, V) を実行できない：{e}")
    if _shape(A) != (5, 5):
        _fail(5, f"A は 5 × 5（どの単語がどの単語を見るか）．いまの形は {_shape(A)}．K.T を使ったか")
    if not torch.allclose(A.sum(-1), torch.ones(5), atol=1e-5):
        _fail(5, "A の各行の合計が 1 になっていない．softmax の dim=-1（行ごと）を確かめる")
    A_ref = torch.softmax(Q @ K.T / K.shape[-1] ** 0.5, dim=-1)
    if not _close(A, A_ref, tol=1e-5):
        _fail(5, "A の値がちがう．内積の表を √d（d = K の列の数）で割り，行ごとに softmax")
    Y_ref = F.scaled_dot_product_attention(Q[None], K[None], V[None])[0]
    if not _close(Y, Y_ref):
        _fail(5, "PyTorch の F.scaled_dot_product_attention と結果がちがう．√d（d = K の列の数）で割ったか")
    print(f"  PyTorch 公式の関数との差：{(Y - Y_ref).abs().max().item():.1e}（ほぼ 0）")
    clear(5, "自分の 2 行が PyTorch 公式の Attention と一致した")
    return Y, A


def check_q6(Y2, A2, Y, A, perm):
    if not _close(Y2, Y[perm]) or not _close(A2, A[perm][:, perm]):
        _fail(6, "Y2・A2 は，並べ替えた Q・K・V を問5 の attention に通した結果")
    clear(6, "語順を入れ替えても，答えも同じ順に入れ替わるだけ → Attention だけでは語順が分からない")


# ---------------------------------------------------------------- 演習2
def toy_weights(seed=0):
    """問7 用：埋め込み X（5 語 × 4）と，学習で決まる重み Wq・Wk・Wv（4 × 4）．"""
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor(toy()[1], dtype=torch.float32)
    W = [torch.randn(4, 4, generator=g) for _ in range(3)]
    return X, *W


def check_q7(Q, K, V, X, Wq, Wk, Wv):
    for name, got, ref in (("Q", Q, X @ Wq), ("K", K, X @ Wk), ("V", V, X @ Wv)):
        if _shape(got) != (5, 4):
            _fail(7, f"{name} の形は 5 × 4．いまは {_shape(got)}．X @ W の順に書いたか")
        if not _close(got, ref):
            _fail(7, f"{name} の値がちがう．X に W{name.lower()} を掛ける")
    clear(7, "同じ単語から，問いかけ（Q）・答える札（K）・中身（V）の 3 つを作った")


def causal_mask(n=5):
    """上三角（自分より後ろ）を True にしたマスク．"""
    return torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)


def check_q8(A, Q, K):
    if _shape(A) != (5, 5):
        _fail(8, f"A の形は 5 × 5．いまは {_shape(A)}")
    if torch.isnan(A).any():
        _fail(8, "A に nan がある．-inf は softmax の前に入れる")
    if A[causal_mask()].abs().max() > 1e-6:
        _fail(8, "後ろの単語への重みが 0 になっていない．mask が True の所を −∞ にする（softmax の前）")
    if not torch.allclose(A.sum(-1), torch.ones(5), atol=1e-5):
        _fail(8, "各行の合計が 1 になっていない")
    ref = torch.softmax((Q @ K.T / 4 ** 0.5).masked_fill(causal_mask(), float("-inf")), dim=-1)
    if not _close(A, ref, tol=1e-5):
        _fail(8, "値がちがう．S（Q と K の内積の表）の，mask が True の所だけを −∞ にする")
    clear(8, "文章を作る AI（ChatGPT など）と同じ「先を見ない」Attention になった")


def check_q9(Qh, Q):
    if _shape(Qh) != (2, 5, 4):
        _fail(9, f"Qh の形は（ヘッド 2 × 単語 5 × 4）．いまは {_shape(Qh)}．view で区切ってから transpose で軸を入れ替える")
    if not _close(Qh, Q.view(5, 2, 4).transpose(0, 1)):
        _fail(9, "値がちがう．先に（5 語, 2 ヘッド, 4 列）に区切ってから，語とヘッドの軸を入れ替える")
    clear(9, "8 列を 4 列ずつ 2 つのヘッドに分けた．DINOv2 は 384 列を 64 列ずつ 6 ヘッドに分ける")


# ---------------------------------------------------------------- 画像（問10・問11）
SIZE, PATCH = 224, 14


def load_image(path):
    """写真を DINOv2 に入れる形（3 × 224 × 224）にする．表示用の画像（224 × 224 × 3）も返す．"""
    from torchvision import transforms
    from .c2data import open_image
    img = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE)])(open_image(path))
    x = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(transforms.ToTensor()(img))
    return x, np.asarray(img)


def check_q10(patches, x):
    n = SIZE // PATCH
    if _shape(patches) != (3, n, n, PATCH, PATCH):
        _fail(10, f"patches の形は（3 × {n} × {n} × {PATCH} × {PATCH}）．いまは {_shape(patches)}．unfold を縦と横の 2 回")
    if not _close(patches, x.unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)):
        _fail(10, "値がちがう．縦（軸 1）と横（軸 2）を，unfold で 14 画素ずつ切る")
    clear(10, f"写真を {n} × {n} ＝ {n * n} 枚のパッチ（単語）にした．先頭の CLS と合わせて {n * n + 1} 語の文になる")


def show_patches(img, shuffle=False, seed=0):
    """パッチの間にすき間を入れて並べる．shuffle=True なら並べ替える（位置の情報がないとこう見える）．"""
    import matplotlib.pyplot as plt
    n = SIZE // PATCH
    tiles = [img[r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH] for r in range(n) for c in range(n)]
    if shuffle:
        tiles = [tiles[i] for i in np.random.default_rng(seed).permutation(len(tiles))]
    fig, ax = plt.subplots(n, n, figsize=(5, 5))
    for a, t in zip(ax.ravel(), tiles):
        a.imshow(t); a.axis("off")
    plt.subplots_adjust(wspace=0.08, hspace=0.08)
    return fig


_DINO = {}


def _dino(device="cpu"):
    if "m" not in _DINO:
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        _DINO["m"] = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager").to(device).eval()
    return _DINO["m"]


@torch.no_grad()
def dino_qk(x, device="cpu"):
    """DINOv2（small）の最後の層の q・k（6 ヘッド × 257 語 × 64）と，モデル自身が出した Attention（6 × 257 × 257）を返す．"""
    m = _dino(device)
    att = m.encoder.layer[-1].attention
    att = getattr(att, "attention", att)          # transformers 5.2x 以降は 1 段浅い
    wq = att.q_proj if hasattr(att, "q_proj") else att.query   # 名前も query → q_proj に変わった
    wk = att.k_proj if hasattr(att, "k_proj") else att.key
    box = {}
    def grab(mod, args, kwargs):
        box["h"] = args[0] if args else kwargs["hidden_states"]   # 何も返さない（入力は変えない）
    h = att.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        out = m(pixel_values=x[None].to(device), output_attentions=True)
    finally:
        h.remove()
    hs = box["h"]
    split = lambda t: t.view(1, -1, 6, 64).transpose(1, 2)[0]
    return split(wq(hs)).cpu(), split(wk(hs)).cpu(), out.attentions[-1][0].cpu()


def split_heads(t, heads=2):
    """（語, 列）を（ヘッド, 語, 列 / ヘッド）に分ける（問9 で自分で書いたものと同じ）．"""
    return t.view(t.shape[0], heads, -1).transpose(0, 1)


def cls_row(q, k):
    """問11 と同じ計算：第12層の Attention の，CLS が 256 枚のパッチに向けた重み（6 × 256）．"""
    return torch.softmax(q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5, dim=-1)[:, 0, 1:]


def check_q11a(A, A_true):
    if _shape(A) != tuple(A_true.shape):
        _fail(11, f"A の形は {tuple(A_true.shape)}（ヘッド × 語 × 語）．いまは {_shape(A)}．k.transpose(-2, -1) を使う")
    err = (A - A_true).abs().max().item()
    if err > 1e-4:
        _fail(11, f"DINOv2 の Attention とずれている（最大の差 {err:.2e}）．√64 で割ったか，softmax は dim=-1 か")
    print(f"  DINOv2 自身が出した Attention との差：{err:.1e}（ほぼ 0）")
    print("  → あなたの 1 行は，本物の Transformer の Attention と同じ計算")


def check_q11b(cls, A):
    if _shape(cls) != (6, 256):
        _fail(11, f"cls の形は（6 ヘッド × 256 パッチ）．いまは {_shape(cls)}．CLS の行（0 番）の，パッチの列（1 番から後ろ）")
    if not _close(cls, A[:, 0, 1:]):
        _fail(11, "値がちがう．全部のヘッドの，CLS の行（0 番）の，1 番から後ろの列")
    clear(11, "本物の DINOv2 が写真のどこを見たかを取り出した")


def center_share(cls):
    """Attention のうち，写真の中央（縦横の真ん中 1/2 の範囲）に集まった割合（%）．ヘッドの平均．"""
    m = cls.mean(0).view(16, 16)
    return float(m[4:12, 4:12].sum() / m.sum() * 100)


# ---------------------------------------------------------------- ぼかして確かめる（(13)）
BLUR = 12                                   # ぼかしの強さ（ガウスの半径・画素）
N_HIDE = 64                                 # ぼかすパッチの数（256 枚の 1/4）
VARIANTS = ["そのまま", "全体をぼかす", "Attention の上位 1/4 をぼかす", "ランダムな 1/4 をぼかす"]


def _crop(path):
    from torchvision import transforms
    from .c2data import open_image
    return transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE)])(open_image(path))


@torch.no_grad()
def cls_attention(img, device="cpu"):
    """DINOv2 の第12層（最後のブロック）で，CLS が各パッチに向けた Attention（6 ヘッドの平均・256 個）．"""
    from torchvision import transforms
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = _dino(device)(pixel_values=norm(img)[None].to(device), output_attentions=True)
    return out.attentions[-1][0, :, 0, 1:].mean(0).float().cpu()


def hide_patches(img, kind, att=None, seed=0):
    """kind（VARIANTS のどれか）のとおりにぼかした写真と，ぼかしたパッチ（16 × 16 の True/False）を返す．"""
    from PIL import Image, ImageFilter
    soft = img.filter(ImageFilter.GaussianBlur(BLUR))
    if kind == "そのまま":
        return img, np.zeros((16, 16), bool)
    if kind == "全体をぼかす":
        return soft, np.ones((16, 16), bool)
    if kind == "Attention の上位 1/4 をぼかす":
        idx = np.argsort(-np.asarray(att))[:N_HIDE]
    else:
        idx = np.random.default_rng(seed).choice(256, N_HIDE, replace=False)
    hide = np.zeros(256, bool); hide[idx] = True; hide = hide.reshape(16, 16)
    big = Image.fromarray((np.kron(hide, np.ones((PATCH, PATCH))) * 255).astype(np.uint8))
    return Image.composite(soft, img, big), hide


@torch.no_grad()
def _feats(paths, kind, device):
    from torchvision import transforms
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    m = _dino(device)
    out = []
    for i in range(0, len(paths), 32):
        imgs = []
        for k, p in enumerate(paths[i:i + 32]):
            img = _crop(p)
            att = cls_attention(img, device) if kind == "Attention の上位 1/4 をぼかす" else None
            imgs.append(norm(hide_patches(img, kind, att, seed=i + k)[0]))
        out.append(m(pixel_values=torch.stack(imgs).to(device)).pooler_output.float().cpu())
    return torch.cat(out).numpy()


def blur_test(seeds=range(5), device="cpu"):
    """DINOv2＋分類用に足した最後の層（線形層）を，ぼかしていない学習用で学習し，テスト（評価）用を 4 通り（VARIANTS）にして測る．
    差の SD は，同じ写真・同じシードの組で比べた差を，写真とシードを選び直して出す（第9回と同じ考え方）．
    (表, 1 シードずつの値) を返す．"""
    import pandas as pd
    import torch.nn as nn
    from .c2data import load_split
    from .c2eval import boot_sd_seeds, judge
    from .c2transfer import train_head
    tr, classes = load_split("train")
    ev, _ = load_split("eval")
    y_tr, y_ev = np.array([c for _, c in tr]), np.array([c for _, c in ev])
    f_tr = _feats([p for p, _ in tr], "そのまま", device)
    f_ev = {k: _feats([p for p, _ in ev], k, device) for k in VARIANTS}
    runs, hit = [], {k: [] for k in VARIANTS}
    for s in seeds:
        head = nn.Linear(f_tr.shape[1], len(classes))
        for k in VARIANTS:
            acc, c = train_head(head, f_tr, y_tr, f_ev[k], y_ev, seed=s)
            runs.append({"ぼかし方": k, "シード": s, "正解率": acc}); hit[k].append(c)
    base = np.array(hit["そのまま"], float)
    rows = []
    for k in VARIANTS:
        a = np.array(hit[k], float)
        row = {"ぼかし方": k, "正解率の平均（%）": a.mean() * 100}
        if k != "そのまま":
            diff = (a - base).mean() * 100
            row |= {"そのままとの差": diff, **judge(diff, boot_sd_seeds(a - base))}
        rows.append(row)
    return pd.DataFrame(rows).round(1), pd.DataFrame(runs)


def show_blur(path, device="cpu"):
    """1 枚の写真を 4 通りにぼかして並べる（白い枠＝ぼかしたパッチ）．"""
    import matplotlib.pyplot as plt
    img = _crop(path)
    att = cls_attention(img, device)
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.8))
    for a, k in zip(ax, VARIANTS):
        out, hide = hide_patches(img, k, att, seed=0)
        a.imshow(out); a.set_title(k, fontsize=9); a.axis("off")
        if 0 < hide.sum() < 256:
            a.contour(np.kron(hide, np.ones((PATCH, PATCH))), levels=[0.5], colors="white", linewidths=0.8)
    plt.tight_layout()
    return fig


def show_attention(img, cls, title=""):
    """左：写真，中：6 ヘッドの平均，右：ヘッドごと．"""
    return attention_grid([(img, cls, title)])


def attention_grid(items):
    """items：[(写真, cls, 題), ...] を 1 行ずつ描く（1 行＝写真・平均・6 ヘッド）．"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 8, figsize=(17, 2.6 * len(items)), squeeze=False)
    for (img, cls, title), ax in zip(items, axes):
        _row(ax, img, cls, title)
    plt.tight_layout()
    return fig


def _row(ax, img, cls, title):
    maps = cls.view(6, 16, 16)
    lim = dict(vmin=0, vmax=float(maps.max()))              # 6 ヘッドで色の目盛りをそろえる
    ax[0].imshow(img); ax[0].set_title(title, fontsize=9)
    ax[1].imshow(img); ax[1].imshow(maps.mean(0), cmap="jet", alpha=0.5, extent=(0, SIZE, SIZE, 0)); ax[1].set_title("6 ヘッドの平均", fontsize=9)
    for h in range(6):
        ax[h + 2].imshow(img); ax[h + 2].imshow(maps[h], cmap="jet", alpha=0.5, extent=(0, SIZE, SIZE, 0), **lim)
        ax[h + 2].set_title(f"ヘッド {h}", fontsize=9)
    for a in ax: a.axis("off")


def show_heat(A, rows, cols, title=""):
    """Attention の重み（行＝見る側，列＝見られる側）を数字つきで描く．"""
    import matplotlib.pyplot as plt
    A = np.asarray(A.detach() if torch.is_tensor(A) else A)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("見られる側（K）"); ax.set_ylabel("見る側（Q）"); ax.set_title(title, fontsize=10)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if A[i, j] > 0.5 else "black")
    plt.tight_layout()
    return fig

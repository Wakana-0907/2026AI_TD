"""Ⅱ第11回：LoRA ― 本体を少しだけ直す．凍結・LoRA・最後の2層を同じ写真・同じ学習のしかたで比べる．

    from common.c2lora import METHODS, lora_parts, check_q1, compare_val, test_runs, ...

- 凍結：DINOv2 は変えず，最後に足した線形層（head）だけを学習する（第9回と同じ形）
- LoRA：DINOv2 の全 12 層の q・v の重み W はそのまま，横に小さな B・A（rank r）を足して B・A と head を学習する
- 最後の2層：DINOv2 の第11・12層の重みを全部と head を学習する（前の 10 層は凍結）
学習のしかたは 3 つで同じ（10 エポック・バッチ 16・AdamW・head の学習率 0.001）．本体の学習率だけ方法ごとに決めてある．
左右反転などの水増しはしない（向き・左右がクラスの課題があるため）．
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn

from . import RESULTS
from .c2data import N_CLASSES

MODEL_ID = "facebook/dinov2-small"
SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EPOCHS, BATCH, LR_HEAD = 10, 16, 1e-3
LR_BODY = {"LoRA": 1e-3, "最後の2層": 1e-4}     # 本体の学習率（犬3種とケーブルで教員が試した値）
METHODS = ["凍結", "LoRA（rank 4）", "最後の2層"]
N_LAST = 2                                       # 「最後の2層」で学習する層の数
VAL_NPZ = RESULTS / "c2_d11_val.npz"             # 演習1 の検証用の当たり外れ（演習2 で rank 4 として使う）
N_Q = 4
HEAD_N = 384 * N_CLASSES + N_CLASSES              # 最後の線形層（head）の重みの数


def _ok(n, msg):
    print(f"🎉 問{n} クリア！ {msg}")


def _fail(n, msg):
    raise RuntimeError(f"問{n}：{msg}")


def _config(lora_config, r):
    """問1 の lora_config(r) を呼ぶ．LoraConfig が返らなければ，問1 を先に書くよう止める．"""
    from peft import LoraConfig
    c = lora_config(r) if callable(lora_config) else None
    if not isinstance(c, LoraConfig):
        raise RuntimeError("問1 を先に書いてください（lora_config が LoraConfig を返していない）")
    return c


def check_filled(n, value):
    """記録の前に，問n の答え（数）が書いてあるかを確かめる．"""
    if value is None or value is ... or not (isinstance(value, (int, float, np.number)) or torch.is_tensor(value)):
        raise RuntimeError(f"問{n} が未記入です．問{n} を書いて実行してから，記録のセルを実行してください")


# ---------------------------------------------------------------- 本体と写真
_BASE = {}


def base_model():
    """DINOv2-small（凍結・CPU）．方法ごと・シードごとに，ここからコピーして使う．"""
    if "m" not in _BASE:
        from transformers import AutoModel
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        m = AutoModel.from_pretrained(MODEL_ID).eval()
        for p in m.parameters():
            p.requires_grad = False
        _BASE["m"] = m
    return _BASE["m"]


def _self_attn(layer):
    """1 つの層の Self-Attention（q・k・v を作る所）．transformers 5.2x 以降は 1 段浅い．"""
    att = layer.attention
    return getattr(att, "attention", att)


def targets():
    """LoRA を足す重みの名前（q と v）．transformers 5 で query → q_proj に変わった．"""
    att = _self_attn(base_model().encoder.layer[0])
    return ["q_proj", "v_proj"] if hasattr(att, "q_proj") else ["query", "value"]


def _q(att):
    return att.q_proj if hasattr(att, "q_proj") else att.query


def _k(att):
    return att.k_proj if hasattr(att, "k_proj") else att.key


_IMG = {}


def images(paths):
    """写真を DINOv2 に入れる形（枚数 × 3 × 224 × 224）にする．同じ一覧は 1 回だけ読む．"""
    key = tuple(str(p) for p in paths)
    if key not in _IMG:
        from torchvision import transforms
        from .c2data import open_image
        tf = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(),
                                 transforms.Normalize(MEAN, STD)])
        _IMG[key] = torch.stack([tf(open_image(p)) for p in paths])
    return _IMG[key]


@torch.no_grad()
def _hidden(x, device, upto):
    """第 upto 層の手前までの出力（凍結した前の層は 1 回だけ通す）．upto＝12 なら最後の層の後（layernorm の前）．"""
    m = base_model().to(device)
    out = []
    for i in range(0, len(x), 32):
        hs = m(pixel_values=x[i:i + 32].to(device), output_hidden_states=True).hidden_states
        out.append(hs[upto].cpu())
    base_model().cpu()
    return torch.cat(out)


_HID = {}


def _cached_hidden(x, device, upto):
    """images() が返した写真の束ごとに 1 回だけ計算する（束は _IMG に残るので id が変わらない）．"""
    key = (id(x), upto)
    if key not in _HID:
        _HID[key] = _hidden(x, device, upto)
    return _HID[key]


# ---------------------------------------------------------------- 問1〜4：LoRA の部品
def lora_parts(model, layer=-1):
    """LoRA を足したモデルの，第 layer 層の q の重み W・b と，足した A・B・倍率 s を返す．"""
    lin = _q(_self_attn(_dino(model).encoder.layer[layer]))
    a, b = lin.lora_A["default"], lin.lora_B["default"]
    return lin, lin.base_layer.weight.detach(), lin.base_layer.bias.detach(), a.weight.detach(), b.weight.detach(), lin.scaling["default"]


def _dino(model):
    """PeftModel でも，中の DINOv2 を返す．"""
    return model.base_model.model if hasattr(model, "peft_config") else model


def demo_lora(lora_config, r=4, seed=0):
    """問2 用：LoRA を足した DINOv2 を作り，B を乱数にしておく（学習した後の形を作る）．(モデル, 入力 x（5 語 × 384）) を返す．"""
    from peft import get_peft_model
    model = get_peft_model(copy.deepcopy(base_model()), _config(lora_config, r))
    lin = _q(_self_attn(model.base_model.model.encoder.layer[-1]))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        lin.lora_B["default"].weight.copy_(torch.randn(lin.lora_B["default"].weight.shape, generator=g) * 0.1)
    return model, torch.randn(5, 384, generator=g)


def check_q2(y, lin, x):
    with torch.no_grad():
        true = lin(x)
    if not hasattr(y, "shape") or tuple(y.shape) != tuple(true.shape):
        _fail(2, f"y の形は {tuple(true.shape)}（5 語 × 384）．いまは {tuple(getattr(y, 'shape', ()))}")
    err = (y - true).abs().max().item()
    if err > 1e-4:
        _fail(2, f"peft の出力とずれている（最大の差 {err:.2e}）．元の重みの出力に，x → A → B の順に通して s 倍したものを足す")
    with torch.no_grad():
        base = lin.base_layer(x)
    _ok(2, f"peft の LoRA の出力との差 {err:.1e}（ほぼ 0）．あなたの 1 行は peft と同じ計算")
    print(f"  LoRA の足し分の大きさ：元の出力の {((true - base).norm() / base.norm()).item() * 100:.1f}%（B が 0 なら 0%＝凍結と同じ答え）")


def check_q3(n_train, model):
    true = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not isinstance(n_train, (int, np.integer)) and not (torch.is_tensor(n_train) and n_train.numel() == 1):
        _fail(3, "n_train は 1 つの整数．学習する重み（requires_grad が True）の numel() を全部足す")
    if int(n_train) != true:
        total = sum(p.numel() for p in model.parameters())
        if int(n_train) == total:
            _fail(3, "全部の重みを数えている．requires_grad が True のものだけを足す")
        _fail(3, f"数が違う（いまは {int(n_train):,}）．requires_grad が True の重みの numel() を全部足す")
    total = sum(p.numel() for p in model.parameters())
    _ok(3, f"LoRA（rank 4）で学習する数 {true:,}．DINOv2 全体 {total:,} の {true / total * 100:.2f}%")
    print(f"  最後の線形層（head）の {HEAD_N:,} を足すと {true + HEAD_N:,}（(4) の表の値）")


def check_q1(lora_config):
    from peft import LoraConfig
    for r in (4, 16):
        c = lora_config(r)
        if not isinstance(c, LoraConfig):
            _fail(1, "LoraConfig(...) を返す")
        if c.r != r:
            _fail(1, f"rank は引数の r（いまは r={c.r}．lora_config({r}) で {r} になるように）")
        if c.lora_alpha != r:
            _fail(1, f"lora_alpha も r にする（倍率 s ＝ alpha ÷ r ＝ 1．いまは alpha={c.lora_alpha}）")
        if set(c.target_modules or []) != set(targets()):
            _fail(1, f"target_modules は TARGETS（{targets()}）．いまは {c.target_modules}")
    _ok(1, f"q と v（{', '.join(targets())}）に rank r の LoRA を足す設定．(4) の比べる所も lora_config で作る")


def check_q4(rank, dW, r, A=None, B=None, s=1.0):
    if A is not None and not torch.allclose(dW, B @ A * s, atol=1e-6):
        _fail(4, "dW の値が違う．B（384 × r）@ A（r × 384）の順に掛けて，s 倍する")
    true = int(torch.linalg.matrix_rank(dW).item())
    if int(rank) != true:
        _fail(4, f"rank が違う（いまは {int(rank)}）．torch.linalg.matrix_rank(dW) で数える")
    if tuple(dW.shape) != (384, 384):
        _fail(4, f"dW の形は（384 × 384）．いまは {tuple(dW.shape)}．B（384 × r）@ A（r × 384）の順に掛ける")
    _ok(4, f"変えた量 ΔW は 384 × 384 の表でも，rank（独立な向きの数）は {true}（＝ r {r}）．表の 384 本のうち {r} 本ぶんの向きしか直せない")


# ---------------------------------------------------------------- 学習（3 つの方法で同じ形）
def _make(method, r, seed, lora_config):
    """(学習する本体の部品, 本体の学習率, 写真から特徴を出す関数の種類) を返す．"""
    torch.manual_seed(seed)
    if method == "凍結":
        return None, "feat"
    if method.startswith("LoRA"):
        from peft import get_peft_model
        return get_peft_model(copy.deepcopy(base_model()), _config(lora_config, r)), "full"
    if method == "最後の2層":
        b = base_model()
        body = nn.ModuleDict({"layers": copy.deepcopy(b.encoder.layer[-N_LAST:]), "norm": copy.deepcopy(b.layernorm)})
        for p in body.parameters():
            p.requires_grad = True
        return body, "last"
    raise ValueError(f"方法は {METHODS} か 'LoRA（rank 16）' のどれか")


def _forward(kind, body, xb):
    if kind == "feat":                      # 凍結：最後の層の後の CLS（layernorm 済み）を先に計算してある
        return xb
    if kind == "full":                      # LoRA：写真から全 12 層を通す
        return body(pixel_values=xb).pooler_output
    h = xb                                  # 最後の2層：第11層の手前から通す
    for layer in body["layers"]:
        out = layer(h)
        h = out[0] if isinstance(out, tuple) else out
    return body["norm"](h)[:, 0]


def _inputs(kind, x, device):
    if kind == "feat":
        m = base_model()
        return torch.layer_norm(_cached_hidden(x, device, 12), (384,), m.layernorm.weight, m.layernorm.bias, m.layernorm.eps)[:, 0]
    if kind == "last":
        return _cached_hidden(x, device, 12 - N_LAST)
    return x


def run(method, x_fit, y_fit, x_test, y_test, seed, device, lora_config=None, r=4, keep=False, i_fit=None, i_test=None):
    """1 つの方法を 1 シードで学習し，(正解率 %, 写真ごとの当たり外れ, 秒, 学習する数[, 本体]) を返す．
    x_fit・x_test は images() の結果のまま渡し，使う写真は i_fit・i_test（番号．None なら全部）で選ぶ（途中の計算を使い回すため）．"""
    t0 = time.perf_counter()
    body, kind = _make(method, r, seed, lora_config)
    i_fit = np.arange(len(x_fit)) if i_fit is None else np.asarray(i_fit)
    i_test = np.arange(len(x_test)) if i_test is None else np.asarray(i_test)
    f_fit, f_test = _inputs(kind, x_fit, device)[i_fit], _inputs(kind, x_test, device)[i_test]
    y_fit, y_test = np.asarray(y_fit)[i_fit], np.asarray(y_test)[i_test]
    head = nn.Linear(384, int(max(y_fit.max(), y_test.max())) + 1)
    torch.manual_seed(seed)
    head.reset_parameters()
    groups = [{"params": head.parameters(), "lr": LR_HEAD}]
    n_train = sum(p.numel() for p in head.parameters())
    if body is not None:
        body.to(device)
        ps = [p for p in body.parameters() if p.requires_grad]
        n_train += sum(p.numel() for p in ps)
        groups.append({"params": ps, "lr": LR_BODY["LoRA" if kind == "full" else "最後の2層"]})
    head.to(device)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    y = torch.as_tensor(np.asarray(y_fit), dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        if body is not None:
            body.train()
        for idx in torch.randperm(len(y), generator=g).split(BATCH):
            opt.zero_grad()
            out = head(_forward(kind, body, f_fit[idx].to(device)))
            nn.functional.cross_entropy(out, y[idx].to(device)).backward()
            opt.step()
    if body is not None:
        body.eval()
    with torch.no_grad():
        pred = torch.cat([head(_forward(kind, body, f_test[i:i + 32].to(device))).argmax(1).cpu()
                          for i in range(0, len(f_test), 32)]).numpy()
    correct = pred == np.asarray(y_test)
    res = (float(correct.mean() * 100), correct, time.perf_counter() - t0, n_train)
    if keep:
        return res + (body.cpu() if body is not None else None,)
    if body is not None:
        body.cpu()
    return res


def _rank(method):
    return 16 if "16" in method else 4


def compare_val(methods, y_tr, x_tr, device, lora_config, seeds=range(5)):
    """学習用を「学習に使う 3/4」と「検証用 1/4」に分けて（第9回と同じ），方法ごとに 5 シード．
    (1 回ずつの表, 方法 → 当たり外れ（シード × 検証用の枚数）) を返す．"""
    import pandas as pd
    from .c2transfer import split_val
    if any(m.startswith("LoRA") for m in methods):
        _config(lora_config, 4)          # 問1 が空のまま，凍結の分だけ待たされないように先に確かめる
    rows, hits = [], {}
    for method in methods:
        hits[method] = []
        for seed in seeds:
            fit, val = split_val(y_tr, seed)
            acc, c, sec, n = run(method, x_tr, y_tr, x_tr, y_tr, seed, device, lora_config, _rank(method), i_fit=fit, i_test=val)
            rows.append({"方法": method, "シード": seed, "検証用の正解率": acc, "秒": sec, "学習する数": n})
            hits[method].append(c)
            print(f"  {method:12s} シード {seed}：検証用 {acc:5.1f}%（{sec:4.1f} 秒）", flush=True)
        hits[method] = np.array(hits[method], dtype=float)
    return pd.DataFrame(rows), hits


def summarize(runs):
    """方法ごとの平均・SD（シード）・学習する数・1 回の秒．"""
    import pandas as pd
    out = []
    for method, d in runs.groupby("方法", sort=False):
        out.append({"方法": method, "検証用の平均": d["検証用の正解率"].mean(), "SD（シード）": d["検証用の正解率"].std(ddof=1),
                    "学習する数": int(d["学習する数"].iloc[0]), "1 回の秒": d["秒"].mean()})
    return pd.DataFrame(out).round({"検証用の平均": 1, "SD（シード）": 1, "1 回の秒": 1})


def save_val(hits):
    np.savez(VAL_NPZ, **{k: v for k, v in hits.items()})
    print(f"→ {VAL_NPZ.name} に検証用の当たり外れを保存した（演習2 で使う）")


def load_val(method):
    if not VAL_NPZ.exists():
        raise FileNotFoundError("results/c2_d11_val.npz がありません．演習1 を (4) まで実行する")
    z = np.load(VAL_NPZ)
    if method not in z.files:
        raise KeyError(f"演習1 の記録に {method} がない．演習1 を (4) から実行し直す")
    return z[method].astype(float)


def test_runs(method, x_tr, y_tr, x_ev, y_ev, device, lora_config, seeds=range(5)):
    """学習用すべてで学習し，テスト（評価）用を測る（5 シード）．当たり外れ（シード × テスト（評価）用の枚数）を返す．"""
    out = []
    for seed in seeds:
        acc, c, sec, _ = run(method, x_tr, y_tr, x_ev, y_ev, seed, device, lora_config, _rank(method))
        out.append(c.astype(float))
        print(f"  {method} シード {seed}：テスト（評価）用 {acc:5.1f}%（{sec:4.1f} 秒）", flush=True)
    return np.array(out)


def load_week9():
    """第9回 演習1 の記録：(選んだモデル, テスト（評価）用の当たり外れ（シード × 枚数）)．"""
    import pandas as pd
    path, npy = RESULTS / "c2_d9_ex1.csv", RESULTS / "c2_d9_correct.npy"
    if not (path.exists() and npy.exists()):
        raise FileNotFoundError("第9回の記録（results/c2_d9_ex1.csv・c2_d9_correct.npy）がありません．第9回 演習1 を (5) まで実行する")
    d9 = pd.read_csv(path)
    return d9[d9.metric_name == "eval_acc"].condition.iloc[-1], np.load(npy)


def plot_val(runs, best, path):
    """検証用の正解率：棒＝5 シードの平均，点＝1 シード．選んだ方法はオレンジ．"""
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(runs["方法"]))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, name in enumerate(names):
        v = runs[runs["方法"] == name]["検証用の正解率"].to_numpy()
        ax.bar(i, v.mean(), color="tab:orange" if name == best else "tab:blue", alpha=0.6)
        ax.scatter(i + np.linspace(-0.2, 0.2, len(v)), v, color="dimgray", zorder=3, s=18)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("検証用の正解率（%）")
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


# ---------------------------------------------------------------- 演習2：Attention は変わったか（第10回 問11 と同じ計算）
@torch.no_grad()
def cls_map(model, x):
    """第12層で CLS が 256 枚のパッチに向けた Attention（6 ヘッド × 256）．LoRA を足したモデルでも同じに計算する．"""
    m = _dino(model).cpu().eval()
    att = _self_attn(m.encoder.layer[-1])
    box = {}

    def grab(mod, args, kwargs):
        box["h"] = args[0] if args else kwargs["hidden_states"]
    h = att.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        m(pixel_values=x[None])
    finally:
        h.remove()
    hs = box["h"]
    split = lambda t: t.view(1, -1, 6, 64).transpose(1, 2)[0]
    q, k = split(_q(att)(hs)), split(_k(att)(hs))
    return torch.softmax(q @ k.transpose(-2, -1) / 8, dim=-1)[:, 0, 1:]


def top_overlap(a, b, n=64):
    """2 つの Attention（ヘッドの平均）で，上位 n 枚のパッチが何 % 同じか．"""
    ta = set(torch.argsort(a.mean(0), descending=True)[:n].tolist())
    tb = set(torch.argsort(b.mean(0), descending=True)[:n].tolist())
    return len(ta & tb) / n * 100


def attention_change(picks, classes, model, path):
    """クラスごとに 1 枚：写真・凍結の Attention・LoRA の Attention（ヘッドの平均）．(表, 図) を返す．"""
    import matplotlib.pyplot as plt
    import pandas as pd
    from .c2attn import center_share, load_image
    rows = []
    fig, ax = plt.subplots(len(picks), 3, figsize=(7.5, 2.6 * len(picks)), squeeze=False)
    for i, (p, name) in enumerate(zip(picks, classes)):
        x, img = load_image(p)
        a0, a1 = cls_map(base_model(), x), cls_map(model, x)
        lim = dict(vmin=0, vmax=float(max(a0.mean(0).max(), a1.mean(0).max())))
        ax[i, 0].imshow(img); ax[i, 0].set_title(name, fontsize=9)
        for j, (a, t) in enumerate([(a0, "凍結（第10回と同じ）"), (a1, "LoRA で学習した後")]):
            ax[i, j + 1].imshow(img)
            ax[i, j + 1].imshow(a.mean(0).view(16, 16), cmap="jet", alpha=0.5, extent=(0, SIZE, SIZE, 0), **lim)
            ax[i, j + 1].set_title(t, fontsize=9)
        rows.append({"クラス": name, "中央への Attention：凍結（%）": center_share(a0), "LoRA の後（%）": center_share(a1),
                     "上位 1/4 の重なり（%）": top_overlap(a0, a1)})
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=110)
    return pd.DataFrame(rows).round(1), fig

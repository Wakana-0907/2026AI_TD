"""Ⅱ第11回 オプション課題：別の本体にも LoRA ― 本体が変わると効き方は変わるか．

    from common.c2lora_opt import BODIES, layer_names, check_t1, compare_val, test_runs, ...

本編（common/c2lora.py）と同じ写真・同じ学習のしかた（10 エポック・バッチ 16・head 0.001・LoRA 0.001・AdamW）で，
本体だけを DINOv2-small から替える．
- ViT-B：torchvision の ViT-B/16（ImageNet にラベルを付けて学習．第9回で使った）．torchvision は q・k・v を 1 つの部品で作るので，
  重みはそのまま q_proj・k_proj・v_proj・out_proj の 4 つの Linear に分けて入れ直す（出力は元と同じ．check_split で確かめる）
- SigLIP2：SigLIP2-base の写真の側（写真と説明文の組で学習．第8回で使った）．もともと q_proj・v_proj に分かれている
どちらも LoRA を足すのは本編と同じ q と v（q_proj・v_proj）．
"""
import copy
import hashlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import RESULTS
from .c2lora import BATCH, EPOCHS, LR_BODY, LR_HEAD, VAL_NPZ

SIZE = 224
R = 4                                        # rank（本編の LoRA（rank 4）と同じ）
BODIES = {
    "ViT-B": ("ImageNet の 128 万枚にラベルを付けて学習（第9回）", ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])),
    "SigLIP2": ("写真と説明文の組で学習（第8回）", ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])),
}
LAYER0 = {"ViT-B": "encoder.layers.encoder_layer_0.", "SigLIP2": "encoder.layers.0."}
ANSWER = {"q_proj", "v_proj"}                # 本編と同じ q と v
METHODS = ["凍結", "LoRA（rank 4）"]
N_SEEDS = 10                                 # 検証用のシード．上げ幅どうしの差を見るので本編（5）より増やす
DINO_NPZ = RESULTS / "c2_d11_opt_dino_val.npz"
DINO = "DINOv2（本編）"


def _fail(n, msg):
    raise RuntimeError(f"TODO {n}：{msg}")


def _check_body(name):
    if name not in BODIES:
        raise ValueError(f"BODY は {list(BODIES)} のどれか（いまは {name!r}）")


# ---------------------------------------------------------------- 本体と写真
class SplitAttention(nn.Module):
    """torchvision の nn.MultiheadAttention（q・k・v を 1 つの表で作る）を，q_proj・k_proj・v_proj・out_proj に分けたもの．
    重みはそのまま分けて入れ直すので，出力は元と同じ．"""

    def __init__(self, mha):
        super().__init__()
        e, self.h = mha.embed_dim, mha.num_heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(e, e) for _ in range(4))
        with torch.no_grad():
            for i, lin in enumerate((self.q_proj, self.k_proj, self.v_proj)):
                lin.weight.copy_(mha.in_proj_weight[i * e:(i + 1) * e])
                lin.bias.copy_(mha.in_proj_bias[i * e:(i + 1) * e])
            self.out_proj.weight.copy_(mha.out_proj.weight)
            self.out_proj.bias.copy_(mha.out_proj.bias)

    def forward(self, query, key=None, value=None, need_weights=False, **kwargs):
        b, n, e = query.shape
        split = lambda t: t.view(b, n, self.h, e // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(split(self.q_proj(query)), split(self.k_proj(query)), split(self.v_proj(query)))
        return self.out_proj(out.transpose(1, 2).reshape(b, n, e)), None


def _vit_b():
    from torchvision import models
    m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    m.heads.head = nn.Identity()
    for layer in m.encoder.layers:
        layer.self_attention = SplitAttention(layer.self_attention)
    return m


@torch.no_grad()
def check_split(n=2, seed=0):
    """分けた ViT-B と元の ViT-B の出力の差（最大）を返す．"""
    from torchvision import models
    ref = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1).eval()
    ref.heads.head = nn.Identity()
    x = torch.randn(n, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(seed))
    return (base_model("ViT-B")(x) - ref(x)).abs().max().item()


_BASE = {}


def base_model(name):
    """凍結した本体（CPU）．出力は 768 個の数（写真 1 枚の特徴）．方法ごと・シードごとに，ここからコピーして使う．"""
    _check_body(name)
    if name not in _BASE:
        if name == "ViT-B":
            m = _vit_b()
        else:
            from transformers import AutoModel
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            m = AutoModel.from_pretrained("google/siglip2-base-patch16-224").vision_model
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        _BASE[name] = m
    return _BASE[name]


def _feat(name, model, x):
    """写真 → 特徴（枚数 × 768）．peft で LoRA を足したモデルでも同じに呼ぶ．"""
    return model(x) if name == "ViT-B" else model(pixel_values=x).pooler_output


def layer_names(name):
    """第1層の中の部品の名前と形（Linear なら入力 → 出力）．LoRA を足す所を選ぶために見る．"""
    m = base_model(name)
    out = []
    for n, mod in m.named_modules():
        if n.startswith(LAYER0[name]) and n.count(".") == LAYER0[name].count("."):
            short = n[len(LAYER0[name]):]
            if isinstance(mod, nn.Linear):
                out.append(f"  {short:24s} Linear {mod.in_features} → {mod.out_features}")
            elif not isinstance(mod, (nn.Dropout, nn.Identity)):
                out.append(f"  {short:24s} {type(mod).__name__}")
            for c, sub in mod.named_children():
                if isinstance(sub, nn.Linear) and short in ("self_attn", "self_attention", "mlp"):
                    out.append(f"  {short + '.' + c:24s} Linear {sub.in_features} → {sub.out_features}")
    return "\n".join(out)


_IMG = {}


def images(name, paths):
    """写真を本体に入れる形（枚数 × 3 × 224 × 224）にする．色のそろえ方は本体ごとに違う．"""
    _check_body(name)
    key = (name, tuple(str(p) for p in paths))
    if key not in _IMG:
        from torchvision import transforms
        from .c2data import open_image
        mean, std = BODIES[name][1]
        tf = transforms.Compose([transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(),
                                 transforms.Normalize(mean, std)])
        _IMG[key] = torch.stack([tf(open_image(p)) for p in paths])
    return _IMG[key]


_FEAT = {}


@torch.no_grad()
def _frozen_feats(name, x, device):
    """凍結の特徴は写真の束ごとに 1 回だけ計算する．"""
    key = (name, id(x))
    if key not in _FEAT:
        m = base_model(name).to(device)
        _FEAT[key] = torch.cat([_feat(name, m, x[i:i + 32].to(device)).cpu() for i in range(0, len(x), 32)])
        base_model(name).cpu()
    return _FEAT[key]


# ---------------------------------------------------------------- TODO 1：LoRA を足す所
def lora_count(name, config):
    from peft import get_peft_model
    m = get_peft_model(copy.deepcopy(base_model(name)), copy.deepcopy(config))
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return n, sum(p.numel() for p in base_model(name).parameters())


def check_t1(config, name):
    from peft import LoraConfig
    if not isinstance(config, LoraConfig):
        _fail(1, "LoraConfig(...) を作る（本編 演習1 問1 と同じ道具）")
    if config.r != R or config.lora_alpha != R:
        _fail(1, f"r と lora_alpha は {R}（本編の LoRA（rank 4）とそろえる）．いまは r={config.r}・lora_alpha={config.lora_alpha}")
    got = set(config.target_modules or [])
    if got != ANSWER:
        _fail(1, f"target_modules が {sorted(got)}．(2) の一覧の Attention の部品（Linear 768 → 768 の 4 つ）から，"
                 "本編と同じ q と v を作る 2 つの名前を選ぶ")
    n, total = lora_count(name, config)
    print(f"🎉 TODO 1 クリア！ {name} に LoRA を足す所：{sorted(got)}")
    print(f"  LoRA で学習する数 {n:,}（{name} 全体 {total:,} の {n / total * 100:.2f}%）")
    return n



# ---------------------------------------------------------------- 学習（本編と同じ形）
def run(name, method, config, x_fit, y_fit, x_test, y_test, seed, device, i_fit=None, i_test=None):
    """1 つの方法を 1 シードで学習し，(正解率 %, 写真ごとの当たり外れ, 秒, 学習する数) を返す．"""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    i_fit = np.arange(len(x_fit)) if i_fit is None else np.asarray(i_fit)
    i_test = np.arange(len(x_test)) if i_test is None else np.asarray(i_test)
    if method == "凍結":
        body = None
        f_fit, f_test = _frozen_feats(name, x_fit, device)[i_fit], _frozen_feats(name, x_test, device)[i_test]
    else:
        from peft import get_peft_model
        body = get_peft_model(copy.deepcopy(base_model(name)), copy.deepcopy(config)).to(device)
        f_fit, f_test = x_fit[i_fit], x_test[i_test]
    y_fit, y_test = np.asarray(y_fit)[i_fit], np.asarray(y_test)[i_test]
    head = nn.Linear(768, int(max(y_fit.max(), y_test.max())) + 1)
    torch.manual_seed(seed)
    head.reset_parameters()
    head.to(device)
    groups = [{"params": head.parameters(), "lr": LR_HEAD}]
    n_train = sum(p.numel() for p in head.parameters())
    if body is not None:
        ps = [p for p in body.parameters() if p.requires_grad]
        n_train += sum(p.numel() for p in ps)
        groups.append({"params": ps, "lr": LR_BODY["LoRA"]})
    fwd = (lambda xb: xb) if body is None else (lambda xb: _feat(name, body, xb))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    y = torch.as_tensor(y_fit, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        if body is not None:
            body.train()
        for idx in torch.randperm(len(y), generator=g).split(BATCH):
            opt.zero_grad()
            nn.functional.cross_entropy(head(fwd(f_fit[idx].to(device))), y[idx].to(device)).backward()
            opt.step()
    if body is not None:
        body.eval()
    with torch.no_grad():
        pred = torch.cat([head(fwd(f_test[i:i + 32].to(device))).argmax(1).cpu() for i in range(0, len(f_test), 32)]).numpy()
    correct = pred == y_test
    if body is not None:
        del body
        if torch.device(device).type == "mps":
            torch.mps.empty_cache()
    return float(correct.mean() * 100), correct, time.perf_counter() - t0, n_train


def compare_val(name, config, y_tr, x_tr, device, seeds=None):
    """本編と同じ検証用（同じシード → 同じ写真）で，凍結と LoRA（rank 4）を N_SEEDS シードずつ．(表, 方法 → 当たり外れ) を返す．"""
    import pandas as pd
    from .c2transfer import split_val
    seeds = range(N_SEEDS) if seeds is None else seeds
    rows, hits = [], {}
    for method in METHODS:
        hits[method] = []
        for seed in seeds:
            fit, val = split_val(y_tr, seed)
            acc, c, sec, n = run(name, method, config, x_tr, y_tr, x_tr, y_tr, seed, device, fit, val)
            rows.append({"本体": name, "方法": method, "シード": seed, "検証用の正解率": acc, "秒": sec, "学習する数": n})
            hits[method].append(c)
            print(f"  {name} {method:10s} シード {seed}：検証用 {acc:5.1f}%（{sec:5.1f} 秒）", flush=True)
        hits[method] = np.array(hits[method], dtype=float)
    return pd.DataFrame(rows), hits


def test_runs(name, method, config, x_tr, y_tr, x_ev, y_ev, device, seeds=range(5)):   # テスト（評価）用は本編と同じ 5 シード
    """学習用すべてで学習し，テスト（評価）用を測る（5 シード）．当たり外れ（シード × 枚数）を返す．"""
    out = []
    for seed in seeds:
        acc, c, sec, _ = run(name, method, config, x_tr, y_tr, x_ev, y_ev, seed, device)
        out.append(c.astype(float))
        print(f"  {name} {method} シード {seed}：テスト（評価）用 {acc:5.1f}%（{sec:5.1f} 秒）", flush=True)
    return np.array(out)


def load_dino_val(paths, y_tr, device):
    """DINOv2 の検証用の当たり外れ（凍結・LoRA（rank 4）・N_SEEDS シード × 枚数）．
    シード 0〜4 は本編 演習1 の記録を読み，5 から後は本編と同じ関数で足す（results/c2_d11_opt_dino_val.npz に残す）．"""
    from peft import LoraConfig
    from . import c2lora
    if not VAL_NPZ.exists():
        raise FileNotFoundError("results/c2_d11_val.npz がありません．本編の演習1 を (4) まで実行してから")
    z = np.load(VAL_NPZ)
    miss = [m for m in METHODS if m not in z.files]
    if miss:
        raise KeyError(f"本編 演習1 の記録に {miss} がない．演習1 を (4) から実行し直す")
    main = {m: z[m].astype(float) for m in METHODS}
    if DINO_NPZ.exists():
        old = np.load(DINO_NPZ)
        if all(m in old.files and old[m].shape[0] == N_SEEDS and np.array_equal(old[m][:len(main[m])], main[m]) for m in METHODS):
            return {m: old[m].astype(float) for m in METHODS}
    n0 = len(main[METHODS[0]])
    print(f"DINOv2 のシード {n0}〜{N_SEEDS - 1} を足す（本編はシード 0〜{n0 - 1}）", flush=True)
    cfg = lambda r: LoraConfig(r=r, lora_alpha=r, target_modules=c2lora.targets())
    _, more = c2lora.compare_val(METHODS, y_tr, c2lora.images(paths), device, cfg, seeds=range(n0, N_SEEDS))
    out = {m: np.vstack([main[m], more[m]]) for m in METHODS}
    np.savez(DINO_NPZ, **out)
    return out


def load_dino_test():
    """本編 演習1 のテスト（評価）用：(選んだ方法, 当たり外れ（シード × 枚数）)．"""
    import pandas as pd
    path, npy = RESULTS / "c2_d11_ex1.csv", RESULTS / "c2_d11_correct.npy"
    if not (path.exists() and npy.exists()):
        raise FileNotFoundError("本編の記録（results/c2_d11_ex1.csv・c2_d11_correct.npy）がありません．演習1 を (6) まで実行してから")
    d = pd.read_csv(path)
    return d[d.metric_name == "eval_acc"].condition.iloc[-1], np.load(npy)


def judge_val(diff, sd):
    """検証用の判定（c2eval.judge と同じ基準．決めきれないときの言い方だけ検証用に合わせる）．"""
    from .c2eval import judge
    j = judge(diff, sd)
    j["判定"] = j["判定"].replace("いまのテスト（評価）用の枚数では決めきれない", "検証用の枚数とシードでは決めきれない")
    return j


def boot_sd_paired(d, n=2000, seed=0):
    """シードの平均の SD．d は（シード × 検証用の枚数）の差（例：上げ幅どうしの差）．
    同じシード・同じ写真の当たり外れは組のまま，シードを選び直し，各シードの中で写真を選び直す．"""
    d = np.atleast_2d(np.asarray(d, dtype=float))
    s, k = d.shape
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, s, size=(n, s))
    cols = rng.integers(0, k, size=(n, s, k))
    return float((d[rows[:, :, None], cols].mean((1, 2)) * 100).std(ddof=1))


# ---------------------------------------------------------------- 確認コード・図
def check_setup(student_id, name):
    """(0) の設定を確かめる．学籍番号（半角英数字）と本体の名前．"""
    import re
    sid = str(student_id).strip().lower()
    if not re.fullmatch(r"[0-9a-z]{6,12}", sid):
        raise ValueError("STUDENT_ID に自分の学籍番号（半角英数字）を入れる")
    if name not in BODIES:
        raise ValueError(f"BODY は {' か '.join(BODIES)}（いまは {name!r}）")
    return sid


def check_code(student_id, name, hits):
    """学籍番号・本体・検証用の当たり外れから 6 文字の確認コードを作る（スライドに書く）．"""
    text = check_setup(student_id, name) + "|" + name + "|" + "|".join("".join(map(str, hits[m].astype(int).ravel())) for m in METHODS)
    return hashlib.sha256(text.encode()).hexdigest()[:6].upper()


def plot_gain(gains, path):
    """本体ごとの「LoRA − 凍結」（検証用・ポイント）．棒＝シードの平均，点＝1 シード．"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for i, (name, g) in enumerate(gains.items()):
        ax.bar(i, g.mean(), color="tab:orange" if i else "tab:blue", alpha=0.6)
        ax.scatter(i + np.linspace(-0.2, 0.2, len(g)), g, color="dimgray", zorder=3, s=18)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(gains)), list(gains))
    ax.set_ylabel("LoRA − 凍結（検証用・ポイント）")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()

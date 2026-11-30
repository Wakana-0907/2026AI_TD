"""第8回：SigLIP2 によるゼロショット分類（学習せず，ラベル文だけで分類する）．

    from common.zeroshot import load, predict
    model, proc = load(device)
    probs = predict(model, proc, ["ペンの写真", "消しゴムの写真"], images, device)   # 写真 × ラベル文
"""
import warnings

import numpy as np
import torch

MODEL_ID = "google/siglip2-base-patch16-224"   # 約 1.4GB．setup/download_weights.py で先に落とす
BATCH = 16


def load(device):
    from transformers import AutoModel, AutoProcessor
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()   # 設定ファイルの無害な警告（bos_token_id など）を出さない
    warnings.filterwarnings("ignore", category=UserWarning)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    return model, AutoProcessor.from_pretrained(MODEL_ID)


def check_labels(texts, n_class, name):
    if not (isinstance(texts, (list, tuple)) and len(texts) == n_class):
        raise ValueError(f"{name}：クラスの数（{n_class}）と同じ数の文を [ ] に並べる（いまは {len(texts) if isinstance(texts, (list, tuple)) else '形が違う'}）")
    if any(not isinstance(t, str) or not t.strip() or t.strip() == "..." for t in texts):
        raise ValueError(f"{name}：空の文や「...」が残っている")
    if len(set(texts)) < n_class:
        raise ValueError(f"{name}：同じ文が 2 つ以上ある．クラスごとに違う文にする")


@torch.no_grad()
def predict(model, proc, texts, images, device):
    """写真ごとに，各ラベル文に当てはまる確率（0〜1）を返す．形は（写真の枚数, 文の数）．"""
    out = []
    for i in range(0, len(images), BATCH):
        inp = proc(text=[t.lower() for t in texts], images=images[i:i + BATCH], padding="max_length", max_length=64,
                   truncation=True, return_tensors="pt").to(device)   # 小文字で学習したモデル（大文字だと崩れることがある）
        out.append(torch.sigmoid(model(**inp).logits_per_image).float().cpu())   # SigLIP は文ごとに 0〜1（合計は 1 にならない）
    return torch.cat(out).numpy() if out else np.zeros((0, len(texts)))

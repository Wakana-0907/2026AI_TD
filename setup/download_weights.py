#!/usr/bin/env python3
"""学習済みの重みを先にダウンロードして確かめる（自宅など速い回線で実行する）．

  python setup/download_weights.py          # 第5回の分＋Ⅱ第8回からの分（合計 約 1.9GB）

2 回目からはキャッシュ（~/.cache/torch/・~/.cache/huggingface/）にあるものを使う（ダウンロードしない）．
"""
import time
import warnings

from torchvision import models

HF_MODELS = [("SigLIP2", "google/siglip2-base-patch16-224", "1.4GB・第8回 演習2"),
             ("DINOv2-small", "facebook/dinov2-small", "88MB・第8回 演習1")]


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    for name, fn, weights in [("ResNet18", models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
                              ("ViT-B/16", models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1)]:
        t0 = time.perf_counter()
        print(f"  {name:12s} OK｜パラメータ {count(fn(weights=weights)):,}｜{time.perf_counter() - t0:.0f} 秒")
    try:
        from transformers import AutoModel, AutoProcessor
        from transformers.utils import logging as hf_logging
    except ImportError:
        raise SystemExit("transformers がありません．uv pip install -r requirements.txt を実行してからもう一度")
    hf_logging.set_verbosity_error()
    for name, mid, note in HF_MODELS:
        t0 = time.perf_counter()
        print(f"  {name:12s} ダウンロード中（{note}）…", flush=True)
        net = AutoModel.from_pretrained(mid)
        AutoProcessor.from_pretrained(mid)
        print(f"  {name:12s} OK｜パラメータ {count(net):,}｜{time.perf_counter() - t0:.0f} 秒")
    print("→ 学習済みの重みがそろいました")

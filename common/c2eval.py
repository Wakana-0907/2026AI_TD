"""Ⅱ（第8回〜）：差の判定・考察の数値の点検・モデルカード．

差 ÷ 標準偏差 の標準偏差には，評価する写真の選び方によるぶれ（ブートストラップ）を入れる．
評価用 30 枚（1 クラス 10 枚）では，写真を入れ替えるだけで正解率が 10 ポイント動いた（教員の検証）．
第8回（ゼロショット）は学習しないので，写真のぶれだけ．第9回からは写真とシードを同時に選び直して 1 つにまとめる．
"""
import numpy as np

from . import RESULTS
from .mydata import verdict

N_BOOT = 2000
CARD = RESULTS / "c2_model_card.md"
CARD_TITLES = {1: "用途とデータ", 2: "候補モデル", 3: "何を見ているか", 4: "学習のしかた",
               5: "調整と楽観の差", 6: "動く条件", 7: "限界と失敗例"}


def boot_sd(correct_a, correct_b=None, n=N_BOOT, seed=0):
    """評価用の写真を復元抽出で選び直して正解率（%）を n 回計算し，その標準偏差を返す．
    correct_b を渡すと，同じ写真で比べた 2 条件の「差」の標準偏差を返す（対応のある比較）．"""
    a = np.asarray(correct_a, dtype=float)
    b = None if correct_b is None else np.asarray(correct_b, dtype=float)
    if b is not None and len(a) != len(b):
        raise ValueError("2 つの条件は同じ評価用の写真で比べる（枚数が違う）")
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    vals = a[idx].mean(1) * 100 if b is None else (a[idx] - b[idx]).mean(1) * 100
    return float(vals.std(ddof=1))


def judge(diff, sd):
    """差（ポイント）を標準偏差で割って判定する．"""
    if sd == 0:
        return {"SD": 0.0, "差÷SD": float("nan"),
                "判定": "差なし（どの写真でも同じ答え）" if diff == 0 else "判定できない（評価用を増やす）"}
    ratio = abs(diff) / sd
    v = verdict(ratio).replace("回数を増やして確かめる", "評価用の写真を増やすとはっきりする")   # Ⅱのぶれは写真の選び方
    return {"SD": sd, "差÷SD": ratio, "判定": v}


def evidence_check(answers, *tables, min_chars=40):
    """考察に，自分の表の小数の値（例 91.7）が 1 つ以上そのまま入っているかを確かめる．
    枚数や「2 以上」のような，結果を見なくても書ける整数は数えない．"""
    import re
    import unicodedata
    nums = set()
    for t in tables:
        nums |= {f"{v:.1f}" for v in t.select_dtypes("number").to_numpy().ravel() if v == v}
    wrong = []
    for name, text in answers.items():
        text = unicodedata.normalize("NFKC", text or "").strip()   # 全角の数字も数える
        cited = sorted(set(re.findall(r"\d+\.\d", text)) & nums)
        if len(text) < min_chars:
            wrong.append(f"{name}：{min_chars} 文字以上で書く（いまは {len(text)} 文字）")
        elif not cited:
            wrong.append(f"{name}：自分の表の小数の値（例 91.7）を 1 つ以上，表のとおりに入れて根拠にする")
        else:
            print(f"{name} OK：引用した数値 {', '.join(cited)}")
    if wrong:
        raise RuntimeError("　".join(wrong))


def card_write(no, text):
    """モデルカード（results/c2_model_card.md）の第 no 節を書く．同じ節は上書きする．"""
    if no not in CARD_TITLES:
        raise ValueError(f"節の番号は 1〜{len(CARD_TITLES)}")
    sections = {}
    if CARD.exists():
        cur = None
        for line in CARD.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                cur = int(line[3:].split(".")[0])
                sections[cur] = []
            elif cur is not None:
                sections[cur].append(line)
    sections[no] = [text.strip(), ""]
    out = ["# モデルカード", ""]
    for k in sorted(sections):
        out += [f"## {k}. {CARD_TITLES[k]}", *sections[k]]
    RESULTS.mkdir(parents=True, exist_ok=True)
    CARD.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    print(f"→ {CARD} の第 {no} 節「{CARD_TITLES[no]}」を書いた")

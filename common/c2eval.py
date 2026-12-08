"""Ⅱ（第8回〜）：差の判定・考察の数値の点検・モデルカード．

差 ÷ 標準偏差 の標準偏差には，テスト（評価）用の写真の選び方によるぶれ（ブートストラップ）を入れる．
テスト（評価）用 30 枚（1 クラス 10 枚）では，写真を入れ替えるだけで正解率が 10 ポイント動いた（教員の検証）．
第8回（ゼロショット）は学習しないので，写真のぶれだけ（boot_sd）．第9回からは写真とシードを同時に選び直して 1 つにまとめる（boot_sd_seeds）．
"""
import numpy as np

from . import RESULTS
from .mydata import verdict

N_BOOT = 2000
CARD = RESULTS / "c2_model_card.md"
CARD_TITLES = {1: "用途とデータ", 2: "候補モデル", 3: "何を見ているか", 4: "学習のしかた",
               5: "調整と楽観の差", 6: "動く条件", 7: "限界と失敗例"}


def boot_sd(correct_a, correct_b=None, n=N_BOOT, seed=0):
    """テスト（評価）用の写真を復元抽出で選び直して正解率（%）を n 回計算し，その標準偏差を返す．
    correct_b を渡すと，同じ写真で比べた 2 条件の「差」の標準偏差を返す（対応のある比較）．"""
    a = np.asarray(correct_a, dtype=float)
    b = None if correct_b is None else np.asarray(correct_b, dtype=float)
    if b is not None and len(a) != len(b):
        raise ValueError("2 つの条件は同じテスト（評価）用の写真で比べる（枚数が違う）")
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    vals = a[idx].mean(1) * 100 if b is None else (a[idx] - b[idx]).mean(1) * 100
    return float(vals.std(ddof=1))


def boot_sd_seeds(correct_a, correct_b=None, n=N_BOOT, seed=0):
    """第9回から：写真とシードを同時に選び直したときの正解率（%）の標準偏差．
    correct_a は（シード × テスト（評価）用の写真）の当たり外れ．correct_b（写真ごとの当たり外れ，または同じ形）を渡すと，
    同じ写真で比べた「a − b」の差の標準偏差を返す．"""
    a = np.atleast_2d(np.asarray(correct_a, dtype=float))
    b = None if correct_b is None else np.atleast_2d(np.asarray(correct_b, dtype=float))
    if b is not None and a.shape[1] != b.shape[1]:
        raise ValueError("2 つの条件は同じテスト（評価）用の写真で比べる（枚数が違う）")
    rng = np.random.default_rng(seed)
    photos = rng.integers(0, a.shape[1], size=(n, a.shape[1]))
    sa = rng.integers(0, len(a), size=n)
    vals = a[sa[:, None], photos].mean(1)
    if b is not None:
        sb = rng.integers(0, len(b), size=n)
        vals = vals - b[sb[:, None], photos].mean(1)
    return float((vals * 100).std(ddof=1))


def judge(diff, sd):
    """差（ポイント）を標準偏差で割って判定する．"""
    if sd == 0:
        return {"SD": 0.0, "差÷SD": float("nan"),
                "判定": "差なし（どの写真でも同じ答え）" if diff == 0 else "判定できない（ぶれが 0）"}
    ratio = abs(diff) / sd
    v = verdict(ratio).replace("回数を増やして確かめる", "いまのテスト（評価）用の枚数では決めきれない")   # テスト（評価）用は第14回まで変えない
    return {"SD": sd, "差÷SD": ratio, "判定": v}


def evidence_check(answers, *tables, min_chars=40):
    """考察に，自分の表の小数の値（例 91.7）が 1 つ以上そのまま入っているかを確かめる．
    枚数や「2 以上」のような，結果を見なくても書ける整数は数えない．"""
    import re
    import unicodedata
    nums = set()
    for t in tables:
        vals = [v for v in t.select_dtypes("number").to_numpy().ravel() if v == v]
        vals += [abs(v) for v in vals]   # 「-3.0」と書いても，数字の部分（3.0）で照らし合わせる
        nums |= {f"{v:.1f}" for v in vals} | {f"{v:.2f}" for v in vals}   # 類似度（例 0.88）は小数 2 けた
    wrong = []
    for name, text in answers.items():
        text = unicodedata.normalize("NFKC", text or "").strip()   # 全角の数字も数える
        cited = sorted(set(re.findall(r"\d+\.\d+", text)) & nums)
        if len(text) < min_chars:
            wrong.append(f"{name}：{min_chars} 文字以上で書く（いまは {len(text)} 文字）")
        elif not cited:
            wrong.append(f"{name}：自分の表の小数の値（例 91.7）を 1 つ以上，表のとおりに入れて根拠にする")
        else:
            print(f"{name} OK：引用した数値 {', '.join(cited)}")
    if wrong:
        raise RuntimeError("　".join(wrong))


def load_baseline():
    """第8回 演習2 で記録した基準値を読む．
    (ラベル文の種類, 基準値＝テスト（評価）用の正解率 %, そのブートストラップ SD, 同じラベル文の学習用の正解率 %) を返す．"""
    import pandas as pd
    path = RESULTS / "c2_d8_ex2.csv"
    if not path.exists():
        raise FileNotFoundError("results/c2_d8_ex2.csv がありません．第8回 演習2 を (7) まで実行する")
    d8 = pd.read_csv(path)
    acc = d8[d8.metric_name == "baseline_acc"]
    sd = d8[d8.metric_name == "baseline_boot_sd"]
    if acc.empty or sd.empty:
        raise RuntimeError("第8回の基準値が記録されていません．第8回 演習2 を (7) まで実行する")
    name = acc.condition.iloc[-1]
    train = d8[(d8.metric_name == "train_acc") & (d8.condition == name)]
    train_acc = float(train.metric_value.iloc[-1]) if len(train) else float("nan")
    return name, float(acc.metric_value.iloc[-1]), float(sd.metric_value.iloc[-1]), train_acc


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

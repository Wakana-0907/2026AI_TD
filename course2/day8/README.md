# Ⅱ第8回：ゼロショット ― 自分の写真で学習せず、文だけで分類する

授業ページ：https://rnmuds.github.io/2026AI_TD2/aitd2_week_8.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day8 common setup requirements.txt .gitignore
source .venv/bin/activate
uv pip install -r requirements.txt     # Ⅱで使うライブラリ（約 500MB）
python setup/download_weights.py       # SigLIP2（演習2）・DINOv2（演習1）ほか 計 約 1.9GB
code .
```

**事前課題**：写真は `assets/c2photos/train/<クラス名>/`（1 クラス 40 枚）と 評価用（テスト用）は `assets/c2photos/eval/<クラス名>/`（20 枚・別の部屋と照明）に入れる．3 クラス．最低 学習用 20・評価用 10 枚．自分で撮った写真だけを使う（ネットの画像は使わない）．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：DINOv2 で学習用と評価用のすべての組の似ている度合い（コサイン類似度）を計算し（コードを 1 行書く），評価用の写真ごとに一番似ている組の上位 8 組を目で見て，点検表を書く．問題があれば撮り直し，評価用の写真の一覧を記録する（第14回まで変えない） |
| `ex2.ipynb` | 演習2：ラベル文を 3 通り書き，学習用で正解率を出して（コードを 1 行書く）1 つ選ぶ．選んだ文で評価用を 1 回だけ測り，基準値にする |


## 提出（全員が個人で）

Open-LMS の「第8回 課題提出」へ `c2_d8_slides.pdf`（スライド 4 枚：問い・結果・判断・質疑応答）・`ex1.ipynb`・`ex2.ipynb` の 3 つ．

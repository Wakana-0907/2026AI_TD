# Ⅱ第10回：Attention ― 1 行ずつ組み立て、本物の DINOv2 を再現する

授業ページ：https://rnmuds.github.io/2026AI_TD2/aitd2_week_10.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day10 common setup
source .venv/bin/activate
code .
```

演習2 の問10・11 は，第8回で決めた自分のテスト（評価）用の写真（`assets/c2data/`）と DINOv2（第8回にダウンロード済み）を使う．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：問1〜6．5 語の文「ねこ が さかな を たべた」で，内積 → softmax → 重み付き平均 → √d → 行列で全部（PyTorch 公式と照合）→ 語順 |
| `ex2.ipynb` | 演習2：問7〜11．Q・K・V → マスク → マルチヘッド → パッチ → 本物の DINOv2 の Attention を自分の 1 行で再現し，自分の写真の Attention マップを描く → ぼかして確かめる（Attention の上位 1/4 とランダムな 1/4）→ 考察 |
| `opt_punch.ipynb` | オプション課題（任意）：3 人以上のチームで，スマートフォン 1 台の加速度から誰のパンチかを当てる．記録は phyphox．計測を 1 つずつテスト（評価）用にして kNN と Transformer を比べる．期限 12/15（火）13:10・[提出先](https://musashino-u.myopenlms.net/mod/assign/view.php?id=56510) |

1 問は 1〜2 行．書いて実行すると，その場で答え合わせをする（正解なら 🎉 と進み具合が出る）．

## 提出（全員が個人で）

Open-LMS の[「第10回 課題提出」](https://musashino-u.myopenlms.net/mod/assign/view.php?id=56476)（期限 12/15（火）13:10）へ `AI_TD2_学籍番号_氏名.pdf`（これまでの全部＋今日の 1 枚＋「知識の受け継ぎ」の 1 枚．Google スライドからダウンロードした名前のまま）・`ex1.ipynb`・`ex2.ipynb` の 3 つ．

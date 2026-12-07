# Ⅱ第9回：転移学習 ― CNN と Transformer を借りて、基準値を超える

授業ページ：https://rnmuds.github.io/2026AI_TD2/aitd2_week_9.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day9 common setup
source .venv/bin/activate
python setup/download_weights.py       # ViT-B・DINOv2 があれば数秒
code .
```

第8回の `results/c2_split.csv`（テスト（評価）用の一覧）と `results/c2_d8_ex2.csv`（基準値）を使う．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：ResNet18・ViT-B・DINOv2 を凍結して最後の層だけ学習（1 行書く）．検証用で 1 つ選び，選んだモデルだけをテスト（評価）用で測って基準値と比べる |
| `ex2.ipynb` | 演習2：kNN（1 行書く）で，最後の層の学習の効果とリークを確かめる → 考察 |
| `opt_music.ipynb` | オプション課題（任意・加点）：楽譜（MIDI）をピアノロールの画像にして作曲家を当てる．機械学習と比べる |

## 提出（全員が個人で）

Open-LMS の[「第9回 課題提出」](https://musashino-u.myopenlms.net/mod/assign/view.php?id=55329)（期限 12/8（火）13:10）へ `c2_d9_slides.pdf`（第8回の4枚＋今日の4枚）・`ex1.ipynb`・`ex2.ipynb` の 3 つ．

## オプション課題：楽譜も画像になる（任意・加点）

| 項目 | 内容 |
|---|---|
| データ | MAESTRO v3（Google Magenta・CC BY-NC-SA 4.0）https://magenta.tensorflow.org/datasets/maestro |
| ダウンロード | https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip （約 60MB．`opt_music.ipynb` の (1) が `assets/data/maestro/` に自動で置く．自動で失敗したら，ブラウザで落として同じ場所に置く） |
| 準備 | `pip install pretty_midi`（MIDI を読むライブラリ．初回だけ） |
| 学籍番号 | (0) の `STUDENT_ID` に入れる．テスト（評価）用になる作品が一人ひとり変わる |
| 提出 | Open-LMS の[「第9回 オプション課題 提出（任意）」](https://musashino-u.myopenlms.net/mod/assign/view.php?id=55357)（標準課題とは別・期限 12/8（火）13:10）へ `opt_music.ipynb` と `c2_d9_opt_slide.pdf`（スライド 1 枚・確認コード入り） |

# Ⅱ第11回：LoRA ― 大きな本体は固定し，小さな差分（アダプタ）だけを学習する（冒頭：第10回のふりかえり）

授業ページ：https://rnmuds.github.io/2026AI_TD2/aitd2_week_11.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day11 common setup
source .venv/bin/activate
code .
```

第8回の写真（`assets/c2data/`）と DINOv2（第8回にダウンロード済み）を使う．peft は第8回に入れてある（`pip install -r requirements.txt`）．

## 冒頭（40分）：第10回のふりかえり

ViT の Self-Attention の仕組み・流れを，絵だけのスライドを 1 枚ずつ交代して自分の言葉で説明する（第10回にアナウンスした課題．何も読まずに 1 枚 1 分）．第10回の Attention マップのスライドを開いておく．流れは授業ページの「冒頭」を見る．続けて，第10回の Attention マップの結果を 1 人ずつ説明し，グループで共通点・相違点をまとめてレポート（`c2_d11_report.pdf`）に書く．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：問1〜3．LoRA の設定 → LoRA の 1 行を peft と照合 → 学習する数 → 凍結・LoRA（rank 4）・最後の2層を検証用で比べる（5 シード）→ 選んだ方法をテスト（評価）用で測り，凍結と比べる |
| `ex2.ipynb` | 演習2：問4．LoRA が変えた量 ΔW の rank → rank 4 と 16 を検証用で比べる → LoRA で学習した後の Attention マップを第10回と比べる → 考察 |
| `opt_lora.ipynb` | オプション課題（任意）：本体を ViT-B か SigLIP2 に替えて，本編と同じ q・v に LoRA（rank 4）を足し，凍結と比べる（10 シード・検証用）．上げ幅（LoRA − 凍結）を本編の DINOv2 と比べる．先に演習1 を最後まで．スライド `c2_d11_opt_slide.pdf`（1 枚・確認コードを書く）．期限 12/22（火）13:10・[提出先](https://musashino-u.myopenlms.net/mod/assign/view.php?id=58093) |

## 提出（全員が個人で）

Open-LMS の[「第11回 課題提出」](https://musashino-u.myopenlms.net/mod/assign/view.php?id=58092)（期限 12/22（火）13:10）へ `AI_TD2_学籍番号_氏名.pdf`（第8〜10回の分＋今日の 3 枚．Google スライドからダウンロードした名前のまま）・`ex1.ipynb`・`ex2.ipynb`・`c2_d11_report.pdf`（冒頭②のレポート）・`c2_d11_explain.pdf`（Self-Attention と LoRA の説明で，自分が分からなかった所・あいまいだった所だけをまとめたスライド．枚数は自由）の 5 つ．

グループメンバーの評価：[「第11回 グループメンバーの評価」](https://musashino-u.myopenlms.net/mod/questionnaire/view.php?id=58095)（期限 12/16（水）23:59）

# Ⅱ第12回：ハイパーパラメータ ― MLflow に記録して，自分で選ぶ（冒頭：第11回のふりかえり）

授業ページ：https://rnmuds.github.io/2026AI_TD2/aitd2_week_12.html

## 準備（最初に）

```bash
cd ~/AI_TD
git fetch origin
git checkout origin/main -- course2/day12 common setup
source .venv/bin/activate
python -c "import mlflow; print(mlflow.__version__)"   # 3 以上なら OK．エラーなら pip install -r requirements.txt
code .
```

第8回の写真（`assets/c2data/`）と DINOv2 を使う．ex1.ipynb の (1) で写真を DINOv2 に 1 回だけ通す（1 分ほど）．

## 冒頭（30分）：第11回のふりかえり

① LoRA 入門の絵とヒントのスライド（授業ページ）を 1 人 1 枚ずつ説明し，全員が LoRA を 1 文で言う．② 第11回の結果（凍結・LoRA・最後の2層）を 1 人 2 分で見せ合う．

## ファイル

| ファイル | 使う場面 |
|---|---|
| `ex1.ipynb` | 演習1：問1〜3．最適化手法の if/elif（コードテンプレート⑨）→ 比べる設定と値を自分で決める → 見本を見てから，for 文で回して MLflow に log_param・log_metric（コードテンプレート⑩）→ `mlflow ui` で比べる → 2 回目の設定 → 100 エポックまで続けて順位が変わるかを確かめる |
| `ex2.ipynb` | 演習2：問4〜5．MLflow から表を読み，検証用で選ぶ → 初期設定との差÷SD → 一番を選ぶと高めに出る体験 → 新しいシードで回し直す（楽観の差）→ テスト（評価）用で 1 回 → モデルを登録 → 考察（差の大きさと確かさ） |
| `opt_optimizer.ipynb` | オプション課題（任意）：最適化手法を発明する．AI が見つけた手法 Lion を自分で書く → 部品を組み合わせて自分のレシピを作る → Optuna に 100 個試させる → MLflow の画面を見て範囲を絞る → 調整した Adam と戦わせ，発見カードを作る．スライド `c2_d12_opt_slide.pdf`（1 枚） |

## MLflow の画面

新しいターミナルで，AI_TD の一番上のフォルダから：

```bash
source .venv/bin/activate
mlflow ui --backend-store-uri sqlite:///results/c2_d12_mlflow.db
```

- `http://127.0.0.1:5000` を開く（使用中なら `--port 5001`）．左上の **Model training** を押し，右の Assistant は × で閉じる
- 終わったら `Control + C`
- 教科書との違い：記録先は `sqlite:///…/c2_d12_mlflow.db`（MLflow 3.18 は教科書の `mlruns` フォルダへの記録をエラーで止める）

## 提出（全員が個人で）

Open-LMS の「第12回 課題提出」（期限：第13回の授業開始 13:10）へ `AI_TD2_学籍番号_氏名.pdf`（第8〜11回の分＋今日の 3 枚）・`ex1.ipynb`・`ex2.ipynb` の 3 つ．

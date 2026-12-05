# チャート分析AI.ver1（毎朝の自動判定）

家計簿アプリとは別の、個人用の株式売買シグナル。
GitHub Actions が東証の営業日の朝6:40ごろに `daily_signal.py` を実行し、判定をスマホに通知する。
注文は通知を見て自分で出す（寄りの9:00まで）。PCはつけておかなくてよい。

## 対象とルール
- 銘柄：日経平均ブル2倍上場投信（1579）。1玉＝100口
- 最初に1玉持っておく。BUY→2玉、SELL→1玉、強いSELL→0玉に、毎朝の寄成で合わせる
- 予測しているのは「次の営業日の寄りで買い → その次の営業日の寄りで売る」リターン

## 通知の受け取り（最初に1回だけ）
1. スマホに ntfy アプリを入れ、トピックを購読する（トピック名は他人に推測されにくいものにする）
2. GitHub の Settings → Secrets and variables → Actions → New repository secret で
   名前 `NTFY_TOPIC`、値にトピック名を登録する
3. Actions → 「チャート分析AI 毎朝の判定」→ Run workflow で試しに実行し、通知が届くか確かめる
   （休場日は何もしないので、試すのは平日に）

## 注文（楽天証券の場合）
- 手数料コースを「ゼロコース」にし、注文時に「SOR有効」にチェック
- 通知のタイトル（例：「BUY：寄りで1玉（100口） 買う（寄成）」）のとおりに寄成で注文する
- 通知と違う注文をしたら、`results/forward_log_1579.csv` の最新行の `target_lots` を実際の玉数に直す
  （次の日の「今の玉数」はこの列から決まる）

## ファイル
- `daily_signal.py` … 判定の本体（PCの「チャート分析AI.ver1」と同じもの）
- `single_stock_model.py`, `indicators.py` … 特徴量の計算とデータ取得
- `notify.py` … 休場日の判定、実行、通知
- `results/forward_log_1579.csv` … 毎朝の判定と答え合わせの記録（Actions が自動でコミット）
- `../.github/workflows/chart-ai.yml` … 毎朝の実行の設定

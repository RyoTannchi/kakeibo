"""
1銘柄集中・短期投資の期待値モデル（日本株 / 日足 / テクニカルのみ）
======================================================================

条件
  t日の終値まで（夜）のデータで予測
  → t+1日の「寄り付き」で買い
  → 1週間後（5営業日後）の寄り付きで売り   ※ --exit-at close で引け売りにも変更可
  このトレードの「コスト込みの期待リターン」をモデルが直接出力し、
  プラスなら BUY（買う）、マイナスなら SELL（持っていれば売る／持っていなければ買わない）と判定する。

パイプライン
  1. 対象銘柄 + 日経平均の日足を取得（yfinance / デモ用合成データ）
  2. 特徴量：RSI・出来高・チャート形状（15個）＋地合い（日経平均）
  3. 目的変数：寄り付き買い → 5営業日後に売った場合のリターン（コスト控除後）
  4. ランダムフォレスト回帰で期待リターンを予測
     purged walk-forward で検証（未来の情報が混ざらないようにする）
  5. 「期待値がプラスと予測された日だけ買う」を1ポジションずつ実行するバックテスト
  6. 最新日の期待値（明日の寄りで買った場合）を出力
  7. 結果を results/ 以下にCSV保存

使い方
  pip install yfinance scikit-learn pandas numpy
  python single_stock_model.py --code 7203              # トヨタ
  python single_stock_model.py --code 7203 --hold 5     # 保有日数（営業日）
  python single_stock_model.py --code 7203 --min-ev 0.003   # 期待値+0.3%以上の日だけ買う
  python single_stock_model.py --code 7203 --model hgb  # ブースティングと比較
  python single_stock_model.py --code 7203 --model ridge --indicators   # リッジ回帰＋追加指標（2026/12の検証で一番良かった組み合わせ）
  python single_stock_model.py --code 7203 --tune       # ハイパーパラメータを探索（入れ子の交差検証）
  python single_stock_model.py --source demo            # 動作確認（合成データ）
  python single_stock_model.py --code 7203 --fetch-only # 株価をdata/7203.csvに保存するだけ
  python single_stock_model.py --code 7203,6758,8306 --fetch-only   # 複数銘柄をまとめて保存
  python single_stock_model.py --fetch-macro            # S&P500・SOX・VIX・ドル円をdata/macro.csvに保存
  python single_stock_model.py --code 7203 --source csv # 保存したCSVで検証（ネット不要）

出力（results/<銘柄>_<モデル>_<日時>/、Excelでそのまま開ける）
  forecast.csv     最新日の判定（BUY / SELL）と期待値
  signal_eval.csv  BUY / SELL それぞれの的中率と、その後1週間の平均値動き
  summary.csv      戦略ごとの成績（モデル / 毎回買う / ずっと保有）
  quintiles.csv    予測期待値の5分位ごとの、実際の平均リターン
  yearly.csv       年ごとの BUY / SELL の成績
  threshold.csv    買う基準（予測期待値の下限）ごとの成績
  trades.csv       モデル戦略のトレード一覧
  equity.csv       日次リターンと資産曲線
  predictions.csv  検証期間の毎日の予測期待値と実際のリターン
  importance.csv   特徴量の重要度（RFのみ）
  tuning.csv       （--tune のとき）検証期間ごとに選ばれた設定
  config.csv       実行時の設定
  ※ 割合はすべて小数（0.0028 = 0.28%）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)

# 特徴量は「RSI・出来高・チャート形状」＋地合いに絞る（無料データ＝日足だけで作れるもの）
FEATS = [
    # RSI
    "rsi14",          # RSI(14)
    "rsi_chg5",       # 5日前からのRSIの変化
    # 出来高
    "vol_ratio",      # 当日出来高 ÷ 20日平均出来高（出来高急増）
    "vol_trend",      # 5日平均出来高 ÷ 25日平均出来高（出来高の増減トレンド）
    "updown_vol10",   # 直近10日で、上げた日の出来高が占める割合
    # チャート形状
    "body",           # ローソク足の実体（終値−始値）÷ATR　＋なら陽線
    "upper_shadow",   # 上ヒゲの長さ ÷ATR
    "lower_shadow",   # 下ヒゲの長さ ÷ATR
    "dev_ma25",       # 25日移動平均線からの乖離率
    "ma5_25",         # 5日線と25日線の位置関係（＋なら5日線が上）
    "ma25_75",        # 25日線と75日線の位置関係
    "range_pos60",    # 60日間の高値〜安値のどこにいるか（0=安値、1=高値）
    "perfect_order",  # パーフェクトオーダー：+1=上昇（5日>25日>75日）、-1=下降、0=どちらでもない
    "po_days",        # 今のパーフェクトオーダーが何日続いているか（上昇は＋、下降は−、なしは0）
    "atr_pct",        # 値動きの大きさ（ATR÷終値）
    # 地合い
    "m_ret5",         # 日経平均の5日リターン
]
# 週足の特徴量（--weekly で追加）。週足は「その日までに確定した週」だけから作る（未来の情報を使わない）
WEEKLY_FEATS = [
    "w_rsi14",        # 週足RSI(14週)
    "w_dev_ma13",     # 13週移動平均からの乖離率
    "w_ma13_26",      # 13週線と26週線の位置関係
    "w_body",         # 週足の実体 ÷ 週足ATR(13週)
    "w_upper",        # 週足の上ヒゲ ÷ 週足ATR
    "w_lower",        # 週足の下ヒゲ ÷ 週足ATR
    "w_vol_ratio",    # 週の出来高 ÷ 13週平均
    "w_range_pos26",  # 26週の高値〜安値のどこにいるか
]
MODEL = "rf"


# ---------------------------------------------------------------- data
def load_yf(code, start):
    import yfinance as yf

    def one(sym):
        d = yf.download(sym, start=start, auto_adjust=True, progress=False)
        if d.empty:
            raise SystemExit(f"{sym} のデータを取得できませんでした（ネット接続・コードを確認）")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.columns = [c.lower() for c in d.columns]
        d.index = pd.to_datetime(d.index).tz_localize(None)
        return d[["open", "high", "low", "close", "volume"]]

    s = one(f"{code}.T")
    m = one("^N225")[["close"]].rename(columns={"close": "m_close"})
    s = s[(s["open"] > 0) & (s["volume"] > 0)]          # 売買不成立の日を除外
    return s.join(m, how="left").ffill().dropna()


# 海外市場（--fetch-macro で data/macro.csv に保存）
MACRO = {"spx": "^GSPC", "sox": "^SOX", "vix": "^VIX", "usdjpy": "JPY=X"}


def fetch_macro(start, out):
    """S&P500・SOX・VIX・ドル円の終値を、それぞれの取引日の日付で保存する（休場日は空欄）"""
    import yfinance as yf
    cols = {}
    for name, sym in MACRO.items():
        d = yf.download(sym, start=start, auto_adjust=True, progress=False)
        if d.empty:
            print(f"  {name}（{sym}）: 取得失敗")
            continue
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.index = pd.to_datetime(d.index).tz_localize(None)
        cols[name] = d["Close"]
        print(f"  {name}（{sym}）: {d.index[0].date()}〜{d.index[-1].date()}, {len(d)}日")
    if not cols:
        raise SystemExit("どのデータも取得できませんでした（ネット接続を確認）")
    pd.DataFrame(cols).rename_axis("date").to_csv(out)
    print(f"保存しました: {out}")


def load_csv(path):
    """--fetch-only で保存したCSV（date, open, high, low, close, volume, m_close）を読む"""
    d = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return d[["open", "high", "low", "close", "volume", "m_close"]].dropna()


def make_demo(n_days=3500, seed=1):
    """合成データ：弱い短期リバーサル＋地合い連動を仕込んである"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-04", periods=n_days)
    m = rng.normal(0.0003, 0.011, n_days)
    r = np.zeros(n_days)
    e = rng.normal(0, 0.014, n_days)
    for t in range(1, n_days):
        r[t] = 1.0 * m[t] - 0.15 * (r[t - 1] - m[t - 1]) + e[t]
    close = 2000 * np.exp(np.cumsum(r))
    opn = close / np.exp(r) * np.exp(rng.normal(0, 0.004, n_days))
    span = np.abs(rng.normal(0, 0.008, n_days)) * close
    return pd.DataFrame({
        "open": opn, "close": close,
        "high": np.maximum(opn, close) + span * rng.random(n_days),
        "low": np.minimum(opn, close) - span * rng.random(n_days),
        "volume": rng.lognormal(15, 0.4, n_days) * (1 + 20 * np.abs(r)),
        "m_close": 20000 * np.exp(np.cumsum(m)),
    }, index=idx)


# ------------------------------------------------------------ features
def add_features(df):
    df = df.copy()
    c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]

    # RSI
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi14"] = up / (up + dn)
    df["rsi_chg5"] = df["rsi14"] - df["rsi14"].shift(5)

    # 出来高
    df["vol_ratio"] = v / v.rolling(20).mean()
    df["vol_trend"] = v.rolling(5).mean() / v.rolling(25).mean()
    up_day = (d > 0).astype(float)
    df["updown_vol10"] = (v * up_day).rolling(10).sum() / v.rolling(10).sum()

    # チャート形状
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    df["body"] = (c - o) / atr
    df["upper_shadow"] = (h - np.maximum(o, c)) / atr
    df["lower_shadow"] = (np.minimum(o, c) - l) / atr
    ma5, ma25, ma75 = c.rolling(5).mean(), c.rolling(25).mean(), c.rolling(75).mean()
    df["dev_ma25"] = c / ma25 - 1
    df["ma5_25"] = ma5 / ma25 - 1
    df["ma25_75"] = ma25 / ma75 - 1
    po = np.where((ma5 > ma25) & (ma25 > ma75), 1,
                  np.where((ma5 < ma25) & (ma25 < ma75), -1, 0))
    po = pd.Series(po, index=df.index).where(ma75.notna())
    df["perfect_order"] = po
    run_id = (po != po.shift()).cumsum()                     # 状態が切り替わるごとに番号を振る
    df["po_days"] = po * po.groupby(run_id).cumcount().add(1)
    hi60, lo60 = h.rolling(60).max(), l.rolling(60).min()
    df["range_pos60"] = (c - lo60) / (hi60 - lo60).replace(0, np.nan)
    df["atr_pct"] = atr / c

    # 地合い
    df["m_ret5"] = df["m_close"].pct_change(5)
    return df


def add_weekly_features(df):
    """
    日足から週足（金曜区切り）を作り、各日には「その日までに確定した週」の値を付ける。
    週の確定日＝その週の金曜日（金曜が休場なら、翌週の最初の日から使う）。
    """
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min",
                                  "close": "last", "volume": "sum"}).dropna()
    c, o, h, l, v = w["close"], w["open"], w["high"], w["low"], w["volume"]
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    pc = c.shift(1)
    atr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).rolling(13).mean()
    ma13, ma26 = c.rolling(13).mean(), c.rolling(26).mean()
    hi26, lo26 = h.rolling(26).max(), l.rolling(26).min()
    wf = pd.DataFrame({
        "w_rsi14": up / (up + dn),
        "w_dev_ma13": c / ma13 - 1,
        "w_ma13_26": ma13 / ma26 - 1,
        "w_body": (c - o) / atr,
        "w_upper": (h - np.maximum(o, c)) / atr,
        "w_lower": (np.minimum(o, c) - l) / atr,
        "w_vol_ratio": v / v.rolling(13).mean(),
        "w_range_pos26": (c - lo26) / (hi26 - lo26).replace(0, np.nan),
    }, index=w.index)
    # 週のラベル（金曜日付）以降の日にだけ、その週の値を付ける
    merged = pd.merge_asof(pd.DataFrame(index=df.index), wf, left_index=True,
                           right_index=True, direction="backward")
    return df.join(merged)


# --------------------------------------------------------------- label
def add_target(df, hold, exit_at, cost):
    """
    t日のシグナル → t+1日の寄り付きで買い → t+1+hold日の寄り付き（or 引け）で売り。
    fwd_ret はコスト控除前、net はコスト（往復）控除後のリターン。
    """
    df = df.copy()
    n = len(df)
    pos = np.arange(n)
    e = pos + 1
    x = pos + 1 + hold if exit_at == "open" else pos + hold
    ok = x < n
    o, c = df["open"].values, df["close"].values
    entry_px = np.where(ok, o[np.minimum(e, n - 1)], np.nan)
    exit_src = o if exit_at == "open" else c
    exit_px = np.where(ok, exit_src[np.minimum(x, n - 1)], np.nan)
    df["entry_i"] = np.where(ok, e, -1)
    df["exit_i"] = np.where(ok, x, -1)
    df["entry_px"], df["exit_px"] = entry_px, exit_px
    df["fwd_ret"] = exit_px / entry_px - 1
    df["net"] = df["fwd_ret"] - 2 * cost
    return df


# ------------------------------------------------------------- model
TUNE = False
GRIDS = {   # --tune のときに探索する候補（小さく絞る＝選びすぎによる過学習を防ぐ）
    "rf": {"max_depth": [3, 6, 10], "min_samples_leaf": [50, 100, 200]},
    "hgb": {"max_depth": [2, 3, 5], "min_samples_leaf": [50, 100, 200]},
}


def new_model(params=None, n_estimators=500):
    params = params or {}
    if MODEL == "rf":
        # 浅めの木＋大きめの葉で、ノイズを覚えすぎないようにする
        kw = dict(max_depth=6, min_samples_leaf=100)
        kw.update(params)
        return RandomForestRegressor(n_estimators=n_estimators, max_features="sqrt",
                                     n_jobs=-1, random_state=0, **kw)
    if MODEL == "ridge":
        # リッジ回帰（線形モデル）。特徴量を標準化してから、係数を強めに縮める
        return make_pipeline(StandardScaler(), Ridge(alpha=params.get("alpha", 100.0)))
    kw = dict(max_depth=3, min_samples_leaf=100)
    kw.update(params)
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.03, max_leaf_nodes=8, l2_regularization=2.0,
        early_stopping=False, random_state=0, **kw)


def _ic(y, yp):
    """予測と実際の順位相関（IC）。チューニングの評価指標"""
    return pd.Series(np.asarray(yp)).rank().corr(pd.Series(np.asarray(y)).rank())


def fit_model(X, y, gap):
    """
    --tune なし：固定のパラメータで学習。
    --tune あり：学習データの中だけで時系列交差検証（TimeSeriesSplit、学習と検証の間に gap 日空ける）
                 を行い、ICが最も高いパラメータを選んでから学習し直す（入れ子の交差検証）。
    """
    if not TUNE:
        return new_model().fit(X, y), {}, np.nan
    cv = TimeSeriesSplit(n_splits=3, gap=gap)
    gs = GridSearchCV(new_model(n_estimators=200), GRIDS[MODEL], cv=cv,
                      scoring=make_scorer(_ic), n_jobs=1, refit=False)
    gs.fit(X, y)
    best = gs.best_params_
    return new_model(best).fit(X, y), best, gs.best_score_


def walk_forward(df, hold, test_months, min_train_years, embargo, train_years=None):
    """
    拡張型 walk-forward：データの最初〜テスト直前までで学習 → 次の test_months ヶ月を予測。
    テスト開始直前の (hold+1+embargo) 営業日は学習から除外（purge）。
    その期間の目的変数はテスト期間の値動きを含むため。
    """
    data = df.dropna(subset=FEATS + ["net"])
    dates = data.index.values
    first = data.index[0] + pd.DateOffset(years=min_train_years)
    starts = pd.date_range(first, data.index[-1], freq=f"{test_months}MS")
    gap = hold + 1 + embargo
    out = []
    for ts in starts:
        te = ts + pd.DateOffset(months=test_months)
        pos = np.searchsorted(dates, np.datetime64(ts))
        if pos - gap <= 100:
            continue
        train = data.iloc[: pos - gap]
        if train_years:                                   # 直近 train_years 年だけで学習（ローリング）
            train = train[train.index >= ts - pd.DateOffset(years=train_years)]
        test = data[(data.index >= ts) & (data.index < te)]
        if len(test) == 0:
            continue
        m, best, inner_ic = fit_model(train[FEATS], train["net"], gap)
        t = test[["open", "close", "entry_i", "exit_i", "entry_px", "exit_px",
                  "fwd_ret", "net"]].copy()
        t["ev"] = m.predict(test[FEATS])          # 予測期待値（コスト控除後）
        t["fold"] = ts.strftime("%Y-%m")
        t["train_end"] = train.index[-1].date()
        for k, v in best.items():
            t[f"param_{k}"] = v
        t["inner_ic"] = inner_ic
        if TUNE:
            print(f"  {ts:%Y-%m} 学習〜{train.index[-1]:%Y-%m-%d}  選ばれた設定 {best}  (学習内IC {inner_ic:+.3f})")
        out.append(t)
    return pd.concat(out)


# ------------------------------------------------------------ backtest
def simulate(df, pred, min_ev, cost, exit_at):
    """
    1ポジションずつ。保有していないときに予測期待値 ≥ min_ev なら翌寄りで買う。
    日々の損益は寄り付き→寄り付きで計上（引け売りの場合は最終日だけ寄り→引け）。
    """
    o, c = df["open"].values, df["close"].values
    rows = {d: i for i, d in enumerate(df.index)}
    daily = pd.Series(0.0, index=df.index)
    trades = []
    free_from = -1                       # この日以降の寄りなら新規に買える
    for d, r in pred.iterrows():
        e, x = int(r.entry_i), int(r.exit_i)
        if x < 0 or e < free_from or r.ev < min_ev:
            continue
        for j in range(e + 1, x + 1):
            daily.iloc[j] += o[j] / o[j - 1] - 1
        if exit_at == "close":
            daily.iloc[x] += c[x] / o[x] - 1 if x > e else c[x] / o[e] - 1
        daily.iloc[e] -= cost
        daily.iloc[x] -= cost
        trades.append(dict(signal=d, entry=df.index[e], exit=df.index[x],
                           ev=r.ev, entry_px=r.entry_px, exit_px=r.exit_px,
                           ret=r.net))
        free_from = x if exit_at == "open" else x + 1
    lo, hi = rows[pred.index.min()], rows[pred.index.max()]
    return pd.DataFrame(trades), daily.iloc[lo:hi + 2]


def perf(daily):
    eq = (1 + daily).cumprod()
    yrs = len(daily) / 245
    return dict(
        total=eq.iloc[-1] - 1,
        cagr=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
        sharpe=daily.mean() / daily.std() * np.sqrt(245) if daily.std() > 0 else np.nan,
        max_dd=(eq / eq.cummax() - 1).min(),
        exposure=(daily != 0).mean(),
    )


def tstats(r):
    r = np.asarray(r, dtype=float)
    if len(r) == 0:
        return dict(n=0)
    w, l = r[r > 0], r[r <= 0]
    se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else np.nan
    return dict(
        n=len(r), win_rate=len(w) / len(r),
        avg_win=w.mean() if len(w) else 0.0, avg_loss=l.mean() if len(l) else 0.0,
        expectancy=r.mean(),
        t_stat=r.mean() / se if se and se > 0 else np.nan,   # 2以上ならまぐれの可能性が低め
        profit_factor=w.sum() / -l.sum() if len(l) and l.sum() < 0 else np.nan,
    )


def fmt(d):
    pct = {"win_rate", "avg_win", "avg_loss", "expectancy", "total", "cagr", "max_dd", "exposure"}
    return "  ".join(f"{k}={v*100:.2f}%" if k in pct else
                     (f"{k}={v:.2f}" if isinstance(v, (float, np.floating)) else f"{k}={v}")
                     for k, v in d.items())


# -------------------------------------------------------------- report
def report(df, pred, cost, min_ev, exit_at, hold):
    tables = {}
    pred = pred.copy()
    pred["quintile"] = pd.qcut(pred["ev"].rank(method="first"), 5, labels=False) + 1

    ic = pred["ev"].corr(pred["net"], method="spearman")
    print(f"\n予測と実際の順位相関（IC）= {ic:+.3f}   ※ 0なら予測力なし、+0.05以上で実用の目安")

    qt = pred.groupby("quintile").agg(
        ev_pred=("ev", "mean"), ret_actual=("net", "mean"),
        win_rate=("net", lambda x: (x > 0).mean()), n=("net", "size")).reset_index()
    tables["quintiles"] = qt
    print("\n=== 予測期待値の5分位 → 実際の平均リターン（右肩上がりならモデルに意味がある）===")
    for _, r in qt.iterrows():
        q = int(r.quintile)
        print(f"  Q{q}{'（最上位）' if q == 5 else '         '}: 予測={r.ev_pred*100:+.2f}%  "
              f"実際={r.ret_actual*100:+.2f}%  勝率={r.win_rate*100:.1f}%  n={int(r.n)}")

    # --- BUY / SELL の的中度
    pred["decision"] = np.where(pred["ev"] >= min_ev, "BUY", "SELL")
    buy, sell = pred[pred.decision == "BUY"], pred[pred.decision == "SELL"]
    nonov = pred.iloc[::hold]                       # 期間が重ならないよう hold 日おきに間引いた標本（t値用）
    b_, s_ = nonov[nonov.decision == "BUY"].fwd_ret, nonov[nonov.decision == "SELL"].fwd_ret
    diff = b_.mean() - s_.mean()
    t_diff = diff / np.sqrt(b_.var() / len(b_) + s_.var() / len(s_)) if len(b_) > 1 and len(s_) > 1 else np.nan
    hit = ((pred.decision == "BUY") & (pred.net > 0)) | ((pred.decision == "SELL") & (pred.fwd_ret < 0))
    sig = pd.DataFrame([
        {"signal": "BUY", "days": len(buy), "share": len(buy) / len(pred),
         "price_change": buy.fwd_ret.mean(), "if_bought_net": buy.net.mean(),
         "hit_rate": (buy.net > 0).mean(), "hit_def": "買ってコスト込みでプラス"},
        {"signal": "SELL", "days": len(sell), "share": len(sell) / len(pred),
         "price_change": sell.fwd_ret.mean(), "if_bought_net": sell.net.mean(),
         "hit_rate": (sell.fwd_ret < 0).mean(), "hit_def": "実際に下がった"},
        {"signal": "ALL", "days": len(pred), "share": 1.0,
         "price_change": pred.fwd_ret.mean(), "if_bought_net": pred.net.mean(),
         "hit_rate": hit.mean(), "hit_def": "全体の的中率"},
    ])
    sig["buy_minus_sell"] = diff
    sig["t_stat_diff"] = t_diff
    tables["signal_eval"] = sig
    print(f"\n=== BUY / SELL の的中度（判定基準：予測期待値 {min_ev*100:+.2f}% 以上ならBUY、未満ならSELL）===")
    print(f"  BUY : {len(buy):>5}日（{len(buy)/len(pred)*100:.0f}%）  1週間の値動き={buy.fwd_ret.mean()*100:+.2f}%  "
          f"買った場合の期待値={buy.net.mean()*100:+.2f}%  的中率={(buy.net>0).mean()*100:.1f}%（コスト込みでプラス）")
    print(f"  SELL: {len(sell):>5}日（{len(sell)/len(pred)*100:.0f}%）  1週間の値動き={sell.fwd_ret.mean()*100:+.2f}%  "
          f"買った場合の期待値={sell.net.mean()*100:+.2f}%  的中率={(sell.fwd_ret<0).mean()*100:.1f}%（実際に下がった）")
    print(f"  参考（全日）: 1週間の値動き={pred.fwd_ret.mean()*100:+.2f}%  上がった割合={(pred.fwd_ret>0).mean()*100:.1f}%")
    print(f"  BUYとSELLの値動きの差 = {diff*100:+.2f}%  t値={t_diff:.2f}   ※ 2以上ならまぐれの可能性が低め")

    yr_rows = []
    print("\n=== 年ごとの BUY / SELL ===")
    for y, x in pred.groupby(pred.index.year):
        bx, sx = x[x.decision == "BUY"], x[x.decision == "SELL"]
        yr_rows.append({"year": y, "buy_days": len(bx), "buy_price_change": bx.fwd_ret.mean(),
                        "buy_hit": (bx.net > 0).mean() if len(bx) else np.nan,
                        "sell_days": len(sx), "sell_price_change": sx.fwd_ret.mean(),
                        "sell_hit": (sx.fwd_ret < 0).mean() if len(sx) else np.nan,
                        "buy_minus_sell": bx.fwd_ret.mean() - sx.fwd_ret.mean()})
        r = yr_rows[-1]
        print(f"  {y}: BUY {r['buy_price_change']*100:+.2f}%（{len(bx):>3}日） "
              f"SELL {r['sell_price_change']*100:+.2f}%（{len(sx):>3}日）  差 {r['buy_minus_sell']*100:+.2f}%")
    tables["yearly"] = pd.DataFrame(yr_rows)

    print(f"\n=== 比較（寄りで買い→{hold}営業日後の{'寄り' if exit_at == 'open' else '引け'}で売り、"
          f"1ポジションずつ・コスト込み）===")
    tr, d_model = simulate(df, pred, min_ev, cost, exit_at)
    tr_all, d_all = simulate(df, pred, -np.inf, cost, exit_at)
    oo = (df["open"] / df["open"].shift(1) - 1).fillna(0)
    bh = oo.loc[d_model.index]
    rows, equity = [], {}
    for key, label, trades, daily in [
        ("model", "シグナルどおり（BUYで買う、SELLなら買わない・持っていれば売る）", tr, d_model),
        ("every_week", "毎回買う（売ったら翌寄りでまた買う）", tr_all, d_all),
        ("buy_hold", "ずっと保有（バイ&ホールド）", None, bh),
    ]:
        print(f"  [{label}]")
        ts = tstats(trades["ret"]) if trades is not None and len(trades) else {}
        pf = perf(daily)
        if ts:
            print("    " + fmt(ts))
        print("    " + fmt(pf))
        rows.append({"strategy": key, "label": label, **ts, **pf})
        equity[f"{key}_ret"] = daily
        equity[f"{key}_equity"] = (1 + daily).cumprod()
    summary = pd.DataFrame(rows)
    summary["n"] = summary["n"].astype("Int64")
    tables["summary"] = summary
    tables["equity"] = pd.DataFrame(equity).rename_axis("date").reset_index()

    if len(tr):
        tables["trades"] = tr
        print(f"\n  シグナルどおりの売買：年{len(tr)/(len(pred)/245):.1f}回")

    print("\n=== 買う基準（予測期待値の下限）ごとの成績 ===")
    th_rows = []
    for th in [-0.005, 0.0, 0.0025, 0.005, 0.01]:
        tr_, d_ = simulate(df, pred, th, cost, exit_at)
        s_ = tstats(tr_["ret"] if len(tr_) else [])
        if s_["n"]:
            sh = perf(d_)["sharpe"]
            th_rows.append({"min_ev": th, **s_, "sharpe": sh})
            print(f"  予測≥{th*100:+.2f}%: n={s_['n']:>3}  期待値={s_['expectancy']*100:+.2f}%  "
                  f"t={s_['t_stat']:.2f}  Sharpe={sh:.2f}")
        else:
            print(f"  予測≥{th*100:+.2f}%: 該当なし")
    tables["threshold"] = pd.DataFrame(th_rows)

    pr = pred.copy()
    pr["entry_date"] = [df.index[int(i)] if i >= 0 else pd.NaT for i in pr["entry_i"]]
    pr["exit_date"] = [df.index[int(i)] if i >= 0 else pd.NaT for i in pr["exit_i"]]
    pr["expected_price_change"] = pr["ev"] + 2 * cost
    tables["predictions"] = pr[["fold", "train_end", "close", "decision", "ev",
                                "expected_price_change", "quintile",
                                "entry_date", "entry_px", "exit_date", "exit_px",
                                "fwd_ret", "net"]].rename_axis("date").reset_index()
    return tables


def forecast(df, pred, min_ev, hold, exit_at, cost):
    """全期間で学習し直し、最新日の BUY / SELL と期待値を出す"""
    train = df.dropna(subset=FEATS + ["net"])
    m, best, _ = fit_model(train[FEATS], train["net"], hold + 1 + 5)
    if TUNE:
        print(f"\n最終モデル（全期間で学習）の設定：{best}")
    last = df.dropna(subset=FEATS).iloc[-1]
    ev = float(m.predict(last[FEATS].to_frame().T.astype(float))[0])   # 買った場合（コスト込み）
    move = ev + 2 * cost                                                # 値動きそのもの（コスト前）
    decision = "BUY" if ev >= min_ev else "SELL"
    near = pred[(pred["ev"] - ev).abs() <= 0.002]
    when = "寄り" if exit_at == "open" else "引け"
    print("\n" + "=" * 64)
    print(f"  {last.name.date()} 終値 {last.close:,.1f} 時点の予測（明日の寄り〜{hold}営業日後の{when}）")
    print(f"")
    print(f"  ★ 判定： {decision}")
    print(f"  ★ 期待値（買った場合・コスト込み）： {ev*100:+.2f}%")
    print(f"     予想される値動き（コスト前）　　： {move*100:+.2f}%")
    print(f"")
    if decision == "BUY":
        print(f"  → 明日の寄りで買い、{hold}営業日後の{when}で売る")
    else:
        print(f"  → 持っていれば明日の寄りで売る／持っていなければ買わない")
    if len(near) >= 20:
        print(f"  参考：過去に予測が近かった日（n={len(near)}）の実際の値動き "
              f"{near.fwd_ret.mean()*100:+.2f}%  上がった割合 {(near.fwd_ret>0).mean()*100:.0f}%")
    print("=" * 64)
    imp = None
    if hasattr(m, "feature_importances_"):
        imp = (pd.DataFrame({"feature": FEATS, "importance": m.feature_importances_})
               .sort_values("importance", ascending=False))
        print("\n特徴量の重要度（RF、大きいほど予測に使われている）")
        for _, r in imp.iterrows():
            print(f"  {r.feature:<13} {r.importance:.3f}")
    elif hasattr(m, "named_steps"):
        coef = m.named_steps["ridge"].coef_
        imp = (pd.DataFrame({"feature": FEATS, "importance": coef})
               .assign(abs=lambda d: d.importance.abs()).sort_values("abs", ascending=False)
               .drop(columns="abs"))
        print("\n係数（リッジ、標準化後。＋は高いほど期待値が上がる、−は下がる）上位15")
        for _, r in imp.head(15).iterrows():
            print(f"  {r.feature:<18} {r.importance*100:+.3f}%")
    return imp, pd.DataFrame([{
        "date": last.name.date(), "close": last.close, "decision": decision,
        "expected_return_if_buy": ev, "expected_price_change": move,
        "hold_days": hold, "exit_at": exit_at, "buy_threshold": min_ev,
        "similar_days_n": len(near),
        "similar_days_price_change": near.fwd_ret.mean() if len(near) >= 20 else np.nan,
        "similar_days_up_rate": (near.fwd_ret > 0).mean() if len(near) >= 20 else np.nan,
    }])


def save_csv(tables, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")  # Excelで文字化けしない
    print(f"\nCSVを保存しました: {out_dir}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["yf", "csv", "demo"], default="yf")
    ap.add_argument("--csv", default=None, help="--source csv のときに読むファイル（省略時は data/<銘柄>.csv）")
    ap.add_argument("--fetch-macro", action="store_true",
                    help="S&P500・SOX・VIX・ドル円を取得して data/macro.csv に保存するだけで終わる")
    ap.add_argument("--fetch-only", action="store_true",
                    help="株価データを取得して data/<銘柄>.csv に保存するだけで終わる（クラウドで検証する用）")
    ap.add_argument("--code", default="7203", help="銘柄コード（例：7203 トヨタ）")
    ap.add_argument("--start", default="2000-01-01", help="データの開始日（取れる範囲で最も古い日から）")
    ap.add_argument("--hold", type=int, default=5, help="保有する営業日数（5=1週間）")
    ap.add_argument("--exit-at", choices=["open", "close"], default="open",
                    help="売るタイミング：open=hold日後の寄り / close=hold日目の引け")
    ap.add_argument("--cost", type=float, default=0.0, help="片道コスト（0.001=0.1%%）。SBIゼロ革命・松井の50万円以下は手数料0円なので標準は0")
    ap.add_argument("--min-ev", type=float, default=0.0,
                    help="BUYの基準：買った場合の予測期待値がこれ以上ならBUY、未満ならSELL（0.003=+0.3%%）")
    ap.add_argument("--test-months", type=int, default=6)
    ap.add_argument("--train-years", type=int, default=None,
                    help="学習に使う直近の年数（省略時は最初から全部＝拡張型）")
    ap.add_argument("--min-train-years", type=int, default=4)
    ap.add_argument("--embargo", type=int, default=5)
    ap.add_argument("--model", choices=["rf", "ridge", "hgb"], default="rf",
                    help="rf=ランダムフォレスト / ridge=リッジ回帰（線形） / hgb=勾配ブースティング")
    ap.add_argument("--indicators", action="store_true",
                    help="indicators.py の追加指標（68個：ボリンジャー・一目・MACD・DMIなど）を加える")
    ap.add_argument("--weekly", action="store_true", help="週足の特徴量（8個）を追加する")
    ap.add_argument("--tune", action="store_true",
                    help="各検証期間の学習データ内でハイパーパラメータを探索する（数分〜十数分かかる）")
    ap.add_argument("--out", default=None, help="CSVの保存先（省略時はスクリプトの隣の results/）")
    ap.add_argument("--no-csv", action="store_true")
    a = ap.parse_args()
    global MODEL
    MODEL = a.model
    global TUNE
    TUNE = a.tune

    here = Path(__file__).resolve().parent
    if a.fetch_macro:
        (here / "data").mkdir(exist_ok=True)
        fetch_macro(a.start, here / "data" / "macro.csv")
        return
    if a.fetch_only:
        # --code 7203,6758,8306 のようにカンマ区切りで複数まとめて保存できる
        (here / "data").mkdir(exist_ok=True)
        for code in [c.strip() for c in a.code.split(",") if c.strip()]:
            try:
                r = load_yf(code, a.start)
            except SystemExit as e:
                print(f"  {code}: 取得失敗（{e}）")
                continue
            out = here / "data" / f"{code}.csv"
            r.rename_axis("date").to_csv(out)
            print(f"  {code}: 保存しました {out.name}（{r.index[0].date()}〜{r.index[-1].date()}, {len(r)}営業日）")
        return
    if a.source == "demo":
        raw = make_demo()
    elif a.source == "csv":
        raw = load_csv(a.csv or here / "data" / f"{a.code}.csv")
    else:
        raw = load_yf(a.code, a.start)
    name = "demo" if a.source == "demo" else a.code
    print(f"[{name}] {raw.index[0].date()}〜{raw.index[-1].date()}  {len(raw)}営業日")

    global FEATS
    feat = add_features(raw)
    if a.weekly:
        FEATS = FEATS + WEEKLY_FEATS
        feat = add_weekly_features(feat)
    if a.indicators:
        from indicators import ALL_NEW, add_indicators   # 同じフォルダの indicators.py
        FEATS = FEATS + ALL_NEW
        feat = add_indicators(feat)
    df = add_target(feat, a.hold, a.exit_at, a.cost)
    pred = walk_forward(df, a.hold, a.test_months, a.min_train_years, a.embargo, a.train_years)
    print(f"検証期間: {pred.index.min().date()}〜{pred.index.max().date()}  "
          f"条件: 翌寄りで買い→{a.hold}営業日後の{'寄り' if a.exit_at == 'open' else '引け'}で売り  "
          f"コスト片道{a.cost*100:.2f}%  モデル={a.model}")

    tables = report(df, pred, a.cost, a.min_ev, a.exit_at, a.hold)
    if a.tune:
        pcols = [c for c in pred.columns if c.startswith("param_")]
        tun = pred.groupby("fold")[pcols + ["inner_ic"]].first().reset_index()
        tables["tuning"] = tun
        print("\n=== 選ばれた設定の回数 ===")
        print(tun.groupby(pcols).size().rename("回数").to_string())
    imp, fc = forecast(df, pred, a.min_ev, a.hold, a.exit_at, a.cost)
    tables = {"forecast": fc, **tables}
    if imp is not None:
        tables["importance"] = imp

    if not a.no_csv:
        cfg = vars(a).copy()
        cfg.update(data_start=raw.index[0].date(), data_end=raw.index[-1].date(),
                   test_start=pred.index.min().date(), test_end=pred.index.max().date())
        tables["config"] = pd.DataFrame(list(cfg.items()), columns=["key", "value"])
        stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        base = Path(a.out) if a.out else Path(__file__).resolve().parent / "results"
        save_csv(tables, base / f"{name}_{a.model}{'_ind' if a.indicators else ''}{'_tuned' if a.tune else ''}_{stamp}")


if __name__ == "__main__":
    main()

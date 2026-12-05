"""
毎朝の判定（本番用）— チャート分析AI.ver1
================================================================

使うモデル（2026年12月の検証で一番良かった組み合わせ）
  1段目：チャートの特徴量84個（今の16個＋indicators.pyの68個）のリッジ回帰。重みなし
  2段目：1段目の外れ（残差）を、海外の特徴量14個（S&P500・SOX・VIX・ドル円）のリッジ回帰で補正。
         直近ほど重く学習（半減期2年）
  予測するのは「次の営業日の寄りで買い、その次の営業日の寄りで売ったときのリターン」

玉数のルール（最初に1玉持っておく。資金は2玉分）
  BUY（期待値 ≥ 0%）                                 → 2玉
  普通のSELL（期待値 < 0%）                          → 1玉
  強いSELL（期待値 < 0% かつ 過去1年の予測の下位30%） → 0玉
  毎朝の寄りで、持ち玉をこの数に合わせる

いつ実行するか
  毎朝、米国市場が閉まった後（日本時間7時ごろ）〜 9時の寄りの前。
  前日の東京の終値と、前夜の米国市場の結果を使う。

対象
  標準は日経平均ブル2倍（1579：日経平均ブル2倍上場投信）。1口あたりの値段が安いので、
  1玉＝100口（約6万円）としている（--units で変更可）。
  日経連動ETF（1579・1570・1321）は、Yahooのデータにときどき混じる桁ずれ・半値などの誤りを
  日経平均との比で見つけて自動で直す（直した日は画面に表示）。

使い方
  python daily_signal.py                # 日経平均ブル2倍（1579）。株価と海外データをyfinanceで取得して判定
  python daily_signal.py --units 200    # 1玉を200口にする
  python daily_signal.py --code 1570    # 別の銘柄（日経レバ・花王 4452 など）
  python daily_signal.py --source csv   # data/<銘柄>.csv と data/macro.csv を使う（ネット不要）

出力
  画面：今日の判定（目標の玉数・注文・期待値）、過去の検証成績、フォワードテストの成績
  results/forward_log_<銘柄>.csv：毎朝の判定の記録。実際の値動きが出たら自動で答え合わせ
  ※ 割合は小数（0.0028 = 0.28%）
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import single_stock_model as m
from indicators import ALL_NEW, add_indicators

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
CHART = list(m.FEATS) + ALL_NEW
MACRO_FEATS = ["spx_ret1", "spx_ret5", "spx_dev25", "spx_vol20",
               "fx_ret1", "fx_ret5", "fx_dev25",
               "sox_ret1", "sox_ret5", "sox_dev25", "sox_vol20",
               "vix_level", "vix_chg1", "vix_dev25"]
HALF_LIFE_YEARS = 2.0
STRONG_SELL_Q = 0.30      # 過去1年の予測の下位30%
PCT_WINDOW = 250          # 過去1年 ≒ 250営業日
LOTS = {"BUY": 2, "SELL": 1, "強いSELL": 0}
UNITS_PER_LOT = {"1579": 100}  # 1玉あたりの口数・株数（ここにない銘柄は1単元＝1玉として表示）
INDEX_ETF = {"1579", "1570", "1321"}   # 日経平均に連動するETF：データ誤りの自動修正の対象
JUMP = 0.25                    # 日経平均との比が1日で25%以上ずれたらデータ誤りとみなす


# ------------------------------------------------------------------ データ誤りの修正（日経連動ETFだけ）
def fix_index_etf(raw):
    """
    Yahooの日足には、日経連動ETFで値段が1/100・1/2・数十倍になる日が混じることがある。
    日経平均の動きと比べて1日で25%以上ずれた日を見つけ、分割の調整と同じ要領で
    最新の値に合わせて過去側の値を直す（誤りの区間は入口と出口の両方でずれるので打ち消し合う）。
    レバETFでも本物の値動きで比が25%ずれることはまずない（最大は2024年8月5日の約10%）。
    """
    raw = raw.astype(float).copy()
    orig = raw["close"].copy()
    ratio = raw["close"] / raw["m_close"]
    jump = ratio / ratio.shift(1)
    bad = jump[(jump > 1 + JUMP) | (jump < 1 / (1 + JUMP))]
    for d, j in bad.sort_index(ascending=False).items():      # 新しい日から順に
        before = raw.index < d
        raw.loc[before, ["open", "high", "low", "close"]] *= j
        raw.loc[before, "volume"] /= j
    raw["volume"] = raw["volume"].round()
    # 直した区間（元の値から10%以上変わった日の連続）を (開始日, 終了日, 倍率) でまとめる
    f = raw["close"] / orig
    changed = (np.log(f).abs() > np.log(1.1)).values
    fixes, i = [], 0
    while i < len(f):
        if changed[i]:
            k = i
            while k + 1 < len(f) and changed[k + 1]:
                k += 1
            fixes.append((f.index[i].date(), f.index[k].date(), float(f.iloc[i:k + 1].median())))
            i = k + 1
        else:
            i += 1
    return raw, fixes


# ------------------------------------------------------------------ 海外データ
def macro_tables(mac):
    """米国（S&P500・SOX・VIX）とドル円の特徴量を、それぞれの取引日の日付で作る"""
    f = {}
    for k in ["spx", "sox"]:
        s = mac[k].dropna()
        r = s.pct_change()
        f[f"{k}_ret1"], f[f"{k}_ret5"] = r, s.pct_change(5)
        f[f"{k}_dev25"] = s / s.rolling(25).mean() - 1
        f[f"{k}_vol20"] = r.rolling(20).std()
    v = mac["vix"].dropna()
    f["vix_level"], f["vix_chg1"], f["vix_dev25"] = v, v.pct_change(), v / v.rolling(25).mean() - 1
    us = pd.DataFrame(f)
    fx = mac["usdjpy"].dropna()
    fxf = pd.DataFrame({"fx_ret1": fx.pct_change(), "fx_ret5": fx.pct_change(5),
                        "fx_dev25": fx / fx.rolling(25).mean() - 1})
    return us, fxf


def attach_macro(df, us, fx):
    """
    東京のt日の行に付ける値：
      米国：米国のt日以前で最新の値（米国のt日の終値は日本時間t+1日の朝5〜6時に確定＝翌朝の判定に間に合う）
      ドル円：t−1日以前で最新の値（日足の区切りが寄りの直前にかかる可能性があるため、1日ずらす）
    """
    idx = pd.DataFrame(index=df.index)
    # 系列ごとに、その系列の最新の取引日の値を付ける（片方だけ休場の日があるため）
    parts = []
    for pre in ["spx", "sox", "vix"]:
        cols = [c for c in us.columns if c.startswith(pre)]
        parts.append(pd.merge_asof(idx, us[cols].dropna(), left_index=True, right_index=True,
                                   direction="backward"))
    u = pd.concat(parts, axis=1)
    key = pd.DataFrame({"date": df.index, "key": df.index - pd.Timedelta(days=1)})
    x = pd.merge_asof(key.sort_values("key"), fx, left_on="key", right_index=True,
                      direction="backward").set_index("date")[fx.columns]
    out = df.join(u).join(x)
    spx_dates = us["spx_ret1"].dropna().index
    out["us_date"] = pd.merge_asof(idx, pd.DataFrame({"us_date": spx_dates}, index=spx_dates),
                                   left_index=True, right_index=True, direction="backward")["us_date"]
    return out


# ------------------------------------------------------------------ モデル
def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=100.0))


class TwoStage:
    """1段目：チャート（重みなし）／2段目：残差を海外データで補正（直近ほど重く）"""

    def fit(self, train):
        y = train["net"].values
        self.m1 = ridge().fit(train[CHART].values, y)
        resid = y - self.m1.predict(train[CHART].values)
        age = (train.index[-1] - train.index).days.values / 365.25
        self.m2 = ridge().fit(train[MACRO_FEATS].values, resid,
                              ridge__sample_weight=0.5 ** (age / HALF_LIFE_YEARS))
        return self

    def predict(self, X):
        return self.m1.predict(X[CHART].values) + self.m2.predict(X[MACRO_FEATS].values)

    def parts(self, X):
        return self.m1.predict(X[CHART].values), self.m2.predict(X[MACRO_FEATS].values)


def walk_forward(df, test_start, gap=7):
    """半年ごとに学習し直す検証（その日より前のデータだけで予測）"""
    data = df.dropna(subset=CHART + MACRO_FEATS + ["net"])
    dates = data.index.values
    out = []
    for ts in pd.date_range(test_start, data.index[-1], freq="6MS"):
        te = ts + pd.DateOffset(months=6)
        pos = np.searchsorted(dates, np.datetime64(ts))
        train = data.iloc[: max(pos - gap, 0)]
        test = data[(data.index >= ts) & (data.index < te)]
        if len(test) == 0 or len(train) < 500:
            continue
        t = test[["entry_i", "exit_i", "fwd_ret", "net"]].copy()
        t["ev"] = TwoStage().fit(train).predict(test)
        out.append(t)
    return pd.concat(out)


def decide(ev, past_evs):
    """期待値と、過去1年の予測の中での順位から判定"""
    past = np.asarray(past_evs)[-PCT_WINDOW:]
    pct = (past <= ev).mean() if len(past) else np.nan
    if ev >= 0:
        return "BUY", pct
    if pct <= STRONG_SELL_Q:
        return "強いSELL", pct
    return "SELL", pct


# ------------------------------------------------------------------ 成績
def backtest(pred):
    """玉数ルールで運用した日々のリターン（資金2玉分に対する割合）"""
    labels, pcts = [], []
    evs = pred["ev"].values
    for i, ev in enumerate(evs):
        lab, p = decide(ev, evs[max(0, i - PCT_WINDOW):i])
        if i < 60:                     # 過去の予測がまだ少ない最初の期間は強いSELLを出さない
            lab = "BUY" if ev >= 0 else "SELL"
        labels.append(lab)
        pcts.append(p)
    pred = pred.copy()
    pred["decision"] = labels
    pred["lots"] = pred["decision"].map(LOTS)
    pred["ret"] = pred["lots"] / 2 * pred["fwd_ret"]
    return pred


def stats(r):
    r = r.fillna(0)
    eq = (1 + r).cumprod()
    yrs = len(r) / 245
    return dict(total=eq.iloc[-1] - 1, cagr=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
                sharpe=r.mean() / r.std() * np.sqrt(245) if r.std() > 0 else np.nan,
                mdd=(eq / eq.cummax() - 1).min())


def show_stats(label, s, b):
    print(f"  {label:<10} モデル：CAGR {s['cagr']*100:5.1f}%  シャープ {s['sharpe']:.2f}  最大DD {s['mdd']*100:5.1f}%"
          f"   ／ ずっと保有：CAGR {b['cagr']*100:5.1f}%  シャープ {b['sharpe']:.2f}  最大DD {b['mdd']*100:5.1f}%")


# ------------------------------------------------------------------ フォワードテスト記録
def update_log(path, raw, row):
    """今日の判定を追記し、過去の判定に実際の値動きを書き込む"""
    log = pd.read_csv(path, dtype={"code": str}) if path.exists() else pd.DataFrame()
    if len(log):
        log = log[log["signal_date"] != row["signal_date"]]          # 同じ日の再実行は上書き
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True).sort_values("signal_date")
    o = raw["open"]
    for i, r in log.iterrows():
        s = pd.Timestamp(r["signal_date"])
        after = o.index[o.index > s]
        if len(after) >= 2:                                          # 買う日と売る日の寄りが出そろった
            e, x = after[0], after[1]
            act = o[x] / o[e] - 1
            log.loc[i, ["entry_date", "exit_date"]] = [e.date().isoformat(), x.date().isoformat()]
            log.loc[i, "actual_ret"] = act
            log.loc[i, "model_ret"] = r["target_lots"] / 2 * act
            log.loc[i, "hold_ret"] = act
            log.loc[i, "hit"] = int((act > 0) == (r["decision"] == "BUY"))
    path.parent.mkdir(exist_ok=True)
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return log


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="1579")
    ap.add_argument("--units", type=int, default=None,
                    help="1玉あたりの口数・株数（省略時は1579なら100口）")
    ap.add_argument("--source", choices=["yf", "csv"], default="yf")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--holding", type=int, default=None,
                    help="今持っている玉数（省略時は前回の判定から推定、初回は1玉）")
    ap.add_argument("--asof", default=None, help="（テスト用）この日までのデータで判定する")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()

    # --- データ
    if a.source == "yf":
        raw = m.load_yf(a.code, a.start)
        (HERE / "data").mkdir(exist_ok=True)
        m.fetch_macro(a.start, HERE / "data" / "macro.csv")
        raw.rename_axis("date").to_csv(HERE / "data" / f"{a.code}.csv")
    else:
        raw = m.load_csv(HERE / "data" / f"{a.code}.csv")
    fixes = []
    if a.code in INDEX_ETF:
        raw, fixes = fix_index_etf(raw)
        if a.source == "yf":
            raw.rename_axis("date").to_csv(HERE / "data" / f"{a.code}.csv")   # 直した値で保存し直す
    mac = pd.read_csv(HERE / "data" / "macro.csv", parse_dates=["date"], index_col="date")

    raw_full = raw.copy()                                # 答え合わせ用（--asof で切る前）
    now = pd.Timestamp.now(tz="Asia/Tokyo")
    if raw.index[-1].date() == now.date() and now.hour < 16:
        raw = raw.iloc[:-1]                              # 取引時間中の途中の値は使わない
    if a.asof:
        raw = raw.loc[:a.asof]
        mac = mac.loc[:pd.Timestamp(a.asof) + pd.Timedelta(days=1)]

    us, fx = macro_tables(mac)
    feat = attach_macro(add_indicators(m.add_features(raw)), us, fx)
    df = m.add_target(feat, 1, "open", 0.0)

    # --- 過去の検証（半年ごとに学習し直し）
    first = df.dropna(subset=CHART + MACRO_FEATS).index[0]
    test_start = max(pd.Timestamp("2005-01-01"), (first + pd.DateOffset(years=4)).replace(day=1))
    pred = backtest(walk_forward(df, test_start))

    # --- 今日の判定：全期間で学習し直し、最新の日で予測
    train = df.dropna(subset=CHART + MACRO_FEATS + ["net"])
    model = TwoStage().fit(train)
    last = df.dropna(subset=CHART + MACRO_FEATS).iloc[[-1]]
    sig_date = last.index[0]
    ev = float(model.predict(last)[0])
    p1, p2 = model.parts(last)
    decision, pct = decide(ev, pred["ev"].values)
    target = LOTS[decision]

    # --- データの鮮度チェック
    warn = []
    if sig_date != raw.index[-1]:
        warn.append(f"最新の株価の日（{raw.index[-1].date()}）の特徴量が欠けています")
    us_date = last["us_date"].iloc[0]
    if pd.isna(us_date) or us_date.date() < sig_date.date():
        warn.append(f"米国市場のデータが {sig_date.date()} の夜の分まで届いていません（最新 {us_date.date() if pd.notna(us_date) else 'なし'}）。"
                    "米国の取引終了（日本時間6時ごろ）より前なら、後で実行し直してください（米国が休場の日なら問題ありません）")
    if fixes and fixes[-1][1] >= (raw.index[-1] - pd.Timedelta(days=7)).date():
        warn.append(f"直近（{fixes[-1][1]}）にデータ誤りを直しました。最新の株価が誤っている可能性もあるので、"
                    "表示された終値が実際と合っているか確認してください")
    if not a.asof and (now.tz_localize(None).normalize() - sig_date).days > 4:
        warn.append(f"最新の株価が {sig_date.date()} で古いままです")

    # --- 今の玉数と注文
    log_path = HERE / "results" / f"forward_log_{a.code}.csv"
    prev = a.holding
    if prev is None:
        prev = 1
        if log_path.exists():
            lg = pd.read_csv(log_path)
            lg = lg[lg["signal_date"] < sig_date.date().isoformat()]
            if len(lg):
                prev = int(lg.iloc[-1]["target_lots"])
    diff = target - prev
    units = a.units or UNITS_PER_LOT.get(a.code)
    u = (lambda n: f"（{n * units}口）") if units else (lambda n: "")
    order = "何もしない" if diff == 0 else (f"寄りで{diff}玉{u(diff)} 買う（寄成）" if diff > 0 else f"寄りで{-diff}玉{u(-diff)} 売る（寄成）")

    # --- 表示
    print("=" * 70)
    print(f"  [{a.code}] {sig_date.date()} の終値 {last['close'].iloc[0]:,.1f} ＋ 米国 {us_date.date() if pd.notna(us_date) else '-'} の終値までで判定")
    print(f"  次の営業日の寄りで買い → その次の営業日の寄りで売る（1日）")
    print()
    print(f"  ★ 判定：{decision}   → 目標 {target}玉{u(target)}（今 {prev}玉{u(prev)}）")
    print(f"  ★ 注文：{order}")
    print(f"  ★ 期待値（1日・コスト前）：{ev*100:+.3f}%")
    print(f"     内訳：チャート {p1[0]*100:+.3f}% ＋ 海外の補正 {p2[0]*100:+.3f}%")
    print(f"     過去1年の予測の中での順位：下から {pct*100:.0f}%（30%以下で強いSELL）")
    for w in warn:
        print(f"  ⚠ {w}")
    print("=" * 70)
    if fixes:
        print("  Yahooのデータ誤り（未調整の分割を含む）を直した日：" + "、".join(f"{d0}〜{d1}（×{k:.3g}）" for d0, d1, k in fixes))

    bh = pred["fwd_ret"]
    print("\n過去の検証（その日より前のデータだけで予測した場合）")
    show_stats("全期間", stats(pred["ret"]), stats(bh))
    lo = pred.index[-1] - pd.DateOffset(years=3)
    show_stats("直近3年", stats(pred.loc[pred.index >= lo, "ret"]), stats(bh[bh.index >= lo]))
    print(f"  予測と実際の順位相関（IC）：{pred['ev'].rank().corr(pred['net'].rank()):+.3f}")

    if not a.no_log:
        row = {"code": a.code, "signal_date": sig_date.date().isoformat(),
               "decided_at": (pd.Timestamp(a.asof) if a.asof else now).strftime("%Y-%m-%d %H:%M"),
               "us_date": us_date.date().isoformat() if pd.notna(us_date) else "",
               "close": last["close"].iloc[0], "ev": ev, "ev_chart": p1[0], "ev_macro": p2[0],
               "pct_past_year": pct, "decision": decision, "target_lots": target,
               "prev_lots": prev, "units_per_lot": units or "", "order": order}
        log = update_log(log_path, raw_full, row)
        done = log.dropna(subset=["actual_ret"]) if "actual_ret" in log else pd.DataFrame()
        print(f"\nフォワードテスト（{log_path.name}）：判定 {len(log)}回、答え合わせ済み {len(done)}回")
        if len(done):
            cm = (1 + done["model_ret"]).prod() - 1
            h1 = (1 + done["hold_ret"] / 2).prod() - 1
            h2 = (1 + done["hold_ret"]).prod() - 1
            print(f"  累積（資金2玉分に対して）：モデル {cm*100:+.2f}% ／ ずっと1玉 {h1*100:+.2f}% ／ ずっと2玉 {h2*100:+.2f}%"
                  f"   向きの的中率 {done['hit'].mean()*100:.0f}%")


if __name__ == "__main__":
    main()

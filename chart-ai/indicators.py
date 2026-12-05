"""
追加のテクニカル指標・特徴量（日足CSVだけで計算できるもの）
すべて「その日の終値までのデータ」だけで計算する（未来の情報は使わない）。

  from indicators import add_indicators, GROUPS
  df = add_indicators(df)          # df は open/high/low/close/volume/m_close を持つ日足
"""
import numpy as np
import pandas as pd


# ------------------------------------------------------------------ helpers
def _wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def _rsi(c, n):
    d = c.diff()
    up, dn = _wilder(d.clip(lower=0), n), _wilder(-d.clip(upper=0), n)
    return up / (up + dn)


def _rci(c, n):
    """RCI：日付の順位と価格の順位の順位相関（−1〜+1）"""
    t = np.arange(n)
    def f(x):
        r = pd.Series(x).rank().values - 1
        d = t - r
        return 1 - 6 * (d ** 2).sum() / (n * (n * n - 1))
    # 日付が新しいほど価格の順位が高い（右肩上がり）ときに +1
    return c.rolling(n).apply(f, raw=True)


def _psar(h, l, af0=0.02, step=0.02, amax=0.2):
    """パラボリックSAR。trend=+1（上昇）/−1（下降）"""
    n = len(h)
    sar = np.full(n, np.nan)
    trend = np.zeros(n)
    if n < 3:
        return pd.Series(sar, index=h.index), pd.Series(trend, index=h.index)
    hv, lv = h.values, l.values
    up = hv[1] >= hv[0]
    ep = hv[1] if up else lv[1]
    s = lv[0] if up else hv[0]
    af = af0
    for i in range(1, n):
        s = s + af * (ep - s)
        if up:
            s = min(s, lv[i - 1], lv[i - 2] if i >= 2 else lv[i - 1])
            if lv[i] < s:                       # 反転
                up, s, ep, af = False, ep, lv[i], af0
            elif hv[i] > ep:
                ep, af = hv[i], min(af + step, amax)
        else:
            s = max(s, hv[i - 1], hv[i - 2] if i >= 2 else hv[i - 1])
            if hv[i] > s:
                up, s, ep, af = True, ep, hv[i], af0
            elif lv[i] < ep:
                ep, af = lv[i], min(af + step, amax)
        sar[i], trend[i] = s, 1 if up else -1
    return pd.Series(sar, index=h.index), pd.Series(trend, index=h.index)


def _run_length(state):
    """同じ状態が何日続いているか（符号付き）"""
    run_id = (state != state.shift()).cumsum()
    return state * state.groupby(run_id).cumcount().add(1)


def _volume_above(c, v, n):
    """直近n日の出来高のうち、今の終値より高い値段で取引された割合（＝上値のしこり）"""
    cv, vv = c.values, v.values
    out = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        wc, wv = cv[i - n + 1:i + 1], vv[i - n + 1:i + 1]
        tot = wv.sum()
        if tot > 0:
            out[i] = wv[wc > cv[i]].sum() / tot
    return pd.Series(out, index=c.index)


# ---------------------------------------------------------------- features
def add_indicators(df):
    df = df.copy()
    o, h, l, c, v, mc = (df[k] for k in ["open", "high", "low", "close", "volume", "m_close"])
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    ret = c.pct_change()
    f = {}

    # --- 指数平滑移動平均（EMA）
    ema = {n: c.ewm(span=n, adjust=False).mean() for n in [3, 5, 8, 10, 12, 15, 20, 26, 30, 35, 40, 45, 50, 60]}
    f["ema12_26"] = ema[12] / ema[26] - 1
    f["dev_ema20"] = c / ema[20] - 1
    f["ema20_slope"] = ema[20] / ema[20].shift(5) - 1

    # --- 多重移動平均（GMMA：短期6本・長期6本）
    sh = pd.concat([ema[n] for n in [3, 5, 8, 10, 12, 15]], axis=1)
    lg = pd.concat([ema[n] for n in [30, 35, 40, 45, 50, 60]], axis=1)
    f["gmma_short_spread"] = (sh.max(axis=1) - sh.min(axis=1)) / c
    f["gmma_long_spread"] = (lg.max(axis=1) - lg.min(axis=1)) / c
    f["gmma_gap"] = sh.mean(axis=1) / lg.mean(axis=1) - 1

    # --- ボリンジャーバンド（20日・±2σ）
    m20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (m20 - 2 * sd20)) / (4 * sd20)          # 0=−2σ、1=+2σ
    f["bb_width"] = 4 * sd20 / m20
    f["bb_squeeze"] = f["bb_width"] / f["bb_width"].rolling(120).mean()

    # --- 一目均衡表（9・26・52）
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)                    # 26日前に計算した値が今日の雲
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    f["ichi_tk"] = tenkan / kijun - 1                            # 転換線と基準線
    f["ichi_kijun_dev"] = c / kijun - 1
    f["ichi_cloud_pos"] = np.where(c > top, c / top - 1, np.where(c < bot, c / bot - 1, 0.0))
    f["ichi_cloud_thick"] = (span_a - span_b) / c               # ＋なら陽転した雲
    f["ichi_chikou"] = c / c.shift(26) - 1                       # 遅行スパン（26日前の値段との比較）

    # --- パラボリックSAR
    sar, trend = _psar(h, l)
    f["sar_dist"] = (c - sar) / c
    f["sar_trend"] = trend
    f["sar_days"] = _run_length(trend)

    # --- MACD（12・26・9）
    macd = ema[12] - ema[26]
    sig = macd.ewm(span=9, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - sig) / c
    f["macd_hist_chg"] = (macd - sig).diff(3) / c

    # --- RCI（9日・26日）
    f["rci9"] = _rci(c, 9)
    f["rci26"] = _rci(c, 26)

    # --- DMI / ADX（14日）
    upm, dnm = h.diff(), -l.diff()
    pdm = pd.Series(np.where((upm > dnm) & (upm > 0), upm, 0.0), index=c.index)
    ndm = pd.Series(np.where((dnm > upm) & (dnm > 0), dnm, 0.0), index=c.index)
    atr_w = _wilder(tr, 14)
    pdi, ndi = 100 * _wilder(pdm, 14) / atr_w, 100 * _wilder(ndm, 14) / atr_w
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi)
    f["plus_di"], f["minus_di"] = pdi, ndi
    f["di_diff"] = pdi - ndi
    f["adx"] = _wilder(dx, 14)

    # --- ストキャスティクス（14・3・3）
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = (c - ll) / (hh - ll).replace(0, np.nan)
    d = k.rolling(3).mean()
    f["stoch_k"], f["stoch_d"] = k, d
    f["stoch_slow_d"] = d.rolling(3).mean()
    f["stoch_k_d"] = k - d

    # --- 価格帯別出来高・VWAP
    tp = (h + l + c) / 3
    f["vp_above60"] = _volume_above(c, v, 60)
    f["vp_above120"] = _volume_above(c, v, 120)
    f["vwap60_dev"] = c / ((tp * v).rolling(60).sum() / v.rolling(60).sum()) - 1

    # --- その他のオシレーター
    f["cci20"] = (tp - tp.rolling(20).mean()) / (0.015 * (tp - tp.rolling(20).mean()).abs().rolling(20).mean())
    f["psy12"] = (ret > 0).rolling(12).mean()                    # サイコロジカルライン
    f["rsi5"] = _rsi(c, 5)

    # --- 値動きの勢い（モメンタム）
    for n in [1, 5, 20, 60, 120]:
        f[f"ret_{n}"] = c.pct_change(n)
    f["mom_12_1"] = c.shift(21) / c.shift(250) - 1               # 12ヶ月モメンタム（直近1ヶ月を除く）

    # --- 窓（ギャップ）と日中の値動き
    f["gap"] = o / pc - 1
    f["intraday"] = c / o - 1
    f["gap_avg5"] = f["gap"].rolling(5).mean()

    # --- 長期トレンド
    ma200 = c.rolling(200).mean()
    f["dev_ma200"] = c / ma200 - 1
    f["ma75_200"] = c.rolling(75).mean() / ma200 - 1
    f["dist_hi250"] = c / h.rolling(250).max() - 1
    f["dist_lo250"] = c / l.rolling(250).min() - 1

    # --- ボラティリティの状態
    f["vol20"] = ret.rolling(20).std()
    f["vol_chg"] = ret.rolling(20).std() / ret.rolling(60).std()
    f["range_avg5"] = ((h - l) / c).rolling(5).mean()

    # --- 出来高の追加情報
    obv = (np.sign(ret).fillna(0) * v).cumsum()
    f["obv_slope20"] = (obv - obv.shift(20)) / v.rolling(20).sum()
    tv = c * v                                                   # 売買代金
    f["turnover_chg"] = tv.rolling(5).mean() / tv.rolling(60).mean()
    f["pv_corr20"] = ret.rolling(20).corr(v.pct_change())

    # --- 日経平均の詳しい情報・相対力（比較チャート）
    mret = mc.pct_change()
    f["m_ret1"], f["m_ret20"] = mret, mc.pct_change(20)
    f["m_dev_ma25"] = mc / mc.rolling(25).mean() - 1
    f["m_vol20"] = mret.rolling(20).std()
    f["m_rsi14"] = _rsi(mc, 14)
    for n in [5, 20, 60]:
        f[f"rel_{n}"] = c.pct_change(n) - mc.pct_change(n)
    f["beta60"] = ret.rolling(60).cov(mret) / mret.rolling(60).var()

    # --- カレンダー
    idx = df.index
    f["dow"] = idx.dayofweek.values
    f["month"] = idx.month.values
    # 月末までの暦日数（カレンダーだけで決まるので、未来の株価データは使わない）
    f["days_to_month_end"] = ((idx + pd.offsets.MonthEnd(0)) - idx).days.values
    f["dividend_season"] = (((idx.month == 3) | (idx.month == 9)) & (f["days_to_month_end"] <= 7)).astype(int)

    feat = pd.DataFrame(f, index=df.index).replace([np.inf, -np.inf], np.nan)
    return df.join(feat)


GROUPS = {
    # 画面にあるテクニカル指標
    "EMA": ["ema12_26", "dev_ema20", "ema20_slope"],
    "多重移動平均": ["gmma_short_spread", "gmma_long_spread", "gmma_gap"],
    "ボリンジャー": ["bb_pctb", "bb_width", "bb_squeeze"],
    "一目均衡表": ["ichi_tk", "ichi_kijun_dev", "ichi_cloud_pos", "ichi_cloud_thick", "ichi_chikou"],
    "パラボリック": ["sar_dist", "sar_trend", "sar_days"],
    "MACD": ["macd", "macd_hist", "macd_hist_chg"],
    "RCI": ["rci9", "rci26"],
    "DMI": ["plus_di", "minus_di", "di_diff", "adx"],
    "ストキャス": ["stoch_k", "stoch_d", "stoch_slow_d", "stoch_k_d"],
    "価格帯別出来高": ["vp_above60", "vp_above120", "vwap60_dev"],
    "その他オシレーター": ["cci20", "psy12", "rsi5"],
    # これまで使っていなかった情報
    "モメンタム": ["ret_1", "ret_5", "ret_20", "ret_60", "ret_120", "mom_12_1"],
    "ギャップ": ["gap", "intraday", "gap_avg5"],
    "長期トレンド": ["dev_ma200", "ma75_200", "dist_hi250", "dist_lo250"],
    "ボラティリティ": ["vol20", "vol_chg", "range_avg5"],
    "出来高追加": ["obv_slope20", "turnover_chg", "pv_corr20"],
    "日経・相対力": ["m_ret1", "m_ret20", "m_dev_ma25", "m_vol20", "m_rsi14",
                   "rel_5", "rel_20", "rel_60", "beta60"],
    "カレンダー": ["dow", "month", "days_to_month_end", "dividend_season"],
}
ALL_NEW = [f for g in GROUPS.values() for f in g]

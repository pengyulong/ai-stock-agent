"""
A股牛熊检测模型：HMM标注 + LightGBM分类
数据源：沪深300日线（2005-至今）
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import tushare as ts
from hmmlearn.hmm import GaussianHMM
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, f1_score

# ── 配置 ──────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "/home/gem/workspace/.ark/output/bull_bear_model_20260526"
INDEX_CODE = "000300.SH"   # 沪深300
START_DATE = "20050101"
HMM_STATES = 3             # 牛/震荡/熊
HMM_INITS  = 10            # 多次初始化取最优

# ── 1. 数据获取 ───────────────────────────────────────────────────────────────
def fetch_data(token: str) -> pd.DataFrame:
    ts.set_token(token)
    pro = ts.pro_api()
    df = pro.index_daily(ts_code=INDEX_CODE, start_date=START_DATE)
    df = df.sort_values("trade_date").reset_index(drop=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    print(f"  数据范围: {df['trade_date'].iloc[0].date()} ~ {df['trade_date'].iloc[-1].date()}  共{len(df)}条")
    return df

# ── 2. 特征工程 ───────────────────────────────────────────────────────────────
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    v = df["vol"]

    df["log_ret"] = np.log(c / c.shift(1))

    # 收益率 & 均线偏离
    for n in [5, 10, 20, 60, 120, 250]:
        df[f"ret_{n}d"]      = np.log(c / c.shift(n))
        df[f"ma_ratio_{n}"]  = c / c.rolling(n).mean() - 1
        df[f"vol_std_{n}d"]  = df["log_ret"].rolling(n).std()

    # 布林带位置
    ma20  = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_pos"] = (c - ma20) / (2 * std20 + 1e-9)

    # 52周高低位
    df["high52w_pct"] = c / c.rolling(252).max() - 1
    df["low52w_pct"]  = c / c.rolling(252).min() - 1

    # RSI-14
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-9))

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd_dif"]  = ema12 - ema26
    df["macd_dea"]  = df["macd_dif"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_dif"] - df["macd_dea"]

    # 成交量比
    for n in [5, 10, 20]:
        df[f"vol_ratio_{n}"] = v / (v.rolling(n).mean() + 1e-9)

    # 滚动Z-score归一化（防未来泄露，窗口=250）
    feat_cols = [col for col in df.columns
                 if col not in ("trade_date", "ts_code", "open", "high", "low",
                                "close", "vol", "amount", "log_ret")]
    for col in feat_cols:
        rm = df[col].rolling(250, min_periods=60).mean()
        rs = df[col].rolling(250, min_periods=60).std()
        df[col] = (df[col] - rm) / (rs + 1e-9)

    return df

# ── 3. HMM 标注 ───────────────────────────────────────────────────────────────
def hmm_label(df: pd.DataFrame):
    obs_df = df[["log_ret", "vol_std_20d", "vol_ratio_20"]].dropna()
    obs    = obs_df.values

    best_model, best_score = None, -np.inf
    for seed in range(HMM_INITS):
        np.random.seed(seed)
        m = GaussianHMM(n_components=HMM_STATES, covariance_type="full",
                        n_iter=300, random_state=seed)
        m.fit(obs)
        s = m.score(obs)
        if s > best_score:
            best_score, best_model = s, m

    raw_states = best_model.predict(obs)

    # 按各状态日均收益率排序：最低=熊(0)，最高=牛(2)，中间=震荡(1)
    means = {s: obs[raw_states == s, 0].mean() for s in range(HMM_STATES)}
    sorted_s = sorted(means, key=means.get)
    state_map = {sorted_s[0]: 0, sorted_s[1]: 1, sorted_s[2]: 2}
    labels = np.array([state_map[s] for s in raw_states])

    # 平滑：5日滚动众数
    label_series = pd.Series(labels, index=obs_df.index)
    label_smooth = label_series.rolling(5, center=True, min_periods=1).median().round().astype(int)

    df["hmm_label"] = np.nan
    df.loc[obs_df.index, "hmm_label"] = label_smooth.values

    # 打印状态统计
    for k, v in {0: "熊市", 1: "震荡", 2: "牛市"}.items():
        cnt = (label_smooth == k).sum()
        pct = cnt / len(label_smooth) * 100
        mean_ret = obs[labels == list(state_map.keys())[list(state_map.values()).index(k)], 0].mean() * 100
        print(f"  State {k} {v}: {cnt}天 ({pct:.1f}%)  日均收益={mean_ret:.3f}%")

    return df, best_model

# ── 4. LightGBM 训练 ──────────────────────────────────────────────────────────
FEAT_EXCLUDE = {"trade_date", "ts_code", "open", "high", "low", "close",
                "vol", "amount", "log_ret", "hmm_label"}

def train_lgb(df: pd.DataFrame):
    feat_cols = [c for c in df.columns if c not in FEAT_EXCLUDE]
    df_clean  = df.dropna(subset=feat_cols + ["hmm_label"])

    # 二分类：只保留牛(2)和熊(0)，去掉震荡
    mask   = df_clean["hmm_label"] != 1
    X      = df_clean.loc[mask, feat_cols].reset_index(drop=True)
    y      = (df_clean.loc[mask, "hmm_label"] == 2).astype(int).reset_index(drop=True)
    dates  = df_clean.loc[mask, "trade_date"].reset_index(drop=True)

    print(f"  训练样本: {len(X)}  牛市={y.sum()}  熊市={(y==0).sum()}")

    tscv   = TimeSeriesSplit(n_splits=5, gap=20)
    params = dict(n_estimators=600, learning_rate=0.05, num_leaves=31,
                  min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                  class_weight="balanced", random_state=42, verbose=-1)

    fold_f1 = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
        m = lgb.LGBMClassifier(**params)
        m.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50, verbose=False),
                         lgb.log_evaluation(period=-1)])
        pred = m.predict(X_val)
        f1   = f1_score(y_val, pred, average="macro")
        fold_f1.append(f1)
        val_start = dates.iloc[val_idx[0]].date()
        val_end   = dates.iloc[val_idx[-1]].date()
        print(f"  Fold {fold+1} [{val_start}~{val_end}]  Macro-F1={f1:.4f}")

    print(f"\n  CV Mean F1: {np.mean(fold_f1):.4f} ± {np.std(fold_f1):.4f}")

    # 全量训练最终模型
    final = lgb.LGBMClassifier(**params)
    final.fit(X, y)

    # 特征重要性 Top15
    imp = pd.Series(final.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\n  Top 15 特征重要性:")
    print(imp.head(15).to_string())

    return final, feat_cols, df_clean

# ── 5. 预测最新信号 ───────────────────────────────────────────────────────────
def predict_latest(model, feat_cols, df_clean):
    latest = df_clean.iloc[-1]
    X_latest = latest[feat_cols].values.reshape(1, -1)
    prob = model.predict_proba(X_latest)[0][1]
    signal = "🐂 牛市" if prob > 0.65 else ("🐻 熊市" if prob < 0.35 else "🔄 震荡")
    print(f"\n{'='*50}")
    print(f"  最新日期: {latest['trade_date'].date()}")
    print(f"  牛市概率: {prob:.2%}")
    print(f"  当前信号: {signal}")
    print(f"{'='*50}")
    return prob, signal

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    token = sys.argv[1] if len(sys.argv) > 1 else ""

    print("【Step 1】拉取数据...")
    df = fetch_data(token)

    print("\n【Step 2】特征工程...")
    df = make_features(df)

    print("\n【Step 3】HMM标注...")
    df, hmm_model = hmm_label(df)

    print("\n【Step 4】LightGBM训练...")
    lgb_model, feat_cols, df_clean = train_lgb(df)

    print("\n【Step 5】最新信号...")
    prob, signal = predict_latest(lgb_model, feat_cols, df_clean)

    # 保存模型
    joblib.dump(lgb_model,  f"{OUTPUT_DIR}/lgb_bull_bear.pkl")
    joblib.dump(hmm_model,  f"{OUTPUT_DIR}/hmm_model.pkl")
    joblib.dump(feat_cols,  f"{OUTPUT_DIR}/feat_cols.pkl")
    df_clean[["trade_date", "close", "hmm_label"]].to_csv(
        f"{OUTPUT_DIR}/labels.csv", index=False)
    print(f"\n  模型已保存至 {OUTPUT_DIR}/")

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

# --- 1. アプリのタイトルと設定 ---
st.set_page_config(page_title="日経平均株価 AI予測アプリ", layout="wide")
st.title("📊 日経平均株価 AIトレンド予測ダッシュボード (v3.0)")
st.write("「方向感（上がる/下がる）」だけでなく、「いくら変動するか（予想価格）」も同時に算出するハイブリッドモデルです。")

# --- 2. データの取得と結合 ---
@st.cache_data(ttl=3600)
def load_data():
    nikkei = yf.Ticker("^N225").history(period="5y")
    usdjpy = yf.Ticker("JPY=X").history(period="5y")
    sp500 = yf.Ticker("^GSPC").history(period="5y")
    
    nikkei.index = nikkei.index.tz_localize(None).normalize()
    usdjpy.index = usdjpy.index.tz_localize(None).normalize()
    sp500.index = sp500.index.tz_localize(None).normalize()
    
    df = pd.DataFrame()
    df['Nikkei'] = nikkei['Close']
    df['USDJPY'] = usdjpy['Close']
    df['SP500'] = sp500['Close']
    
    df = df.ffill().dropna()
    
    df['MA_5'] = df['Nikkei'].rolling(window=5).mean()
    df['Ratio_5'] = df['Nikkei'] / df['MA_5']
    
    # 【追加】日経平均自身が前日から何%動いたかのヒントを追加
    df['Nikkei_Change'] = df['Nikkei'].pct_change()
    df['USDJPY_Change'] = df['USDJPY'].pct_change()
    df['SP500_Change'] = df['SP500'].pct_change()
    
    df['Tomorrow_Nikkei'] = df['Nikkei'].shift(-1)
    
    # 【ターゲット1】上がるか下がるか（分類用）
    df['Target_Dir'] = (df['Tomorrow_Nikkei'] > df['Nikkei']).astype(float)
    df.loc[df['Tomorrow_Nikkei'].isna(), 'Target_Dir'] = np.nan
    
    # 【ターゲット2】明日の価格はいくらか（数値予測用）
    df['Target_Price'] = df['Tomorrow_Nikkei']
    
    df = df.dropna(subset=['MA_5', 'Ratio_5', 'Nikkei_Change', 'USDJPY_Change', 'SP500_Change'])
    return df

df = load_data()

# --- 3. AIモデルの学習（2つのAIを同時に育てる） ---
features = ['Nikkei', 'MA_5', 'Ratio_5', 'Nikkei_Change', 'USDJPY_Change', 'SP500_Change']

df_labeled = df.dropna(subset=['Target_Dir', 'Target_Price'])
X = df_labeled[features]
y_dir = df_labeled['Target_Dir']
y_price = df_labeled['Target_Price']

train_X = X.iloc[:-100]
test_X = X.iloc[-100:]

# AI①：方向感を当てるモデル
clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
clf_model.fit(train_X, y_dir.iloc[:-100])
dir_predictions = clf_model.predict(test_X)
accuracy = accuracy_score(y_dir.iloc[-100:], dir_predictions)

# AI②：価格を当てるモデル
reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(train_X, y_price.iloc[:-100])
price_predictions = reg_model.predict(test_X)
mae = mean_absolute_error(y_price.iloc[-100:], price_predictions) # どれくらい価格予測がズレるかの平均額

# --- 最新データでの明日予測 ---
latest_data = df[features].iloc[-1:]
latest_close = df['Nikkei'].iloc[-1]

tomorrow_dir = clf_model.predict(latest_data)[0]
tomorrow_price = reg_model.predict(latest_data)[0]
expected_diff = tomorrow_price - latest_close # 予想される増減額を計算

latest_date = df.index[-1].strftime('%Y-%m-%d')

# --- 4. 画面への表示（UIのデザイン） ---
col1, col2 = st.columns(2)

with col1:
    st.header(f"🔮 次の営業日の予測 (基準日: {latest_date})")
    
    # Streamlitの機能を使って、株価アプリのように増減額をカッコよく表示します
    st.metric(label="AI予想終値", 
              value=f"{tomorrow_price:,.0f} 円", 
              delta=f"{expected_diff:+,.0f} 円")

    if expected_diff > 0:
        st.success("💡 トレンド予想: **【 上昇傾向 ↗ 】**")
    else:
        st.error("💡 トレンド予想: **【 下落傾向 ↘ 】**")
        
    st.subheader("📊 v3.0 モデルパフォーマンス")
    st.write(f"- 方向感の正解率: **{accuracy * 100:.2f} %**")
    st.write(f"- 予想価格の平均誤差: **± {mae:,.0f} 円**")

with col2:
    st.header("📈 直近の株価推移（過去90日間）")
    st.line_chart(df[['Nikkei']].tail(90))

st.header("📋 AIが読み込んでいる最新データ（直近5日分）")
st.dataframe(df[['Nikkei', 'Nikkei_Change', 'USDJPY_Change', 'SP500_Change', 'Target_Dir', 'Target_Price']].tail())
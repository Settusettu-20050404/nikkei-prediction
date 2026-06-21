import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="日経平均株価 AI予測アプリ", layout="wide")
st.title("📊 日経平均株価 AIトレンド予測ダッシュボード (v2.2)")
st.write("各国の祝日によるデータの欠落を補完し、正確な最新日付の予測を出力する修正版です。")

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
    
    # 【修正①】祝日などでデータがない日は「前日の価格」で穴埋めする
    df = df.ffill().dropna()
    
    df['MA_5'] = df['Nikkei'].rolling(window=5).mean()
    df['Ratio_5'] = df['Nikkei'] / df['MA_5']
    df['USDJPY_Change'] = df['USDJPY'].pct_change()
    df['SP500_Change'] = df['SP500'].pct_change()
    
    df['Tomorrow_Nikkei'] = df['Nikkei'].shift(-1)
    
    # 【修正②】計算結果をFloat（小数）型にして、最新行のTargetを確実に「空欄(NaN)」にする
    df['Target'] = (df['Tomorrow_Nikkei'] > df['Nikkei']).astype(float)
    df.loc[df['Tomorrow_Nikkei'].isna(), 'Target'] = np.nan
    
    df = df.dropna(subset=['MA_5', 'Ratio_5', 'USDJPY_Change', 'SP500_Change'])
    return df

df = load_data()

features = ['Nikkei', 'MA_5', 'Ratio_5', 'USDJPY', 'USDJPY_Change', 'SP500_Change']

df_labeled = df.dropna(subset=['Target'])
X = df_labeled[features]
y = df_labeled['Target']

train_X = X.iloc[:-100]
train_y = y.iloc[:-100]
test_X = X.iloc[-100:]
test_y = y.iloc[-100:]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(train_X, train_y)

predictions = model.predict(test_X)
accuracy = accuracy_score(test_y, predictions)

latest_data = df[features].iloc[-1:]
tomorrow_pred = model.predict(latest_data)

latest_date = df.index[-1].strftime('%Y-%m-%d')

col1, col2 = st.columns(2)

with col1:
    st.header(f"🔮 次の営業日の予測 (基準日: {latest_date})")
    if tomorrow_pred[0] == 1:
        st.success("💡 AIの予想: **【 上がる ↗ 】**")
    else:
        st.error("💡 AIの予想: **【 下がる ↘ 】**")
        
    st.subheader("📊 v2.2 モデルパフォーマンス")
    st.metric(label="直近100日間の予測正解率", value=f"{accuracy * 100:.2f} %")

with col2:
    st.header("📈 直近の株価推移（過去90日間）")
    st.line_chart(df[['Nikkei']].tail(90))

st.header("📋 AIが読み込んでいる最新データ（直近5日分）")
st.dataframe(df[['Nikkei', 'USDJPY', 'SP500', 'USDJPY_Change', 'SP500_Change', 'Target']].tail())
import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- 1. アプリのタイトルと設定 ---
st.set_page_config(page_title="日経平均株価 AI予測アプリ", layout="wide")
st.title("📊 日経平均株価 AIトレンド予測ダッシュボード (v2.1)")
st.write("タイムゾーンのズレを解消し、最新の営業日までのデータを完全に反映した高精度モデルです。")

# --- 2. データの取得と結合 ---
@st.cache_data(ttl=3600) # 1時間ごとに最新データをチェック
def load_data():
    # 各種データを取得
    nikkei = yf.Ticker("^N225").history(period="5y")
    usdjpy = yf.Ticker("JPY=X").history(period="5y")
    sp500 = yf.Ticker("^GSPC").history(period="5y")
    
    # 【対策①】タイムゾーンをすべて強制的に統一（削除）して日付のズレを無くす
    nikkei.index = nikkei.index.tz_localize(None).normalize()
    usdjpy.index = usdjpy.index.tz_localize(None).normalize()
    sp500.index = sp500.index.tz_localize(None).normalize()
    
    # 1つの表にまとめる
    df = pd.DataFrame()
    df['Nikkei'] = nikkei['Close']
    df['USDJPY'] = usdjpy['Close']
    df['SP500'] = sp500['Close']
    
    # 特徴量（ヒント）の作成
    df['MA_5'] = df['Nikkei'].rolling(window=5).mean()
    df['Ratio_5'] = df['Nikkei'] / df['MA_5']
    df['USDJPY_Change'] = df['USDJPY'].pct_change()
    df['SP500_Change'] = df['SP500'].pct_change()
    
    # 正解ラベルの作成
    df['Tomorrow_Nikkei'] = df['Nikkei'].shift(-1)
    df['Target'] = (df['Tomorrow_Nikkei'] > df['Nikkei']).astype(int)
    
    # 【対策②】ヒントが揃っている行だけを残す（Targetが空欄の最新行は消さない！）
    df = df.dropna(subset=['MA_5', 'Ratio_5', 'USDJPY_Change', 'SP500_Change'])
    return df

df = load_data()

# --- 3. AIモデルの学習 ---
features = ['Nikkei', 'MA_5', 'Ratio_5', 'USDJPY', 'USDJPY_Change', 'SP500_Change']

# 学習には、すでに翌日の正解が分かっている過去のデータのみを使う
df_labeled = df.dropna(subset=['Target'])
X = df_labeled[features]
y = df_labeled['Target']

train_X = X.iloc[:-100]
train_y = y.iloc[:-100]
test_X = X.iloc[-100:]
test_y = y.iloc[-100:]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(train_X, train_y)

# 精度検証
predictions = model.predict(test_X)
accuracy = accuracy_score(test_y, predictions)

# 【重要】本当に最新の（まだ翌日の結果が出ていない）一番最後の行を使って未来を予測
latest_data = df[features].iloc[-1:]
tomorrow_pred = model.predict(latest_data)

# 画面表示用に最新のデータの日付を取得
latest_date = df.index[-1].strftime('%Y-%m-%d')

# --- 4. 画面への表示（UIのデザイン） ---
col1, col2 = st.columns(2)

with col1:
    st.header(f"🔮 次の営業日の予測 (基準日: {latest_date})")
    if tomorrow_pred[0] == 1:
        st.success("💡 AIの予想: **【 上がる ↗ 】**")
    else:
        st.error("💡 AIの予想: **【 下がる ↘ 】**")
        
    st.subheader("📊 v2.1 モデルパフォーマンス")
    st.metric(label="直近100日間の予測正解率", value=f"{accuracy * 100:.2f} %")

with col2:
    st.header("📈 直近の株価推移（過去90日間）")
    chart_data = df[['Nikkei']].tail(90)
    st.line_chart(chart_data)

st.header("📋 AIが読み込んでいる最新データ（直近5日分）")
st.dataframe(df[['Nikkei', 'USDJPY', 'SP500', 'USDJPY_Change', 'SP500_Change', 'Target']].tail())

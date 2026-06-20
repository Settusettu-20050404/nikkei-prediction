import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- 1. アプリのタイトルと設定 ---
st.set_page_config(page_title="日経平均株価 AI予測アプリ", layout="wide")
st.title("📊 日経平均株価 AIトレンド予測ダッシュボード (v2.0)")
st.write("日経平均に加えて「為替（ドル円）」と「米国株（S&P500）」のデータを学習し、より多角的な論理で予測を行うモデルです。")

# --- 2. データの取得と結合 ---
@st.cache_data(ttl=3600)
def load_data():
    # 各種データを取得
    nikkei = yf.Ticker("^N225").history(period="5y")
    usdjpy = yf.Ticker("JPY=X").history(period="5y")
    sp500 = yf.Ticker("^GSPC").history(period="5y")
    
    # 結合時の日付ズレを防ぐため、日付の表記を統一
    nikkei.index = nikkei.index.strftime('%Y-%m-%d')
    usdjpy.index = usdjpy.index.strftime('%Y-%m-%d')
    sp500.index = sp500.index.strftime('%Y-%m-%d')
    
    # 1つの表（データフレーム）にまとめる
    df = pd.DataFrame()
    df['Nikkei'] = nikkei['Close']
    df['USDJPY'] = usdjpy['Close']
    df['SP500'] = sp500['Close']
    
    # 空欄のある行（休日など）を削除してデータを綺麗にする
    df = df.dropna()
    
    # --- 特徴量（ヒント）の作成 ---
    df['MA_5'] = df['Nikkei'].rolling(window=5).mean()
    df['Ratio_5'] = df['Nikkei'] / df['MA_5']
    
    # 【追加】為替と米国株の前日からの「変化率（%）」をヒントとして追加
    df['USDJPY_Change'] = df['USDJPY'].pct_change()
    df['SP500_Change'] = df['SP500'].pct_change()
    
    # 正解ラベル（明日の日経平均が今日より上がるか）
    df['Tomorrow_Nikkei'] = df['Nikkei'].shift(-1)
    df['Target'] = (df['Tomorrow_Nikkei'] > df['Nikkei']).astype(int)
    
    # 計算により空欄になった行を再度削除
    df = df.dropna()
    return df

df = load_data()

# --- 3. AIモデルの学習 ---
# ここでAIに与えるヒント（features）に、為替と米国株の情報を追加します！
features = ['Nikkei', 'MA_5', 'Ratio_5', 'USDJPY', 'USDJPY_Change', 'SP500_Change']
X = df[features]
y = df['Target']

# 直近100日をテスト用、それより前を学習用に分割
train_X = X.iloc[:-100]
train_y = y.iloc[:-100]
test_X = X.iloc[-100:]
test_y = y.iloc[-100:]

# ランダムフォレストで学習
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(train_X, train_y)

# テストデータで精度検証
predictions = model.predict(test_X)
accuracy = accuracy_score(test_y, predictions)

# 最新のデータを使って明日の方向感を予測
latest_data = X.iloc[-1:]
tomorrow_pred = model.predict(latest_data)

# --- 4. 画面への表示（UIのデザイン） ---
col1, col2 = st.columns(2)

with col1:
    st.header("🔮 次の営業日の予測")
    if tomorrow_pred[0] == 1:
        st.success("💡 AIの予想: **【 上がる ↗ 】**")
    else:
        st.error("💡 AIの予想: **【 下がる ↘ 】**")
        
    st.subheader("📊 v2.0 モデルパフォーマンス")
    st.metric(label="直近100日間の予測正解率", value=f"{accuracy * 100:.2f} %")
    st.caption("※前回のベースライン（日経のみ）から、為替と米国株の外部指標を追加した結果です。")

with col2:
    st.header("📈 直近の株価推移（過去90日間）")
    chart_data = df[['Nikkei']].tail(90)
    st.line_chart(chart_data)

st.header("📋 AIが読み込んでいる最新データ（直近5日分）")
# ユーザーが為替とS&P500のデータも確認できるように表示をアップデート
st.dataframe(df[['Nikkei', 'USDJPY', 'SP500', 'USDJPY_Change', 'SP500_Change', 'Target']].tail())
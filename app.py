import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timedelta

# 페이지 설정
st.set_page_config(page_title="GBM 주가 시뮬레이션", layout="wide")

# 제목 및 설명
st.title("📈 기하 브라운 운동(GBM) 주가 예상 시뮬레이션")
st.markdown("""
기하 브라운 운동(Geometric Brownian Motion, GBM) 모델을 사용하여 미래 주가를 예측하고 시각화합니다.
- **수식:** $S_t = S_0 \exp(( \mu - 0.5 \sigma^2 ) \Delta t + \sigma \sqrt{\Delta t} Z_t)$
""")

# 세션 상태 초기화 (파라미터 유지용)
if 's0' not in st.session_state:
    st.session_state.s0 = 100.0
if 'mu' not in st.session_state:
    st.session_state.mu = 0.1
if 'sigma' not in st.session_state:
    st.session_state.sigma = 0.2
if 'hist_data' not in st.session_state:
    st.session_state.hist_data = None
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
if 'last_ticker' not in st.session_state:
    st.session_state.last_ticker = ""

# --- 과거 데이터 분석 섹션 ---
st.sidebar.header("🔍 과거 데이터 기반 파라미터 추출")
ticker_input = st.sidebar.text_input("티커 입력 (예: AAPL, TSLA, ^GSPC)", value="AAPL")
period_months = st.sidebar.slider("분석 기간 (월)", min_value=1, max_value=120, value=24)

if st.sidebar.button("데이터 분석 및 파라미터 적용"):
    try:
        # 데이터 가져오기 (1개월을 30일로 계산)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=30 * period_months)
        data = yf.download(ticker_input, start=start_date, end=end_date, progress=False)
        
        if not data.empty:
            adj_close = data['Adj Close'] if 'Adj Close' in data.columns else data['Close']
            # 시리즈 형태의 데이터를 플로팅을 위해 저장
            st.session_state.hist_data = adj_close
            
            # 현재 주가 (데이터가 여러 열일 경우를 대비해 iloc[0] 등으로 확실히 스칼라 값 추출)
            last_price = adj_close.iloc[-1]
            st.session_state.s0 = float(last_price.iloc[0]) if isinstance(last_price, pd.Series) else float(last_price)
            
            # 수익률 계산 및 파라미터 추출
            returns = adj_close.pct_change().dropna()
            
            # 평균 및 표준편차 계산 시 시리즈 형태로 반환될 수 있으므로 첫 번째 값을 추출
            avg_return = returns.mean()
            st.session_state.mu = float(avg_return.iloc[0] * 252) if isinstance(avg_return, pd.Series) else float(avg_return * 252)
            
            std_return = returns.std()
            st.session_state.sigma = float(std_return.iloc[0] * np.sqrt(252)) if isinstance(std_return, pd.Series) else float(std_return * np.sqrt(252))
            
            st.session_state.analysis_done = True
            st.session_state.last_ticker = ticker_input
            st.sidebar.success(f"데이터 분석 완료: {ticker_input}")
        else:
            st.sidebar.warning("데이터를 불러올 수 없습니다.")
    except Exception as e:
        st.sidebar.error(f"오류 발생: {e}")

# 분석 결과가 있으면 버튼 외부에서 항상 표시
if st.session_state.analysis_done:
    st.sidebar.markdown(f"""
    **[{st.session_state.last_ticker}] 분석 결과 요약:**
    - 현재 주가 ($S_0$): `{st.session_state.s0:.2f}`
    - 추정 연 수익률 ($\mu$): `{st.session_state.mu:.2f}`
    - 추정 연 변동성 ($\sigma$): `{st.session_state.sigma:.2f}`
    """)

st.sidebar.markdown("---")

# --- 시뮬레이션 파라미터 설정 (세션 상태 값 반영) ---
st.sidebar.header("🛠️ 시뮬레이션 파라미터 설정")
s0 = st.sidebar.number_input("현재 주가 ($S_0$)", value=st.session_state.s0, step=1.0)
mu = st.sidebar.slider("연간 기대 수익률 ($\mu$)", min_value=-2.0, max_value=2.0, value=st.session_state.mu, step=0.01)
sigma = st.sidebar.slider("연간 변동성 ($\sigma$)", min_value=0.01, max_value=2.0, value=st.session_state.sigma, step=0.01)
t_horizon = st.sidebar.number_input("시뮬레이션 기간 (거래일 기준)", value=252, step=1)
n_sims = st.sidebar.slider("시뮬레이션 횟수 (Paths)", min_value=10, max_value=500, value=50, step=10)

# 시뮬레이션 로직 함수
def simulate_gbm(s0, mu, sigma, t, n_sims):
    dt = 1 / 252
    time_steps = np.linspace(0, t * dt, t + 1)
    prices = np.zeros((t + 1, n_sims))
    prices[0] = s0
    for i in range(1, t + 1):
        z = np.random.standard_normal(n_sims)
        prices[i] = prices[i-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
    return time_steps, prices

# 시뮬레이션 실행 버튼
if st.sidebar.button("시뮬레이션 시작"):
    with st.spinner("주가 경로를 생성하는 중..."):
        time_steps, price_paths = simulate_gbm(s0, mu, sigma, int(t_horizon), n_sims)
        df_paths = pd.DataFrame(price_paths)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📊 시뮬레이션 경로 시각화 (과거 데이터 포함)")
            fig = go.Figure()
            
            # 과거 데이터가 있으면 먼저 플로팅
            offset = 0
            if st.session_state.hist_data is not None:
                hist_prices = st.session_state.hist_data.values.flatten()
                hist_x = np.arange(len(hist_prices))
                fig.add_trace(go.Scatter(
                    x=hist_x, y=hist_prices,
                    mode='lines', name='과거 실제 데이터',
                    line=dict(color='blue', width=2)
                ))
                offset = len(hist_prices) - 1 # 마지막 데이터 포인트에서 시뮬레이션 시작
            
            # 시뮬레이션 경로 추가 (과거 데이터 끝 점에 연결)
            sim_x = np.arange(offset, offset + int(t_horizon) + 1)
            
            for i in range(n_sims):
                fig.add_trace(go.Scatter(
                    x=sim_x, y=df_paths[i],
                    mode='lines', line=dict(width=1),
                    opacity=0.3, showlegend=False
                ))
            
            # 평균 경로 추가
            mean_path = df_paths.mean(axis=1)
            fig.add_trace(go.Scatter(
                x=sim_x, y=mean_path,
                mode='lines', line=dict(color='red', width=3),
                name='평균 예상 경로'
            ))
            
            fig.update_layout(
                xaxis_title="시간 (거래일/인덱스)",
                yaxis_title="주가 (Price)",
                margin=dict(l=0, r=0, t=30, b=0),
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.subheader("🎯 최종 주가 분포")
            final_prices = price_paths[-1]
            fig_hist = go.Figure(data=[go.Histogram(x=final_prices, nbinsx=20)])
            fig_hist.update_layout(
                xaxis_title="최종 주가", yaxis_title="빈도",
                margin=dict(l=0, r=0, t=30, b=0), height=300
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            
            st.markdown("---")
            st.write("### 통계 요약 (최종 주가)")
            stats = {
                "평균값": np.mean(final_prices),
                "중간값": np.median(final_prices),
                "최댓값": np.max(final_prices),
                "최솟값": np.min(final_prices),
                "95% 신뢰 하한": np.percentile(final_prices, 2.5),
                "95% 신뢰 상한": np.percentile(final_prices, 97.5)
            }
            for k, v in stats.items():
                st.write(f"- **{k}:** {v:.2f}")

else:
    st.info("왼쪽 사이드바에서 티커 분석 후 시뮬레이션 파라미터를 설정하고 '시뮬레이션 시작' 버튼을 눌러주세요.")

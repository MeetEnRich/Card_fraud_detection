import streamlit as st
import pandas as pd
import numpy as np
import time
import os
import altair as alt
from river import anomaly, preprocessing
from PIL import Image

# 1. Page Configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection in Streaming Data",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS for Enterprise Dark Mode
st.markdown("""
    <style>
    .block-container {
        padding-top: 1rem;
        padding-bottom: 0rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    header {visibility: hidden;}
    .stGap { display: none; }
    
    .metric-card {
        background-color: #1e2127;
        color: #00e5ff;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #333;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .metric-card-alert {
        background-color: #1e2127;
        color: #ff3366;
        padding: 20px;
        border-radius: 8px;
        text-align: center;
        border: 1px solid #ff3366;
        box-shadow: 0 0 15px rgba(255, 51, 102, 0.2);
    }
    .metric-title { font-size: 14px; font-weight: normal; color: #aaa;}
    .metric-value { font-size: 32px; font-weight: bold; }
    
    .alert-box {
        background-color: rgba(255, 51, 102, 0.1);
        border-left: 4px solid #ff3366;
        padding: 10px;
        margin-bottom: 10px;
        border-radius: 0 4px 4px 0;
        font-family: monospace;
    }
    .alert-title { color: #ff3366; font-weight: bold; margin-bottom: 5px;}
    .alert-detail { color: #ddd; font-size: 13px;}
    </style>
""", unsafe_allow_html=True)

st.markdown("<h2 style='color: #fff; margin-bottom: 0;'>Credit Card Fraud Detection in Streaming Data</h2>", unsafe_allow_html=True)
st.markdown("<p style='color: #888;'>Adaptive Unsupervised Machine Learning Pipeline (Half-Space Trees)</p>", unsafe_allow_html=True)

# Helper function to load raw data and warm up the model
@st.cache_resource
def load_and_warmup():
    df = pd.read_csv(os.path.join("data", "creditcard.csv"))
    
    scaler = preprocessing.MinMaxScaler()
    hst = anomaly.HalfSpaceTrees(n_trees=25, height=15, window_size=250, seed=42)
    
    # Silently warm up the model on the first 5,000 transactions so it stabilizes
    feature_cols = [col for col in df.columns if col not in ['Class']]
    for _, row in df.iloc[:5000].iterrows():
        x = row[feature_cols].to_dict()
        scaler.learn_one(x)
        x_scaled = scaler.transform_one(x)
        hst.learn_one(x_scaled)
        
    return df, scaler, hst

df_raw, cached_scaler, cached_hst = load_and_warmup()

# Initialize session state for our live models and stream
if 'models_initialized' not in st.session_state:
    import copy
    st.session_state.scaler = copy.deepcopy(cached_scaler)
    st.session_state.hst = copy.deepcopy(cached_hst)
    st.session_state.models_initialized = True

if 'current_idx' not in st.session_state:
    st.session_state.current_idx = 5000 # Start stream after warmup 
if 'simulating' not in st.session_state:
    st.session_state.simulating = False
if 'history' not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=['transaction_index', 'hst_score', 'threshold', 'is_fraud', 'top_feature', 'top_value'])
if 'start_time' not in st.session_state:
    st.session_state.start_time = time.time()
if 'total_processed' not in st.session_state:
    st.session_state.total_processed = 0

# Controls
col_ctrl1, col_ctrl2, _ = st.columns([1, 1, 6])
with col_ctrl1:
    if st.button("Initialize Stream", type="primary", use_container_width=True):
        st.session_state.simulating = True
        st.session_state.start_time = time.time() # Reset speed timer on start
        st.rerun()
with col_ctrl2:
    if st.button("Halt Stream", use_container_width=True):
        st.session_state.simulating = False
        st.rerun()

st.markdown("---")

# Layout Placeholders
main_placeholder = st.empty()

def render_dashboard():
    df_current = st.session_state.history
    total_tx = st.session_state.total_processed
    
    unusual_tx = len(df_current[df_current['is_fraud'] == True]) if not df_current.empty else 0
    fraud_rate = (unusual_tx / total_tx * 100) if total_tx > 0 else 0.0
    
    # Calculate TPS (Transactions Per Second)
    elapsed = time.time() - st.session_state.start_time
    tps = total_tx / elapsed if elapsed > 0 and st.session_state.simulating else 0

    with main_placeholder.container():
        # --- ZONE 1: System Health ---
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">TOTAL TRANSACTIONS ANALYZED</div>
                <div class="metric-value">{total_tx:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with r1c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">SYSTEM THROUGHPUT</div>
                <div class="metric-value">{tps:,.0f} <span style='font-size:16px'>TX/s</span></div>
            </div>
            """, unsafe_allow_html=True)
        with r1c3:
            st.markdown(f"""
            <div class="metric-card-alert">
                <div class="metric-title">GLOBAL ANOMALY RATE</div>
                <div class="metric-value">{fraud_rate:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("") # Spacer

        # --- ZONE 2 & 3: Threat Feed & Risk Analytics ---
        r2c1, r2c2, r2c3 = st.columns([2.5, 1, 2])
        
        with r2c1:
            st.markdown("### Live Risk Distribution")
            with st.container(border=True):
                if not df_current.empty:
                    # Display the last 1000 transactions to keep the chart performant and legible
                    plot_df = df_current.tail(1000).copy()
                    
                    # Create scatter plot of scores
                    scatter = alt.Chart(plot_df).mark_circle(size=60).encode(
                        x=alt.X('transaction_index:Q', title='Transaction Sequence', scale=alt.Scale(domain=[plot_df['transaction_index'].min(), plot_df['transaction_index'].max()])),
                        y=alt.Y('hst_score:Q', title='Anomaly Score (HST)', scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color('is_fraud:N', scale=alt.Scale(domain=[False, True], range=['#00e5ff', '#ff3366']), legend=alt.Legend(title="Threat Level", orient="bottom")),
                        tooltip=[
                            alt.Tooltip('transaction_index:Q', title='Txn Sequence'),
                            alt.Tooltip('is_fraud:N', title='Threat Detected?'),
                            alt.Tooltip('hst_score:Q', title='Risk Score', format='.4f'),
                            alt.Tooltip('threshold:Q', title='Threshold', format='.4f'),
                            alt.Tooltip('top_feature:N', title='Max Deviating Feature'),
                            alt.Tooltip('top_value:Q', title='Feature Variance', format='.2f')
                        ]
                    )
                    
                    # Create threshold line (using the latest threshold)
                    latest_thresh = plot_df['threshold'].iloc[-1] if not plot_df.empty else 0.85
                    line = alt.Chart(pd.DataFrame({'y': [latest_thresh]})).mark_rule(color='#ff3366', strokeDash=[5,5], size=2).encode(y='y:Q')
                    
                    chart = (scatter + line).properties(height=300, background='transparent')
                    # Apply dark theme config to Altair
                    chart = chart.configure(
                        background='#0e1117',
                        axis=alt.AxisConfig(labelColor='#aaa', titleColor='#aaa', gridColor='#222', domainColor='#444'),
                        legend=alt.LegendConfig(labelColor='#aaa', titleColor='#aaa')
                    )
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.info("Awaiting telemetry stream...")

        with r2c2:
            st.markdown("### Verification Ratio")
            with st.container(border=True):
                if total_tx > 0:
                    donut_data = pd.DataFrame({
                        'Category': ['Valid', 'Fraud'],
                        'Value': [total_tx - unusual_tx, unusual_tx]
                    })
                    donut = alt.Chart(donut_data).mark_arc(innerRadius=50).encode(
                        theta=alt.Theta(field="Value", type="quantitative"),
                        color=alt.Color(field="Category", type="nominal", scale=alt.Scale(domain=['Valid', 'Fraud'], range=['#00e5ff', '#ff3366']), legend=None),
                        tooltip=['Category', 'Value']
                    ).properties(height=220, background='transparent').configure(
                        background='#0e1117'
                    )
                    st.altair_chart(donut, use_container_width=True)
                    st.markdown(f"<div style='text-align: center; color: #ff3366; font-size: 20px; font-weight: bold;'>{unusual_tx} Threats</div>", unsafe_allow_html=True)
                else:
                    st.info("Awaiting telemetry stream...")

        with r2c3:
            st.markdown("### Threat Intelligence Feed")
            with st.container(border=True):
                if not df_current.empty:
                    fraud_df = df_current[df_current['is_fraud'] == True].tail(3)
                    if fraud_df.empty:
                        st.success("System Secure. No active anomalies detected in current window.")
                    else:
                        # Iterate backwards to show newest first
                        for _, row in fraud_df.iloc[::-1].iterrows():
                            st.markdown(f"""
                            <div class="alert-box">
                                <div class="alert-title">DETECTED ANOMALY // TXN-{int(row['transaction_index']):06d}</div>
                                <div class="alert-detail">
                                    <b>Risk Score:</b> {row['hst_score']:.4f} (Threshold: {row['threshold']:.4f})<br>
                                    <b>Primary Deviation:</b> Component {row['top_feature']} exhibited extreme variance (Value: {row['top_value']:.2f})
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("Monitoring active stream...")
                    
        # Static Model Evaluation hidden in an expander for clean UI
        with st.expander("View Static Model Evaluation Metrics & Baselines"):
            outputs_dir = "outputs"
            
            st.markdown("#### Model Performance Comparison")
            c1, c2, c3 = st.columns(3)
            if os.path.exists(os.path.join(outputs_dir, "combined_roc_curve.png")):
                with c1:
                    st.image(Image.open(os.path.join(outputs_dir, "combined_roc_curve.png")), use_container_width=True, caption="ROC Curve (HST vs IForest)")
            if os.path.exists(os.path.join(outputs_dir, "hst_confusion_matrix.png")):
                with c2:
                    st.image(Image.open(os.path.join(outputs_dir, "hst_confusion_matrix.png")), use_container_width=True, caption="Half-Space Trees Confusion Matrix")
            if os.path.exists(os.path.join(outputs_dir, "iforest_confusion_matrix.png")):
                with c3:
                    st.image(Image.open(os.path.join(outputs_dir, "iforest_confusion_matrix.png")), use_container_width=True, caption="Isolation Forest Confusion Matrix")
                    
            st.markdown("#### Advanced Streaming Analytics")
            c4, c5 = st.columns(2)
            if os.path.exists(os.path.join(outputs_dir, "adwin_drift_detection.png")):
                with c4:
                    st.image(Image.open(os.path.join(outputs_dir, "adwin_drift_detection.png")), use_container_width=True, caption="ADWIN Concept Drift Detection")
            if os.path.exists(os.path.join(outputs_dir, "score_distribution.png")):
                with c5:
                    st.image(Image.open(os.path.join(outputs_dir, "score_distribution.png")), use_container_width=True, caption="Anomaly Score Distribution")

# Main simulation loop
if st.session_state.simulating:
    pca_features = [f'V{i}' for i in range(1, 29)]
    feature_cols = [col for col in df_raw.columns if col not in ['Class']]
    
    while st.session_state.current_idx < len(df_raw):
        # Process 50 transactions per loop
        batch_results = []
        for _ in range(50):
            if st.session_state.current_idx >= len(df_raw):
                break
                
            idx = st.session_state.current_idx
            row = df_raw.iloc[idx]
            x = row[feature_cols].to_dict()
            
            # Extract highest PCA feature for mathematically defensible reasoning
            pca_values = {k: abs(v) for k, v in row[pca_features].to_dict().items()}
            top_feature = max(pca_values, key=pca_values.get)
            top_value = row[top_feature]
            
            # --- THE ACTUAL LIVE MODEL PIPELINE ---
            st.session_state.scaler.learn_one(x)
            x_scaled = st.session_state.scaler.transform_one(x)
            score = st.session_state.hst.score_one(x_scaled)
            st.session_state.hst.learn_one(x_scaled)
            
            # Dynamic Thresholding: 99.8th percentile of recent scores
            recent_scores = st.session_state.history['hst_score'].tail(1000)
            if not recent_scores.empty:
                THRESHOLD = np.quantile(recent_scores, 0.998)
            else:
                THRESHOLD = 0.85
                
            is_fraud = bool(score >= THRESHOLD)
            
            batch_results.append({
                'transaction_index': idx,
                'hst_score': score,
                'threshold': THRESHOLD,
                'is_fraud': is_fraud,
                'top_feature': top_feature,
                'top_value': top_value
            })
            
            st.session_state.current_idx += 1
            st.session_state.total_processed += 1
            
        new_df = pd.DataFrame(batch_results)
        st.session_state.history = pd.concat([st.session_state.history, new_df], ignore_index=True)
            
        render_dashboard()
        time.sleep(0.05)
else:
    render_dashboard()

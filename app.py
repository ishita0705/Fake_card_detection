import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import sqlite3

# ── Load assets ────────────────────────────────────────────
with open('xgb_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('feature_cols.pkl', 'rb') as f:
    feature_cols = pickle.load(f)

conn = sqlite3.connect('fraud_detection.db')
df_preds = pd.read_sql("SELECT * FROM model_predictions", conn)
df_raw   = pd.read_sql("SELECT Time, Amount, Class FROM transactions LIMIT 10000", conn)
conn.close()

# ── Page config ────────────────────────────────────────────
st.set_page_config(page_title="FraudSense", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #f8faff;
    color: #1e293b;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e3a8a, #1e40af);
}
[data-testid="stSidebar"] * { color: #e0e7ff !important; }
[data-testid="stSidebar"] .stRadio label {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    color: #bfdbfe !important;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 14px;
    padding: 18px !important;
    box-shadow: 0 2px 10px rgba(30,58,138,0.07);
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace !important;
    color: #1e40af !important;
    font-size: 1.7rem !important;
}
[data-testid="stMetricDelta"] { color: #16a34a !important; }
[data-testid="stMetricLabel"] { color: #64748b !important; }
.stButton > button {
    background: linear-gradient(135deg, #1e40af, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 14px !important;
    transition: all 0.3s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(30,64,175,0.3) !important;
}
h1 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    color: #1e3a8a !important;
}
h2, h3, h4, h5 {
    font-family: 'Syne', sans-serif !important;
    color: #1e40af !important;
}
hr { border-color: #dbeafe !important; }
.result-fraud {
    background: linear-gradient(135deg, #fff1f2, #ffe4e6);
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.result-legit {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 2px solid #22c55e;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.feature-box {
    background: white;
    border: 1px solid #dbeafe;
    border-radius: 12px;
    padding: 18px;
    font-family: 'Space Mono', monospace;
    font-size: 0.78rem;
    color: #334155;
    line-height: 2.4;
}
.insight-box {
    background: white;
    border-left: 4px solid #1e40af;
    border-radius: 0 12px 12px 0;
    padding: 18px 22px;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.9;
    box-shadow: 0 2px 10px rgba(30,58,138,0.06);
}
</style>
""", unsafe_allow_html=True)

BLUE  = '#1e40af'
LBLUE = '#dbeafe'
TEXT  = '#334155'
MUTED = '#94a3b8'
WHITE = '#ffffff'
GREEN = '#16a34a'
RED   = '#dc2626'

def styled_fig():
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor('#f8faff')
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(LBLUE)
    return fig, ax

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:24px 0 16px 0;'>
        <div style='font-size:3rem;'>🛡️</div>
        <div style='font-family:Space Mono,monospace; font-size:1rem;
                    font-weight:700; color:#bfdbfe; letter-spacing:3px;
                    margin-top:8px;'>FRAUDSENSE</div>
        <div style='font-family:Space Mono,monospace; font-size:0.6rem;
                    color:#93c5fd; margin-top:4px;'>ML DETECTION SYSTEM</div>
    </div>
    <hr style='border-color:#3b82f6; margin: 0 0 20px 0;'/>
    """, unsafe_allow_html=True)

    page = st.radio("", ["🔎  Predict", "📊  Data Insights"])

    st.markdown("""
    <div style='margin-top:40px; font-family:Space Mono,monospace;
                font-size:0.65rem; color:#93c5fd; line-height:2.2; padding:0 10px;'>
        ● XGBoost Classifier<br>
        ● SQLite Feature Engineering<br>
        ● SMOTE Balancing<br>
        ● 284,807 transactions<br>
        ● ROC-AUC: 0.9798
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 1 — PREDICT
# ══════════════════════════════════════════════════════════
if "Predict" in page:
    st.title("Transaction Checker")
    st.markdown("<p style='color:#64748b; font-size:1rem; margin-top:-12px;'>Enter transaction details to predict fraud probability</p>", unsafe_allow_html=True)
    st.divider()

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("##### 💳 Transaction Details")
        amount = st.number_input("Amount ($)", min_value=0.0, value=100.0, step=0.01)
        hour   = st.slider("Hour of Day (0–23)", min_value=0, max_value=23, value=12)
        label  = "🌙 Night transaction — elevated risk" if hour <= 5 else "☀️ Daytime transaction"
        st.caption(label)

    with col2:
        st.markdown("##### 🔢 PCA Features")
        st.caption("V14 has highest importance. Leave others as 0 if unknown.")
        v14 = st.number_input("V14 ⭐ most important", value=0.0, format="%.4f")
        v1  = st.number_input("V1",  value=0.0, format="%.4f")
        v2  = st.number_input("V2",  value=0.0, format="%.4f")
        v3  = st.number_input("V3",  value=0.0, format="%.4f")
        v17 = st.number_input("V17", value=0.0, format="%.4f")

    st.divider()
    predict = st.button("🔎  ANALYZE TRANSACTION", use_container_width=True)

    if predict:
        input_data = np.zeros(len(feature_cols))
        fi = {col: i for i, col in enumerate(feature_cols)}

        input_data[fi['Amount']]          = amount
        input_data[fi['hour_of_day']]     = hour
        input_data[fi['is_night_txn']]    = 1 if hour <= 5 else 0
        input_data[fi['log_amount']]      = np.log1p(amount)
        input_data[fi['amount_zscore']]   = (amount - 88.34) / 250.12
        input_data[fi['is_high_amount']]  = 1 if amount > 200 else 0
        input_data[fi['rolling_avg_5']]   = amount
        input_data[fi['amount_decile']]   = min(int(amount / 100) + 1, 10)
        input_data[fi['V1']]  = v1
        input_data[fi['V2']]  = v2
        input_data[fi['V3']]  = v3
        input_data[fi['V14']] = v14
        input_data[fi['V17']] = v17

        input_scaled = scaler.transform(input_data.reshape(1, -1))
        probability  = model.predict_proba(input_scaled)[0][1]
        prediction   = model.predict(input_scaled)[0]

        st.divider()
        r1, r2 = st.columns(2, gap="large")

        with r1:
            if prediction == 1:
                st.markdown(f"""
                <div class='result-fraud'>
                    <div style='font-size:2.5rem;'>🚨</div>
                    <div style='font-family:Syne,sans-serif; font-size:1.4rem;
                                font-weight:800; color:#dc2626; letter-spacing:2px;'>
                        FRAUD DETECTED</div>
                    <div style='font-family:Space Mono,monospace; font-size:2.8rem;
                                font-weight:700; color:#dc2626; margin:8px 0 4px;'>
                        {probability*100:.1f}%</div>
                    <div style='font-family:Space Mono,monospace; font-size:0.72rem;
                                color:#64748b;'>fraud probability</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='result-legit'>
                    <div style='font-size:2.5rem;'>✅</div>
                    <div style='font-family:Syne,sans-serif; font-size:1.4rem;
                                font-weight:800; color:#16a34a; letter-spacing:2px;'>
                        LEGITIMATE</div>
                    <div style='font-family:Space Mono,monospace; font-size:2.8rem;
                                font-weight:700; color:#16a34a; margin:8px 0 4px;'>
                        {probability*100:.1f}%</div>
                    <div style='font-family:Space Mono,monospace; font-size:0.72rem;
                                color:#64748b;'>fraud probability</div>
                </div>
                """, unsafe_allow_html=True)

        with r2:
            st.markdown("<br>", unsafe_allow_html=True)
            if probability >= 0.8:
                st.error("🔴 HIGH RISK — Block transaction immediately")
            elif probability >= 0.5:
                st.warning("🟡 MEDIUM RISK — Flag for manual review")
            else:
                st.success("🟢 LOW RISK — Transaction appears safe")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class='feature-box'>
                <span style='color:#94a3b8;'>amount      </span>
                <span style='color:#1e40af; font-weight:700;'>${amount:.2f}</span><br>
                <span style='color:#94a3b8;'>hour        </span>
                <span style='color:#1e40af; font-weight:700;'>{hour:02d}:00</span><br>
                <span style='color:#94a3b8;'>night_txn   </span>
                <span style='color:{"#dc2626" if hour<=5 else "#16a34a"}; font-weight:700;'>
                    {"YES 🌙" if hour<=5 else "NO ☀️"}</span><br>
                <span style='color:#94a3b8;'>high_amount </span>
                <span style='color:{"#dc2626" if amount>200 else "#16a34a"}; font-weight:700;'>
                    {"YES" if amount>200 else "NO"}</span>
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# PAGE 2 — DATA INSIGHTS
# ══════════════════════════════════════════════════════════
elif "Insights" in page:
    st.title("Data Insights")
    st.markdown("<p style='color:#64748b; font-size:1rem; margin-top:-12px;'>Model performance + dataset analysis</p>", unsafe_allow_html=True)
    st.divider()

    # ── Metrics ───────────────────────────────────────────
    y_true = df_preds['actual_label']
    y_pred = df_preds['predicted_label']
    y_prob = df_preds['fraud_probability']

    tp = int(((y_true==1) & (y_pred==1)).sum())
    fp = int(((y_true==0) & (y_pred==1)).sum())
    fn = int(((y_true==1) & (y_pred==0)).sum())
    precision = round(tp / (tp + fp) * 100, 1)
    recall    = round(tp / (tp + fn) * 100, 1)
    f1        = round(2 * precision * recall / (precision + recall), 1)
    auc       = round(roc_auc_score(y_true, y_prob) * 100, 2)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{precision}%", help="When flagged — how often correct?")
    c2.metric("Recall",    f"{recall}%",    help="Of all frauds — how many caught?")
    c3.metric("F1 Score",  f"{f1}%",        help="Balance of precision & recall")
    c4.metric("ROC-AUC",   f"{auc}%",       help="Overall model performance")

    st.divider()

    # ── Row 1: Confusion Matrix + ROC Curve ──────────────
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("##### Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = styled_fig()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legit','Fraud'],
                    yticklabels=['Legit','Fraud'],
                    linewidths=0.5, linecolor=LBLUE,
                    annot_kws={'fontsize':13, 'fontweight':'bold', 'color':'#1e3a8a'})
        ax.set_ylabel('Actual',    color=TEXT, fontsize=10)
        ax.set_xlabel('Predicted', color=TEXT, fontsize=10)
        ax.tick_params(colors=TEXT)
        st.pyplot(fig)

    with col2:
        st.markdown("##### ROC Curve")
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig, ax = styled_fig()
        ax.fill_between(fpr, tpr, alpha=0.12, color=BLUE)
        ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
                label=f'XGBoost  AUC = {auc/100:.3f}')
        ax.plot([0,1],[0,1],'--', color=MUTED, linewidth=1, label='Random guess')
        ax.set_xlabel('False Positive Rate', color=TEXT, fontsize=9)
        ax.set_ylabel('True Positive Rate',  color=TEXT, fontsize=9)
        ax.tick_params(colors=TEXT)
        ax.legend(fontsize=8, edgecolor=LBLUE)
        st.pyplot(fig)

    st.divider()

    # ── Row 2: Class Imbalance + Amount Distribution ─────
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("##### Class Imbalance")
        counts = df_raw['Class'].value_counts()
        fig, ax = styled_fig()
        bars = ax.bar(['Legit', 'Fraud'], counts.values,
                      color=[BLUE, RED], width=0.5, edgecolor='white')
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 200,
                    f'{val:,}', ha='center', color=TEXT,
                    fontweight='bold', fontsize=10)
        ax.set_ylabel('Count', color=TEXT, fontsize=9)
        ax.tick_params(colors=TEXT)
        st.pyplot(fig)

    with col2:
        st.markdown("##### Amount Distribution")
        fig, ax = styled_fig()
        ax.hist(df_raw[df_raw['Class']==0]['Amount'],
                bins=60, alpha=0.6, label='Legit', color=BLUE)
        ax.hist(df_raw[df_raw['Class']==1]['Amount'],
                bins=60, alpha=0.85, label='Fraud', color=RED)
        ax.set_yscale('log')
        ax.set_xlabel('Amount ($)', color=TEXT, fontsize=9)
        ax.set_ylabel('Count (log)', color=TEXT, fontsize=9)
        ax.tick_params(colors=TEXT)
        ax.legend(fontsize=8, edgecolor=LBLUE)
        st.pyplot(fig)

    st.divider()

    # ── Row 3: Fraud by Hour ──────────────────────────────
    st.markdown("##### Fraud Rate by Hour of Day")
    df_raw['hour'] = (df_raw['Time'] / 3600).astype(int) % 24
    hourly = df_raw.groupby('hour').agg(
        total=('Class','count'),
        fraud=('Class','sum')
    )
    hourly['fraud_rate'] = hourly['fraud'] / hourly['total'] * 100

    fig, ax = plt.subplots(figsize=(12, 3.5))
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor('#f8faff')
    colors = ['#ef4444' if r > 1.0 else BLUE for r in hourly['fraud_rate']]
    ax.bar(hourly.index, hourly['fraud_rate'], color=colors, width=0.7)
    ax.set_xlabel('Hour of Day', color=TEXT, fontsize=9)
    ax.set_ylabel('Fraud Rate (%)', color=TEXT, fontsize=9)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color(LBLUE)
    ax.set_xticks(range(0, 24))
    st.pyplot(fig)

    st.divider()

    # ── Risk Bucket Table ─────────────────────────────────
    st.markdown("##### Risk Bucket Analysis")
    df_preds['risk_bucket'] = pd.cut(
        df_preds['fraud_probability'],
        bins=[-0.01, 0.5, 0.8, 1.01],
        labels=['🟢 Low Risk', '🟡 Medium Risk', '🔴 High Risk']
    )
    risk_table = df_preds.groupby('risk_bucket', observed=True).agg(
        Total          =('actual_label','count'),
        Actual_Frauds  =('actual_label','sum'),
        Avg_Probability=('fraud_probability','mean')
    ).round(3)
    risk_table['Fraud_Rate_%'] = (
        risk_table['Actual_Frauds'] / risk_table['Total'] * 100
    ).round(2)
    st.dataframe(risk_table, use_container_width=True)

    st.divider()
    st.markdown(f"""
    <div class='insight-box'>
        💡 <b>Why Recall matters more than Accuracy</b><br><br>
        A model predicting <b style='color:{BLUE}'>Legit</b> for everything
        gets <b style='color:{BLUE}'>99.8% accuracy</b> but catches
        <b style='color:{RED}'>zero fraud</b>.<br>
        Our model catches <b style='color:{GREEN}'>{recall}% of all real fraud cases</b>
        — that's what matters in production.
    </div>
    """, unsafe_allow_html=True)
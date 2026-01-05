from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from fad_streaming.config import PATHS
from fad_streaming.drift.psi import compute_psi
from fad_streaming.features import FEATURE_SPEC
from fad_streaming.storage import connect, read_alerts, read_recent

st.set_page_config(page_title="Fraud Anomaly Streaming Dashboard", layout="wide")

st.title("Fraud Detection – Anomali Tespiti (Streaming Simülasyonu)")

db_path = Path(st.sidebar.text_input("SQLite DB Path", "data/stream.db"))
limit = st.sidebar.slider("Recent rows", 200, 5000, 2000, 200)
alerts_limit = st.sidebar.slider("Alerts rows", 50, 1000, 200, 50)

refresh = st.sidebar.slider("Auto refresh (sec)", 1, 15, 3, 1)

model_threshold = None
threshold_note = ""
if (PATHS.artifacts_dir / "isoforest_bundle.joblib").exists():
    bundle = joblib.load(PATHS.artifacts_dir / "isoforest_bundle.joblib")
    model_threshold = float(bundle.threshold)
    threshold_note = "Threshold (IsoForest bundle)"
elif (PATHS.artifacts_dir / "autoencoder_bundle.joblib").exists():
    bundle = joblib.load(PATHS.artifacts_dir / "autoencoder_bundle.joblib")
    model_threshold = float(bundle.threshold)
    threshold_note = "Threshold (AutoEncoder bundle)"

# auto-refresh
st.caption(f"Auto refresh: every {refresh}s")
st_autorefresh = st.experimental_data_editor  # dummy to avoid lint
st.experimental_rerun  # keep reference
st.experimental_singleton  # keep reference
st.experimental_fragment  # keep reference
# streamlit's official autorefresh helper is in streamlit-extras; avoid extra deps.
# Minimal approach: use a button + meta refresh substitute:
st.markdown(
    f"<meta http-equiv='refresh' content='{refresh}'>",
    unsafe_allow_html=True,
)

if not db_path.exists():
    st.warning("DB bulunamadı. Önce `python scripts/run_streaming.py ...` çalıştırın.")
    st.stop()

con = connect(db_path)
df_recent = read_recent(con, limit=limit)
df_alerts = read_alerts(con, limit=alerts_limit)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Recent rows", len(df_recent))
kpi2.metric("Alerts (recent)", int(df_recent["is_alert"].sum()) if len(df_recent) else 0)
kpi3.metric("Alerts (table)", len(df_alerts))
if model_threshold is not None:
    kpi4.metric("Model threshold", f"{model_threshold:.6f}")
else:
    kpi4.metric("Model threshold", "N/A")

left, right = st.columns([2, 1])

with left:
    st.subheader("Anomaly Score – Son İşlemler")
    if len(df_recent):
        fig = px.scatter(
            df_recent.sort_values("id"),
            x="id",
            y="anomaly_score",
            hover_data=["ts", "tx_id", "card_id", "amount", "country", "mcc", "channel", "is_alert", "is_fraud"],
        )
        st.plotly_chart(fig, use_container_width=True)

        if model_threshold is not None:
            st.caption(threshold_note)

    st.subheader("Recent Transactions (table)")
    st.dataframe(df_recent.head(300), use_container_width=True)

with right:
    st.subheader("Alerts")
    st.dataframe(df_alerts, use_container_width=True)

    st.subheader("Drift (PSI)")
    st.caption("Referans: ilk 10.000 satır (varsa). Current: son pencere (limit).")

    # Reference window: earliest from current recent df (approx) OR fallback from recent slice
    # For a robust ref, you would store train reference separately.
    if len(df_recent) >= 500:
        ref = df_recent.sort_values("id").head(min(10000, len(df_recent)))
        cur = df_recent.sort_values("id").tail(min(2000, len(df_recent)))

        # PSI expects raw feature columns
        for c in FEATURE_SPEC.all_cols:
            if c not in ref.columns:
                # streaming DB table has raw cols except maybe
                pass

        psi = compute_psi(
            ref_df=ref,
            cur_df=cur,
            numeric_cols=FEATURE_SPEC.num_cols,
            cat_cols=FEATURE_SPEC.cat_cols,
        )
        psi_df = pd.DataFrame({"feature": list(psi.keys()), "psi": list(psi.values())}).sort_values("psi", ascending=False)
        st.dataframe(psi_df, use_container_width=True)

        fig2 = px.bar(psi_df, x="feature", y="psi")
        st.plotly_chart(fig2, use_container_width=True)

        st.caption("Kaba yorum: PSI < 0.1 düşük, 0.1–0.25 orta, >0.25 yüksek drift göstergesi.")
    else:
        st.info("Drift için yeterli veri yok (en az ~500 satır).")

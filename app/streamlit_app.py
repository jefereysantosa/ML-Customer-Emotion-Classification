from pathlib import Path

import pandas as pd
import streamlit as st

from customer_emotion.inference.predictor import EmotionPredictor

MODEL_DIRECTORY = Path(__file__).resolve().parents[1] / "artifacts" / "models" / "final"

st.set_page_config(page_title="Customer Emotion Classification", page_icon=None)
st.title("Customer Emotion Classification")
st.caption("Group 8 — PRDECT-ID, TF-IDF, dan Scikit-learn")
st.write(
    "Prediksi merepresentasikan ekspresi emosi dalam teks, "
    "bukan kondisi psikologis atau karakter penulis."
)

model_ready = (MODEL_DIRECTORY / "MLmodel").is_file()
if model_ready:
    st.success("Model final tersedia untuk inferensi.")
else:
    st.info("Model final belum tersedia. Antarmuka akan aktif setelah model dikemas oleh tim.")

review = st.text_area("Teks ulasan", placeholder="Tulis ulasan produk berbahasa Indonesia")
uploaded_file = st.file_uploader("Atau unggah CSV dengan kolom Customer Review", type=["csv"])
submitted = st.button("Klasifikasikan", disabled=not model_ready)

if submitted:
    try:
        predictor = EmotionPredictor.load(MODEL_DIRECTORY)
        if uploaded_file is not None:
            results = predictor.predict_csv(pd.read_csv(uploaded_file))
            st.dataframe(results, use_container_width=True)
        elif review.strip():
            result = predictor.predict_one(review)
            st.metric("Emosi", result.emotion)
            st.progress(result.confidence, text=f"Keyakinan: {result.confidence:.1%}")
            if result.needs_review:
                st.warning("Prediksi perlu ditinjau karena keyakinan model berada di bawah ambang.")
            if result.probabilities:
                st.bar_chart(result.probabilities)
        else:
            st.error("Masukkan teks ulasan atau unggah CSV terlebih dahulu.")
    except NotImplementedError as error:
        st.info(str(error))

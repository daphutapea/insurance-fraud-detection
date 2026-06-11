"""Main entry point — Insurance Fraud Detection Streamlit app.

Multipage navigation via a sidebar radio (Hacktiv8 reference pattern, P1W4D1PM):
each page module exposes an `app()` function, and we dispatch to the selected one.

Run locally:   streamlit run app.py
"""
import streamlit as st
import eda
import prediction
from PIL import Image

st.set_page_config(
    page_title='Insurance Fraud Detection',
    page_icon='🚗',
    layout='wide',
)


def home():
    st.title('🚗 Auto-Insurance Fraud Detection')
    st.write("""
    Created by **Daffa Narendra Hutapea** — Hacktiv8 DSFT, Phase 1 Milestone 2.

    This app serves a machine-learning **screening tool** that estimates the probability
    that an auto-insurance claim is fraudulent, to help a claims team prioritize which
    claims to investigate.
    """)

    img = Image.open("Insurance.jpg")

    # Membuat 3 kolom dengan rasio lebar (1:2:1)
    # Kolom tengah dibuat lebih lebar agar gambar terlihat jelas
    col1, col2, col3 = st.columns([1, 2, 1])

    # Masukkan gambar ke dalam kolom kedua (tengah)
    with col2:
        st.image(img, caption="Insurance", width=250)
        
    st.subheader('How to use')
    st.markdown("""
    - **EDA** : explore the dataset and the patterns that drive the model.
    - **Prediction** : enter a claim's details and get a fraud probability + investigation priority.
    """)
    st.subheader('About the model')
    st.markdown("""
    - **Algorithm:** XGBoost (tuned), selected over Decision Tree, Random Forest, KNN, and SVM
      by 5-fold cross-validated F1.
    - **Pipeline:** preprocessing (imputation, scaling, encoding) + SMOTE + classifier, all bundled —
      so it accepts raw inputs directly.
    - **Operating point:** flags claims at a **0.26** probability threshold (recall-leaning), because for
      a screening tool a missed fraud costs more than a false alarm.
    """)
    st.info('This is a decision-support tool. A "FRAUD" flag is not a final decision — '
            'flagged claims should always be validated by a human investigator.')


PAGES = {
    'Home': home,
    'EDA': eda.app,
    'Prediction': prediction.app,
}

st.sidebar.title('Navigation')
selection = st.sidebar.radio('Go to', list(PAGES.keys()))
st.sidebar.markdown('---')
st.sidebar.caption('P1M2 — Insurance Fraud Detection\nHacktiv8 Data Science Fulltime')

# Dispatch to the selected page
PAGES[selection]()

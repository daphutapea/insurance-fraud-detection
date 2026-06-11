"""Prediction page - Insurance Fraud Detection.

Follows the Hacktiv8 reference pattern (P1W4D1PM): a `user_input()` that builds a
one-row DataFrame from widgets, then `model.predict` / `predict_proba`.

The model is the full imblearn Pipeline (preprocessor + SMOTE + tuned XGBoost) saved
from the modeling notebook, so it accepts RAW inputs. No manual encoding/scaling here.
"""
import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st


# Paths & constants

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, 'best_model.joblib')
COLS_PATH = os.path.join(HERE, 'expected_columns.joblib')
DATA_PATH = os.path.join(HERE, 'Insurance.csv')

# Operating threshold from the modeling notebook's Section 9.6 (recall-leaning):
# for a screening tool, a missed fraud (FN) costs more than a false alarm (FP),
# so we flag at 0.26 rather than the default 0.5. The human investigator is the
# precision backstop.
OPERATING_THRESHOLD = 0.26



# Cached loaders

@st.cache_resource
def load_model():
    """Load the fitted pipeline and the list of columns it expects."""
    model = joblib.load(MODEL_PATH)
    expected_columns = joblib.load(COLS_PATH)
    return model, expected_columns


@st.cache_data
def load_reference():
    """Load the raw dataset (with '?' -> NaN) to populate dropdown options & defaults."""
    df = pd.read_csv(DATA_PATH).replace('?', np.nan)
    return df



# Pure, testable input assembly (no Streamlit dependency)

def build_input_df(values: dict, expected_columns) -> pd.DataFrame:
    """Turn a dict of raw human inputs into a one-row DataFrame the model expects.

    Replicates the notebook's feature engineering:
      - capital_net = capital_gains + capital_loss
      - vehicle_age is provided directly
    Then reindexes to the exact `expected_columns` (order + completeness).
    """
    row = dict(values)                                                      # shallow copy
    # Engineered feature: net capital position
    row['capital_net'] = row.pop('capital_gains', 0) + row.pop('capital_loss', 0)
    # Assemble single-row frame and align to the model's expected schema
    df = pd.DataFrame([row])
    df = df.reindex(columns=expected_columns)                               # enforce order; missing -> NaN (pipeline imputes)
    return df


def predict_one(model, input_df, threshold: float = OPERATING_THRESHOLD):
    """Return (label, probability, priority, recommendation) for a one-row frame."""
    proba = float(model.predict_proba(input_df)[0, 1])
    flagged = proba >= threshold
    if flagged:
        if proba >= 0.70:
            priority = 'High'
            recommendation = 'HIGH PRIORITY - strong fraud signal, investigate first.'
        else:
            priority = 'Medium'
            recommendation = 'MEDIUM PRIORITY - moderate suspicion, queue for review.'
        label = 'FRAUD (flag for investigation)'
    else:
        priority = 'Low'
        recommendation = 'LOW RISK - auto-approve (optionally keep for a random spot-audit).'
        label = 'NON-FRAUD'
    return label, proba, priority, recommendation



# Streamlit page

def app():
    st.header('🔎 Fraud Prediction')
    st.write("""
    Enter the details of an insurance claim below and the model will estimate the
    **probability that the claim is fraudulent**, then assign an investigation priority.
    """)
    st.caption(
        f'Operating threshold = {OPERATING_THRESHOLD:.2f} (recall-leaning, from the modeling '
        'notebook Section 9.6). This is a screening tool — always validate flagged claims manually.'
    )

    model, expected_columns = load_model()
    ref = load_reference()

    def opts(col):
        """Sorted clean category options for a column."""
        return sorted(str(v) for v in ref[col].dropna().unique())

    with st.form('claim_form'):
        st.subheader('Customer & Policy')
        c1, c2, c3 = st.columns(3)
        with c1:
            months_as_customer = st.number_input('Months as customer', 0, 600, 200)
            insured_sex = st.selectbox('Sex', opts('insured_sex'))
            insured_education_level = st.selectbox('Education level', opts('insured_education_level'))
        with c2:
            policy_state = st.selectbox('Policy state', opts('policy_state'))
            policy_csl = st.selectbox('Policy CSL', opts('policy_csl'))
            policy_deductable = st.selectbox('Policy deductable', sorted(ref['policy_deductable'].dropna().unique().tolist()))
        with c3:
            policy_annual_premium = st.number_input('Annual premium', 0.0, 5000.0, 1250.0, step=10.0)
            umbrella_limit = st.number_input('Umbrella limit', 0, 20_000_000, 0, step=1_000_000)
            insured_occupation = st.selectbox('Occupation', opts('insured_occupation'))

        c4, c5 = st.columns(2)
        with c4:
            insured_hobbies = st.selectbox('Hobby', opts('insured_hobbies'))
        with c5:
            insured_relationship = st.selectbox('Relationship', opts('insured_relationship'))

        st.subheader('Incident')
        c6, c7, c8 = st.columns(3)
        with c6:
            incident_type = st.selectbox('Incident type', opts('incident_type'))
            collision_type = st.selectbox('Collision type', opts('collision_type'))
            incident_severity = st.selectbox('Incident severity', opts('incident_severity'))
        with c7:
            authorities_contacted = st.selectbox('Authorities contacted', opts('authorities_contacted'))
            incident_state = st.selectbox('Incident state', opts('incident_state'))
            incident_city = st.selectbox('Incident city', opts('incident_city'))
        with c8:
            incident_hour_of_the_day = st.slider('Incident hour', 0, 23, 12)
            number_of_vehicles_involved = st.slider('Vehicles involved', 1, 4, 1)
            property_damage = st.selectbox('Property damage', opts('property_damage'))

        c9, c10, c11 = st.columns(3)
        with c9:
            bodily_injuries = st.slider('Bodily injuries', 0, 2, 0)
            witnesses = st.slider('Witnesses', 0, 3, 1)
        with c10:
            police_report_available = st.selectbox('Police report available', opts('police_report_available'))
            total_claim_amount = st.number_input('Total claim amount', 0, 200_000, 55_000, step=500)
        with c11:
            vehicle_age = st.slider('Vehicle age (years)', 0, 30, 10)

        st.subheader('Capital')
        c12, c13 = st.columns(2)
        with c12:
            capital_gains = st.number_input('Capital gains', 0, 150_000, 0, step=100)
        with c13:
            capital_loss = st.number_input('Capital loss (negative)', -150_000, 0, 0, step=100)

        submitted = st.form_submit_button('Predict')

    if submitted:
        values = {
            'months_as_customer': months_as_customer,
            'policy_state': policy_state,
            'policy_csl': policy_csl,
            'policy_deductable': policy_deductable,
            'policy_annual_premium': policy_annual_premium,
            'umbrella_limit': umbrella_limit,
            'insured_sex': insured_sex,
            'insured_education_level': insured_education_level,
            'insured_occupation': insured_occupation,
            'insured_hobbies': insured_hobbies,
            'insured_relationship': insured_relationship,
            'incident_type': incident_type,
            'collision_type': collision_type,
            'incident_severity': incident_severity,
            'authorities_contacted': authorities_contacted,
            'incident_state': incident_state,
            'incident_city': incident_city,
            'incident_hour_of_the_day': incident_hour_of_the_day,
            'number_of_vehicles_involved': number_of_vehicles_involved,
            'property_damage': property_damage,
            'bodily_injuries': bodily_injuries,
            'witnesses': witnesses,
            'police_report_available': police_report_available,
            'total_claim_amount': total_claim_amount,
            'vehicle_age': vehicle_age,
            'capital_gains': capital_gains,
            'capital_loss': capital_loss,
        }
        input_df = build_input_df(values, expected_columns)

        st.subheader('Model Input (raw, as sent to the pipeline)')
        st.dataframe(input_df, width='stretch')

        label, proba, priority, recommendation = predict_one(model, input_df)

        st.subheader('Prediction')
        m1, m2 = st.columns(2)
        m1.metric('Fraud probability', f'{proba:.1%}')
        m2.metric('Priority', priority)

        if priority == 'High':
            st.error(f'**{label}** — {recommendation}')
        elif priority == 'Medium':
            st.warning(f'**{label}** — {recommendation}')
        else:
            st.success(f'**{label}** — {recommendation}')

        st.caption('Reminder: this is a screening aid. A "FRAUD" flag is not a final decision.')

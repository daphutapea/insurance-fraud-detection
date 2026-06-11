"""EDA page - Insurance Fraud Detection.

Shows the key exploratory findings from the modeling notebook: target imbalance,
the two dominant fraud signals (incident_severity & insured_hobbies), and the
claim-amount distribution by class.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, 'Insurance.csv')

PALETTE = ['#8FBCBB', '#BF616A']                                            # non-fraud, fraud


@st.cache_data
def load_data():
    """Load the dataset and add a readable fraud label column."""
    df = pd.read_csv(DATA_PATH).replace('?', np.nan)
    df['fraud_label'] = df['fraud_reported'].map({'Y': 'Fraud', 'N': 'Non-Fraud'})
    return df


def app():
    st.header('📊 Exploratory Data Analysis')
    st.write("""
    Exploration of the auto-insurance claims dataset (1,000 claims). These are the
    patterns that drive the model — most importantly, *which* features separate fraud
    from legitimate claims.
    """)

    df = load_data()

    # Raw data preview (reference convention: checkbox to show raw data) 
    if st.checkbox('Show raw data'):
        st.subheader('Raw data')
        st.dataframe(df.head(50), width='stretch')
    st.caption(f'Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns')

    # 1. Target distribution 
    st.subheader('1. Target Distribution — Class Imbalance')
    counts = df['fraud_label'].value_counts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    counts.plot.pie(autopct='%.1f%%', colors=PALETTE, ax=ax1, ylabel='')
    ax1.set_title('Proportion')
    sns.countplot(data=df, x='fraud_label', order=['Non-Fraud', 'Fraud'],
                  hue='fraud_label', palette=PALETTE, legend=False, ax=ax2)
    ax2.set_title('Count'); ax2.set_xlabel('')
    st.pyplot(fig)
    st.markdown('**Insight:** ~75% non-fraud vs ~25% fraud — an imbalance handled with SMOTE inside the pipeline.')

    # 2. The dominant signal: incident_severity 
    st.subheader('2. Fraud Rate by Incident Severity (the dominant signal)')
    sev = (df.groupby('incident_severity')['fraud_reported']
             .apply(lambda s: (s == 'Y').mean() * 100)
             .sort_values(ascending=False))
    fig2, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=sev.index, y=sev.values, hue=sev.index, palette='flare', legend=False, ax=ax)
    ax.set_ylabel('Fraud rate (%)'); ax.set_xlabel('')
    for i, v in enumerate(sev.values):
        ax.text(i, v + 0.5, f'{v:.0f}%', ha='center', fontweight='bold')
    st.pyplot(fig2)
    st.markdown('**Insight:** `Major Damage` has a far higher fraud rate — the model leans heavily on this feature, '
                'which also creates a **blind spot for low-severity fraud**.')

    # 3. The #2 signal: insured_hobbies
    st.subheader('3. Fraud Rate by Hobby (the #2 signal)')
    hob = (df.groupby('insured_hobbies')['fraud_reported']
             .apply(lambda s: (s == 'Y').mean() * 100)
             .sort_values(ascending=False))
    fig3, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(y=hob.index, x=hob.values, hue=hob.index, palette='crest', legend=False, ax=ax)
    ax.set_xlabel('Fraud rate (%)'); ax.set_ylabel('')
    st.pyplot(fig3)
    st.markdown('**Insight:** a few hobbies (e.g. *chess*, *cross-fit*) show strikingly high fraud rates — '
                'this is the second most important feature in the model.')

    # 4. Claim amount by class
    st.subheader('4. Total Claim Amount by Class')
    fig4, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=df, x='fraud_label', y='total_claim_amount',
                order=['Non-Fraud', 'Fraud'], hue='fraud_label', palette=PALETTE, legend=False, ax=ax)
    ax.set_xlabel(''); ax.set_ylabel('Total claim amount')
    st.pyplot(fig4)
    st.markdown('**Insight:** fraudulent claims skew toward higher totals — consistent with inflated claims.')

    # Optional interactive explorer
    st.subheader('5. Explore a Feature Yourself')
    cat_cols = ['incident_type', 'collision_type', 'authorities_contacted',
                'insured_sex', 'insured_relationship', 'policy_state']
    choice = st.selectbox('Pick a categorical feature', cat_cols)
    ct = pd.crosstab(df[choice], df['fraud_label'], normalize='index') * 100
    fig5, ax = plt.subplots(figsize=(9, 4))
    ct[['Non-Fraud', 'Fraud']].plot(kind='bar', stacked=True, color=PALETTE, ax=ax)
    ax.set_ylabel('Percentage (%)'); ax.set_xlabel(''); ax.legend(title='')
    plt.xticks(rotation=30, ha='right')
    st.pyplot(fig5)

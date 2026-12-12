"""Aggregate research dashboard. Run: streamlit run app/streamlit_app.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plotly.express as px
import streamlit as st
from app.research import performance, ranking, review, shap_importance

st.set_page_config(page_title='MediMate | Waitlist Research', page_icon='🩺', layout='wide')
st.markdown('''<style>
.block-container {max-width:1180px;padding-top:2rem;}
h1,h2,h3 {color:#16324f;letter-spacing:-.025em;}
div[data-testid="stMetric"] {background:white;border:1px solid #dce8ed;border-radius:16px;padding:20px;}
.hero {background:linear-gradient(120deg,#16324f,#00695c);color:white;padding:32px;border-radius:22px;margin-bottom:24px;}
.hero h1 {color:white;} .eyebrow {letter-spacing:.16em;font-size:.8rem;font-weight:700;}
</style>''', unsafe_allow_html=True)


def go(page):
    st.session_state.page = page


def home():
    st.markdown('''<div class="hero"><div class="eyebrow">MEDIMATE FOUNDATION · BREAK THROUGH TECH AI STUDIO</div>
    <h1>MediMate — Kidney Transplant Waitlist Risk Prediction</h1>
    <p>Exploring how machine learning can identify patterns in adverse waitlist outcomes.</p></div>''', unsafe_allow_html=True)
    left, right = st.columns(2)
    left.metric('Original OPTN records', '494,862')
    right.metric('Processed modeling records', '439,887')
    st.caption('Different stages of the workflow. Sources: project README and processed dataset metadata.')
    st.subheader('What are we studying?')
    st.write('Adverse outcomes are death or removal from the kidney transplant waitlist because a candidate was too sick for transplant.')
    for col, title, text in zip(st.columns(2), ['Logistic Regression', 'Random Forest'], [
        'An interpretable baseline that learns weighted relationships between features and the outcome.',
        'An ensemble of decision trees that captures more complex patterns.']):
        with col:
            with st.container(border=True):
                st.subheader(title)
                st.write(text)
    st.button('Explore model performance →', type='primary', on_click=go, args=('Model Performance',))
    st.caption('Healthcare 1C · MediMate Foundation · Break Through Tech AI Studio. Existing research findings; no new patient predictions.')


def model_performance():
    st.title('Model Performance')
    st.caption('Original Baseline B · 51 processed features · held-out evaluation · stratified 80/20 split, seed 42')
    data = performance()
    for col, row in zip(st.columns(2), data.to_dict('records')):
        with col:
            with st.container(border=True):
                st.subheader(row['Model'])
                st.metric('Average precision', f"{row['Average Precision']:.5f}")
                st.metric('ROC-AUC', f"{row['ROC-AUC']:.5f}")
                st.metric('Adverse recall at 0.50', f"{row['Recall at 0.50']:.0%}")
    metric = st.selectbox('Choose a metric to compare', ['Average Precision', 'ROC-AUC', 'Recall at 0.50'])
    fig = px.bar(data, x='Model', y=metric, color='Model', text_auto='.5f' if metric != 'Recall at 0.50' else '.0%', color_discrete_sequence=['#16324f', '#00897b'])
    fig.update_layout(showlegend=False, yaxis_range=[0, 1], height=340)
    if metric == 'Recall at 0.50': fig.update_yaxes(tickformat='.0%')
    st.plotly_chart(fig, width='stretch')
    left, right = st.columns(2)
    left.info('Average precision summarizes finding adverse outcomes while limiting false alarms across cutoffs. Higher is better.')
    right.info('ROC-AUC measures how well the model ranks adverse outcomes above other outcomes: 0.5 is chance ranking; 1.0 is perfect.')
    st.warning('Why zero recall? Only about 4% of modeling outcomes were adverse. Neither original baseline assigned an adverse score at or above 0.50, so both missed every adverse event at that cutoff. About 96% accuracy alone would hide this failure.')
    with st.expander('Evaluation sources and limitations'):
        st.write('Sources: models/logistic_regression_baseline_b_metadata.json and models/random_forest_baseline_b_metadata.json. Average precision is AP, not trapezoidal PR-AUC. These results describe the original uncalibrated baselines, not the separate experiments below.')
        st.write('Retrospective results are not clinical validation. Upstream preprocessing provenance and repeat-patient leakage remain unresolved. Baseline B includes demographics and geography; fairness requires separate evaluation.')


def explainability():
    st.title('Model Explainability')
    st.subheader('A · Which features influenced the model?')
    data = shap_importance()
    fig = px.bar(data.sort_values('Mean absolute SHAP'), x='Mean absolute SHAP', y='Feature', orientation='h', text_auto='.3f', color_discrete_sequence=['#00897b'])
    fig.update_layout(height=300, xaxis_title='Mean absolute SHAP value (log-odds units)')
    st.plotly_chart(fig, width='stretch')
    st.write('Larger bars indicate greater average influence on Logistic Regression Baseline B. They do not show whether a feature raises or lowers risk, and they do not establish causation.')
    st.caption('Saved output: notebooks/logistic_regression_feature_importance.ipynb. Three documented features shown. ETHCAT_1 is one encoded ethnicity indicator, not the combined influence of all categories. No new SHAP calculations.')
    st.caption('No reusable saved Random Forest SHAP chart was found; none is generated for this demo.')
    st.divider()
    st.subheader('B · Ranking can reveal concentrated risk')
    result = ranking()
    left, right = st.columns(2)
    left.metric('Adverse outcomes captured in top 10%', f"{result['test_top_decile_event_capture']:.2%}")
    right.metric('Event-rate lift over test average', f"{result['test_top_decile_lift']:.2f}×")
    st.write('The highest-scored tenth of test records contained nearly three tenths of all adverse outcomes. Its adverse-event rate was about 2.89 times the test average.')
    st.caption('Issue #39 · development-fitted Random Forest Baseline B with sigmoid calibration. Source: outputs/issue_39/results_summary.json. Separate from the original baseline evaluation.')
    st.divider()
    st.subheader('C · A hypothetical review-capacity scenario')
    result = review()
    values = [f"{result['split_sizes']['test']:,}", f"{result['selected_test_n']:,}", f"{int(result['test_result']['tp']):,}", f"{result['test_result']['recall']:.1%}"]
    for col, label, value in zip(st.columns(4), ['Test records', 'Selected for review', 'Adverse outcomes captured', 'Share of adverse outcomes captured'], values):
        col.metric(label, value)
    st.write('This illustrates prioritizing a limited review queue. The review fraction was selected on validation data using a hypothetical missed-event cost of 10 times a false alarm, then evaluated on the held-out test set.')
    st.caption('person_2 · separately fitted Random Forest Baseline B with isotonic calibration. Source: outputs/person_2/summary.json. Different from Issue #39; its own top-decile capture was 27.81% with 2.78× lift.')
    st.warning('Review prioritization is a research scenario, not an approved clinical decision or organ-allocation system. Clinical benefit and fairness are not established.')


with st.sidebar:
    st.title('MediMate')
    st.caption('WAITLIST RESEARCH')
    pages = ['Home', 'Model Performance', 'Model Explainability']
    if st.session_state.get('page') not in pages:
        st.session_state.page = 'Home'
    for key in ('profile', 'results', 'processed'):
        st.session_state.pop(key, None)
    page = st.radio('Navigation', pages, key='page')
    st.divider()
    st.caption('Aggregate results only. No patient inputs, live predictions, or model loading.')
st.caption('RESEARCH DEMONSTRATION · Not clinically validated · Not medical advice')
try:
    {'Home': home, 'Model Performance': model_performance, 'Model Explainability': explainability}[page]()
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Research artifact unavailable or invalid: {exc}. Restore the documented aggregate files to display this section.')

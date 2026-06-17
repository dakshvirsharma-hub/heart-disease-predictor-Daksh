import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Cardiac Risk Reader",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# Load artifacts
# ----------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("column.pkl")
    return model, scaler, columns

model, scaler, expected_columns = load_artifacts()

# ----------------------------------------------------------------------
# Styling — clinical monitor aesthetic
# ----------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,300..700&family=Space+Grotesk:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root{
    --ink:#1C2321;
    --ink-soft:#4A5550;
    --paper:#F7F5F0;
    --panel:#EFEBE2;
    --line:#D9D3C5;
    --teal:#1B6B5C;
    --teal-deep:#0F4A3F;
    --amber:#B5762A;
    --rose:#A8473A;
    --trace:#2F8F7A;
}

.stApp{
    background:
        radial-gradient(circle at 18% 8%, rgba(27,107,92,0.06), transparent 45%),
        var(--paper);
    color:var(--ink);
}

#MainMenu, footer, header{visibility:hidden;}

[data-testid="stSidebar"]{display:none;}

.block-container{
    padding-top:1.6rem;
    padding-bottom:3rem;
    max-width:1180px;
}

h1,h2,h3,h4{
    font-family:'Fraunces',serif;
    color:var(--ink);
    letter-spacing:-0.01em;
}

p, label, .stMarkdown, div{
    font-family:'Space Grotesk', sans-serif;
}

/* ---------- Masthead ---------- */
.masthead{
    display:flex;
    justify-content:space-between;
    align-items:flex-end;
    border-bottom:1.5px solid var(--ink);
    padding-bottom:14px;
    margin-bottom:6px;
}
.masthead-left{display:flex; align-items:center; gap:14px;}
.masthead-title{
    font-family:'Fraunces', serif;
    font-weight:600;
    font-size:2.05rem;
    line-height:1;
    margin:0;
    color:var(--ink);
}
.masthead-sub{
    font-family:'JetBrains Mono', monospace;
    font-size:0.72rem;
    letter-spacing:0.14em;
    text-transform:uppercase;
    color:var(--ink-soft);
    margin-top:4px;
}
.masthead-right{
    font-family:'JetBrains Mono', monospace;
    font-size:0.72rem;
    color:var(--ink-soft);
    text-align:right;
    line-height:1.5;
}
.masthead-right span{color:var(--teal); font-weight:600;}

/* ---------- ECG strip ---------- */
.ecg-wrap{
    margin:18px 0 28px 0;
    border-top:1px solid var(--line);
    border-bottom:1px solid var(--line);
    padding:6px 0;
    background:
        repeating-linear-gradient(
            to right,
            rgba(27,107,92,0.05) 0px,
            rgba(27,107,92,0.05) 1px,
            transparent 1px,
            transparent 24px
        );
}

/* ---------- Section labels ---------- */
.section-eyebrow{
    font-family:'JetBrains Mono', monospace;
    font-size:0.7rem;
    letter-spacing:0.16em;
    text-transform:uppercase;
    color:var(--teal-deep);
    margin-bottom:2px;
    display:flex;
    align-items:center;
    gap:8px;
}
.section-eyebrow::before{
    content:'';
    width:7px; height:7px;
    background:var(--teal);
    border-radius:50%;
    display:inline-block;
}
.section-title{
    font-family:'Fraunces', serif;
    font-size:1.3rem;
    font-weight:600;
    margin:0 0 14px 0;
    color:var(--ink);
}

/* ---------- Panels ---------- */
.panel{
    background:var(--panel);
    border:1px solid var(--line);
    border-radius:3px;
    padding:22px 24px;
    margin-bottom:18px;
}

/* ---------- Inputs ---------- */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"]{
    font-family:'JetBrains Mono', monospace !important;
    border-radius:2px !important;
}

[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stSlider"] label{
    font-family:'Space Grotesk', sans-serif !important;
    font-weight:500 !important;
    font-size:0.85rem !important;
    color:var(--ink) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] div div div{
    background:var(--teal) !important;
}

div[data-baseweb="select"] > div{
    border-color:var(--line) !important;
    background:#FBFAF6 !important;
    color:#1C2321 !important;
}

[data-testid="stNumberInput"] input{
    background:#FBFAF6 !important;
    border-color:var(--line) !important;
    color:#1C2321 !important;
    -webkit-text-fill-color:#1C2321 !important;
}

/* ---------- Submit button ---------- */
.stButton button, .stFormSubmitButton button{
    font-family:'Space Grotesk', sans-serif;
    font-weight:600;
    font-size:0.95rem;
    letter-spacing:0.02em;
    background:var(--ink);
    color:var(--paper);
    border:none;
    border-radius:2px;
    padding:0.7rem 1.6rem;
    width:100%;
    transition:background 0.15s ease;
}
.stButton button:hover, .stFormSubmitButton button:hover{
    background:var(--teal-deep);
    color:white;
}

/* ---------- Result card ---------- */
.verdict{
    border-radius:3px;
    padding:30px 32px;
    margin-top:8px;
    border:1.5px solid var(--ink);
    position:relative;
    overflow:hidden;
}
.verdict-elevated{
    background:linear-gradient(135deg, rgba(168,71,58,0.08), rgba(168,71,58,0.02));
    border-color:var(--rose);
}
.verdict-clear{
    background:linear-gradient(135deg, rgba(27,107,92,0.08), rgba(27,107,92,0.02));
    border-color:var(--teal);
}
.verdict-label{
    font-family:'JetBrains Mono', monospace;
    font-size:0.72rem;
    letter-spacing:0.16em;
    text-transform:uppercase;
    margin-bottom:6px;
    display:block;
}
.verdict-elevated .verdict-label{color:var(--rose);}
.verdict-clear .verdict-label{color:var(--teal-deep);}
.verdict-headline{
    font-family:'Fraunces', serif;
    font-size:1.8rem;
    font-weight:600;
    margin:0 0 10px 0;
    color:var(--ink);
}
.verdict-body{
    font-size:0.95rem;
    color:var(--ink-soft);
    max-width:640px;
    line-height:1.55;
}

/* ---------- Reading strip (input echo) ---------- */
.reading-grid{
    display:grid;
    grid-template-columns:repeat(auto-fit, minmax(120px, 1fr));
    gap:0;
    margin-top:22px;
    border-top:1px solid var(--line);
}
.reading{
    padding:14px 16px 14px 0;
    border-right:1px solid var(--line);
}
.reading:last-child{border-right:none;}
.reading-label{
    font-family:'JetBrains Mono', monospace;
    font-size:0.62rem;
    letter-spacing:0.1em;
    text-transform:uppercase;
    color:var(--ink-soft);
    display:block;
    margin-bottom:3px;
}
.reading-value{
    font-family:'JetBrains Mono', monospace;
    font-size:1.05rem;
    font-weight:600;
    color:var(--ink);
}

/* ---------- Footer note ---------- */
.disclaimer{
    font-family:'JetBrains Mono', monospace;
    font-size:0.68rem;
    color:var(--ink-soft);
    border-top:1px solid var(--line);
    margin-top:40px;
    padding-top:16px;
    line-height:1.6;
}

hr{border-color:var(--line);}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Masthead
# ----------------------------------------------------------------------
st.markdown("""
<div class="masthead">
    <div class="masthead-left">
        <div>
            <p class="masthead-title">Cardiac&nbsp;Risk&nbsp;Reader</p>
            <p class="masthead-sub">K-Nearest Neighbours &middot; Clinical Intake Model</p>
        </div>
    </div>
    <div class="masthead-right">
        MODEL <span>KNN (k=5)</span><br>
        FEATURES <span>19 / patient</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ECG decorative strip
ecg_svg = """
<svg viewBox="0 0 1200 60" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none" style="width:100%;height:46px;display:block;">
<polyline points="0,30 60,30 80,30 95,8 110,52 125,30 180,30 260,30 280,30 295,8 310,52 325,30 380,30 460,30 480,30 495,8 510,52 525,30 580,30 660,30 680,30 695,8 710,52 725,30 780,30 860,30 880,30 895,8 910,52 925,30 980,30 1060,30 1080,30 1095,8 1110,52 1125,30 1180,30 1200,30"
fill="none" stroke="#2F8F7A" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" opacity="0.85"/>
</svg>
"""
st.markdown(f'<div class="ecg-wrap">{ecg_svg}</div>', unsafe_allow_html=True)

st.markdown("""
<p style="font-size:0.92rem; color:var(--ink-soft); max-width:760px; margin-bottom:28px; line-height:1.6;">
Enter a patient's vitals and clinical markers below. The reading is generated by a
K-Nearest Neighbours classifier trained on standardised cardiac intake data &mdash;
useful as a quick triage signal, never as a substitute for clinical judgement.
</p>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Intake form
# ----------------------------------------------------------------------
with st.form("intake_form"):

    st.markdown('<p class="section-eyebrow">01 &middot; Demographics</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Patient profile</p>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50, step=1)
    with c2:
        sex = st.selectbox("Sex", ["Male", "Female"])
    with c3:
        chest_pain = st.selectbox(
            "Chest pain type",
            ["Typical Angina (TA)", "Atypical Angina (ATA)", "Non-Anginal Pain (NAP)", "Asymptomatic (ASY)"],
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-eyebrow">02 &middot; Vitals</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Resting measurements</p>', unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)
    with c4:
        resting_bp = st.number_input("Resting BP (mm Hg)", min_value=60, max_value=240, value=120, step=1)
    with c5:
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=650, value=200, step=1)
    with c6:
        max_hr = st.number_input("Max heart rate achieved", min_value=60, max_value=220, value=150, step=1)

    c7, c8, c9 = st.columns(3)
    with c7:
        fasting_bs = st.selectbox("Fasting blood sugar > 120 mg/dL", ["No", "Yes"])
    with c8:
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST-T abnormality (ST)", "Left ventricular hypertrophy (LVH)"])
    with c9:
        exercise_angina = st.selectbox("Exercise-induced angina", ["No", "Yes"])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="section-eyebrow">03 &middot; Stress test</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-title">Exercise ECG findings</p>', unsafe_allow_html=True)

    c10, c11 = st.columns(2)
    with c10:
        oldpeak = st.slider("Oldpeak (ST depression)", min_value=-3.0, max_value=7.0, value=1.0, step=0.1)
    with c11:
        st_slope = st.selectbox("ST segment slope", ["Upsloping", "Flat", "Downsloping"])

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Run reading →")

# ----------------------------------------------------------------------
# Preprocessing — rebuild the exact 19-column engineered feature row
# ----------------------------------------------------------------------
def engineer_features(age, sex, chest_pain, resting_bp, cholesterol, fasting_bs,
                       resting_ecg, max_hr, exercise_angina, oldpeak, st_slope):

    row = {col: 0 for col in expected_columns}

    # Raw numeric
    row["Age"] = age
    row["RestingBP"] = resting_bp
    row["Cholesterol"] = cholesterol
    row["FastingBS"] = 1 if fasting_bs == "Yes" else 0
    row["MaxHR"] = max_hr
    row["Oldpeak"] = oldpeak

    # Sex (one-hot, drop_first -> Sex_M)
    row["Sex_M"] = 1 if sex == "Male" else 0

    # Chest pain type (drop_first dropped TA / ASY baseline -> ATA, NAP remain;
    # dataset's reference categories are ASY, so ATA/NAP/TA are flagged, TA has no column meaning it was dropped too —
    # only ATA and NAP columns exist per column.pkl, so Typical Angina and Asymptomatic both map to all-zero baseline)
    if chest_pain.startswith("Atypical"):
        row["ChestPainType_ATA"] = 1
    elif chest_pain.startswith("Non-Anginal"):
        row["ChestPainType_NAP"] = 1
    # Typical Angina / Asymptomatic -> baseline (both flags 0)

    # Resting ECG
    if resting_ecg == "Normal":
        row["RestingECG_Normal"] = 1
    elif resting_ecg.startswith("ST-T"):
        row["RestingECG_ST"] = 1
    # LVH -> baseline (both flags 0)

    # Exercise angina
    row["ExerciseAngina_Y"] = 1 if exercise_angina == "Yes" else 0

    # ST slope
    if st_slope == "Flat":
        row["ST_Slope_Flat"] = 1
    elif st_slope == "Upsloping":
        row["ST_Slope_Up"] = 1
    # Downsloping -> baseline

    # Derived: Age group (Young < 45, Middle 45-59, Senior >= 60)
    if 45 <= age < 60:
        row["Age_Group_Middle"] = 1
    elif age >= 60:
        row["Age_Group_Senior"] = 1
    # else Young -> baseline

    # Derived: BP category (High if >= 130 mm Hg systolic resting)
    row["BP_Category_High"] = 1 if resting_bp >= 130 else 0

    # Derived: Cholesterol group (Normal <200, Elevated 200-239, High >=240)
    if 200 <= cholesterol < 240:
        row["Cholesterol_group_Elevated"] = 1
    elif cholesterol >= 240:
        row["Cholesterol_group_High"] = 1
    # else Normal -> baseline

    ordered = pd.DataFrame([[row[c] for c in expected_columns]], columns=expected_columns)
    return ordered

# ----------------------------------------------------------------------
# Run prediction
# ----------------------------------------------------------------------
if submitted:
    raw_df = engineer_features(age, sex, chest_pain, resting_bp, cholesterol, fasting_bs,
                                resting_ecg, max_hr, exercise_angina, oldpeak, st_slope)

    scaled = scaler.transform(raw_df)
    prediction = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]
    heart_disease_probability = proba[1] * 100
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)



if submitted:

    raw_df = engineer_features(
        age, sex, chest_pain,
        resting_bp, cholesterol, fasting_bs,
        resting_ecg, max_hr, exercise_angina,
        oldpeak, st_slope
    )

    scaled = scaler.transform(raw_df)

    prediction = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0]

    heart_disease_probability = proba[1] * 100
 

    if heart_disease_probability >= 80:
        risk = "🔴 High Risk"
    elif heart_disease_probability >= 60:
        risk = "🟠 Moderate Risk"
    else:
        risk = "🟢 Low Risk"

    st.subheader("🫀 Heart Disease Prediction")

    st.write(f"## {risk}")

    

    st.write("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write(f"**Age:** {age}")

    with col2:
        st.write(f"**Resting BP:** {resting_bp}")

    with col3:
        st.write(f"**Cholesterol:** {cholesterol}")

# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------
st.markdown("""
<div class="disclaimer">
NOT A DIAGNOSTIC DEVICE — output is a statistical pattern match against historical
training data and must not replace evaluation by a qualified clinician.
</div>
""", unsafe_allow_html=True)
import os
import io
import html
import base64
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import tensorflow as tf
import joblib
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_pre
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_pre

# ============================================================
# Configuration
# ============================================================
IMG_SIZE = 256
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
ADVICE = {
    0: "No signs of DR detected by this model. Continue routine eye screening as advised by your clinician.",
    1: "The model indicates mild changes. Arrange appropriate follow-up with an eye-care professional.",
    2: "The model indicates moderate changes. Please seek assessment by an ophthalmologist.",
    3: "The model indicates severe changes. Prompt ophthalmology assessment is recommended.",
    4: "The model indicates proliferative changes. Urgent ophthalmology assessment is recommended.",
}
MODEL_PATH = "best_final.keras"
GATE_PATH = "gate.joblib"

st.set_page_config(
    page_title="RetinaLab | DR Research Screening",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Styling
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --navy:#14263D; --teal:#167D83; --muted:#65758B; --line:#E3EAF1; }
html, body, [class*="css"] { font-family:'DM Sans', sans-serif; }
.stApp { background:#F5F7FA; color:#172B43; }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1450px; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#14263D; letter-spacing:-.025em; }
[data-testid="stSidebar"] { background:#14263D; }
[data-testid="stSidebar"] * { color:#F5F8FC !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 9px; border-radius:9px; }
.hero { background:linear-gradient(120deg,#14263D 0%,#203F5B 65%,#167D83 140%);
        padding:28px 32px; border-radius:20px; color:white; margin-bottom:20px;
        box-shadow:0 10px 30px rgba(20,38,61,.12); }
.hero h1, .hero h1 span, .hero [data-testid="stMarkdownContainer"] h1 {
    color:#FFFFFF !important; margin:0; font-size:2rem; opacity:1 !important;
    -webkit-text-fill-color:#FFFFFF !important; text-shadow:none !important;
}
.hero p, .hero [data-testid="stMarkdownContainer"] p {
    color:#E7F0F8 !important; margin:.45rem 0 0 0; font-size:1rem;
    opacity:1 !important; -webkit-text-fill-color:#E7F0F8 !important;
}
.hero * { opacity:1 !important; }
.eyebrow { text-transform:uppercase; font-size:.72rem; font-weight:700; letter-spacing:.13em;
           color:#78D1C9; margin-bottom:8px; }
.kpi { background:white; border:1px solid #E4EAF0; border-radius:15px; padding:17px 19px;
       box-shadow:0 3px 12px rgba(20,38,61,.035); min-height:112px; }
.kpi-label { color:#65758B; font-size:.82rem; font-weight:600; }
.kpi-value { color:#14263D; font-family:'Manrope',sans-serif; font-size:1.55rem;
             font-weight:800; margin-top:8px; }
.kpi-note { color:#7A899A; font-size:.76rem; margin-top:3px; }
.panel { background:white; border:1px solid #E4EAF0; border-radius:16px;
         padding:20px 22px; margin-bottom:16px; }
.result-box { background:#FFFFFF; border:1px solid #DDE7EE; border-left:5px solid #167D83;
              border-radius:14px; padding:18px 20px; }
.result-label { color:#65758B; font-size:.82rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
.result-value { font-family:'Manrope',sans-serif; color:#14263D; font-size:1.6rem; font-weight:800; margin:.25rem 0; }
.small-muted { color:#65758B; font-size:.87rem; }
.badge { display:inline-block; background:#E5F4F2; color:#116A70; padding:5px 10px;
         border-radius:999px; font-size:.76rem; font-weight:700; }
div[data-testid="stMetric"] { background:white; border:1px solid #E4EAF0; padding:14px 16px; border-radius:13px; }
.stButton > button, .stDownloadButton > button { border-radius:10px; font-weight:700; min-height:42px; }
hr { border-color:#E3EAF1; }

/* Contrast fixes: Streamlit widgets and alerts */
.stApp, .stApp p, .stApp label, .stApp li, .stApp span,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: #172B43;
}
.stApp [data-testid="stFileUploader"] label,
.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploader"] p {
    color: #172B43 !important;
}
.stApp [data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: 1px dashed #A9BACB !important;
    border-radius: 12px !important;
}
.stApp [data-testid="stFileUploader"] button {
    background: #FFFFFF !important;
    color: #14263D !important;
    border: 1px solid #B8C7D6 !important;
}
.stApp [data-testid="stSelectbox"] label,
.stApp [data-testid="stTextInput"] label,
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stRadio"] label {
    color: #172B43 !important;
}
.stApp [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #C9D5E0 !important;
    color: #172B43 !important;
}
.stApp [data-baseweb="select"] input,
.stApp [data-baseweb="select"] div,
.stApp [data-baseweb="select"] span {
    color: #172B43 !important;
}
.stApp [data-testid="stAlert"] {
    background-color: #FFF6D8 !important;
    border: 1px solid #E9D28A !important;
    border-radius: 12px !important;
}
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] div,
.stApp [data-testid="stAlert"] span {
    color: #493A12 !important;
}
.stApp [data-testid="stAlert"][kind="error"] {
    background-color: #FDECEC !important;
}
.stApp [data-testid="stAlert"][kind="error"] p,
.stApp [data-testid="stAlert"][kind="error"] div {
    color: #7D2020 !important;
}
.stApp [data-testid="stAlert"][kind="info"] {
    background-color: #EAF4FB !important;
}
.stApp [data-testid="stAlert"][kind="info"] p,
.stApp [data-testid="stAlert"][kind="info"] div {
    color: #173D5A !important;
}
.stApp [data-testid="stAlert"][kind="success"] {
    background-color: #E8F6EF !important;
}
.stApp [data-testid="stAlert"][kind="success"] p,
.stApp [data-testid="stAlert"][kind="success"] div {
    color: #155B3A !important;
}
.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricValue"],
.stApp [data-testid="stMetricDelta"] {
    color: #172B43 !important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
    color: #65758B !important;
}
.stApp [data-testid="stDownloadButton"] button,
.stApp [data-testid="stButton"] button {
    background: #167D83 !important;
    color: #FFFFFF !important;
    border: 1px solid #167D83 !important;
}
.stApp [data-testid="stDownloadButton"] button:hover,
.stApp [data-testid="stButton"] button:hover {
    background: #11666B !important;
    color: #FFFFFF !important;
}
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Image preprocessing and model inference
# ============================================================
def crop_black_border(img, tol=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if mask.sum() < 1000:
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def make_square(img):
    h, w = img.shape[:2]
    side = max(h, w)
    out = np.zeros((side, side, 3), dtype=img.dtype)
    out[(side-h)//2:(side-h)//2+h, (side-w)//2:(side-w)//2+w] = img
    return out

def preprocess_image(img, size=IMG_SIZE):
    img = crop_black_border(img)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(img, (0, 0), size / 30)
    img = cv2.addWeighted(img, 4, blur, -4, 128)
    img = make_square(img)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size * 0.48), 255, -1)
    return cv2.bitwise_and(img, img, mask=mask)

def decode_image(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def looks_like_fundus(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 10
    if mask.sum() < 5000:
        return False
    b, g, r = [img_bgr[..., i][mask].mean() for i in range(3)]
    return r > 1.1 * b and min(img_bgr.shape[:2]) >= 200

@st.cache_resource(show_spinner="Loading the VGG-16 model…")
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    layer = model.get_layer("block5_conv3")
    grad_model = tf.keras.Model(model.inputs, [layer.output, model.output])
    return model, grad_model

@st.cache_resource(show_spinner="Loading the retinal-image quality checker…")
def load_gate():
    extractor = MobileNetV2(
        include_top=False, pooling="avg", weights="imagenet",
        input_shape=(224, 224, 3)
    )
    clf = joblib.load(GATE_PATH)
    return extractor, clf

def fundus_probability(img_bgr, gate):
    extractor, clf = gate
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype("float32")
    features = extractor.predict(mb_pre(rgb)[None], verbose=0)
    return float(clf.predict_proba(features)[0, 1])

def predict_with_cam(grad_model, img_rgb):
    x = vgg_pre(img_rgb.astype("float32"))[None]
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x)
        idx = tf.argmax(preds[0])
        score = preds[:, idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights[0], axis=-1)
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)
    probs = np.asarray(preds.numpy()[0], dtype=float)
    probs = np.clip(probs, 0, None)
    if probs.sum() > 0:
        probs = probs / probs.sum()
    return cam, probs

def make_overlay(img_rgb, cam):
    cam = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    cam = cam * (img_rgb.sum(axis=2) > 0)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 0.62, heat, 0.38, 0)

def analyze_image(img_bgr, grad_model, gate):
    if img_bgr is None:
        raise ValueError("The selected file could not be decoded as an image.")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("Please provide a valid colour retinal image.")
    fundus_score = fundus_probability(img_bgr, gate)
    processed_bgr = preprocess_image(img_bgr)
    processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)
    cam, probs = predict_with_cam(grad_model, processed_rgb)
    grade = int(np.argmax(probs))
    return {
        "original_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "processed_rgb": processed_rgb,
        "overlay_rgb": make_overlay(processed_rgb, cam),
        "cam": cam,
        "probs": probs,
        "grade": grade,
        "dr_probability": float(1 - probs[0]),
        "fundus_score": fundus_score,
    }

def report_html(filename, result):
    grade = result["grade"]
    prob_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{p:.1%}</td></tr>"
        for name, p in zip(CLASS_NAMES, result["probs"])
    )
    return f"""<!doctype html><html><head><meta charset="utf-8">
    <title>DR Screening Research Report</title>
    <style>body{{font-family:Arial,sans-serif;max-width:820px;margin:40px auto;color:#172B43}}
    h1{{color:#14263D}}.box{{padding:18px;border:1px solid #dce5ed;border-radius:12px}}
    table{{width:100%;border-collapse:collapse;margin-top:16px}}td,th{{padding:10px;border-bottom:1px solid #e3eaf1;text-align:left}}
    .note{{color:#65758B;font-size:13px;margin-top:24px}}</style></head><body>
    <h1>Diabetic Retinopathy Screening</h1><p>Research prototype report · {datetime.now().strftime('%d %b %Y, %H:%M')}</p>
    <div class="box"><h2>{html.escape(filename)}</h2>
    <p><b>Predicted grade:</b> {CLASS_NAMES[grade]}</p>
    <p><b>Predicted-class confidence:</b> {result['probs'][grade]:.1%}</p>
    <p><b>Model DR probability estimate:</b> {result['dr_probability']:.1%}</p>
    <p>{ADVICE[grade]}</p></div>
    <h2>Class probability distribution</h2><table><tr><th>Class</th><th>Probability</th></tr>{prob_rows}</table>
    <p class="note">For research demonstration only. This model output is not a medical diagnosis and must not replace professional eye examination. Grad-CAM highlights image regions influencing the model; it does not establish clinical causation.</p>
    </body></html>"""

def kpi(label, value, note):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True
    )

# ============================================================
# Sidebar and header
# ============================================================
with st.sidebar:
    st.markdown("## ◉ RetinaLab")
    st.caption("DIABETIC RETINOPATHY · RESEARCH PROTOTYPE")
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Image Analysis", "Batch Screening", "Model Evaluation"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Model**")
    st.write("VGG-16 · 5-class grading")
    st.write("Dataset reference: APTOS 2019")
    st.caption("Research use only — not a diagnostic device.")
    st.divider()
    st.caption("RetinaLab • Research interface")

st.markdown("""
<div class="hero">
  <div class="eyebrow">RETINAL IMAGE INTELLIGENCE</div>
  <h1>Diabetic Retinopathy Screening</h1>
  <p>A research interface for five-class retinal image analysis, visual explanations and model review.</p>
</div>
""", unsafe_allow_html=True)

missing = [p for p in [MODEL_PATH, GATE_PATH] if not os.path.isfile(p)]
if missing:
    st.error("Required project file(s) not found: " + ", ".join(missing))
    st.info("Place these files in the same folder as app.py, or update MODEL_PATH / GATE_PATH near the top of the code.")
    st.stop()

# Lazy-load models only on pages that need inference
model_pages = ["Image Analysis", "Batch Screening"]
if page in model_pages:
    model, grad_model = load_model()
    gate = load_gate()

# ============================================================
# Overview
# ============================================================
if page == "Overview":
    st.markdown("### Project overview")
    st.write("A compact workspace for reviewing model predictions on retinal fundus images.")
    cols = st.columns(4)
    with cols[0]:
        kpi("MODEL ARCHITECTURE", "VGG-16", "Transfer-learning classifier")
    with cols[1]:
        kpi("OUTPUT CLASSES", "05", "No DR through Proliferative DR")
    with cols[2]:
        kpi("EXPLAINABILITY", "Grad-CAM", "Visual attention estimate")
    with cols[3]:
        kpi("INPUT", "Fundus", "JPG, JPEG or PNG")
    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Analysis workflow")
        st.markdown("""
        1. **Select an image** — upload a retinal fundus image.
        2. **Preprocess** — crop borders, resize and enhance contrast.
        3. **Predict** — estimate probabilities for five DR grades.
        4. **Review** — inspect the prediction and Grad-CAM overlay.
        5. **Export** — save a report or batch results for review.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Grade reference")
        for i, name in enumerate(CLASS_NAMES):
            st.markdown(f"**{i} · {name}**")
        st.markdown('</div>', unsafe_allow_html=True)
    st.warning("This is a research prototype. Predictions may be wrong and are not a substitute for professional eye care.")

# ============================================================
# Single image analysis
# ============================================================
elif page == "Image Analysis":
    st.markdown("### Image analysis")
    st.caption("Upload a retinal fundus image to run the existing model.")
    uploaded = st.file_uploader("Choose retinal image", type=["jpg", "jpeg", "png"], key="single_upload")
    samples = sorted([
        f for f in os.listdir("samples")
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]) if os.path.isdir("samples") else []
    sample_choice = None
    if samples:
        sample_choice = st.selectbox("Or select a project sample", ["— None —"] + samples)
    img_bgr, filename = None, None
    if uploaded is not None:
        img_bgr = decode_image(uploaded.getvalue())
        filename = uploaded.name
    elif sample_choice and sample_choice != "— None —":
        filename = sample_choice
        img_bgr = cv2.imread(os.path.join("samples", sample_choice))
    if img_bgr is None:
        st.info("Upload an image or select a sample to begin.")
    else:
        with st.spinner("Analysing retinal image…"):
            try:
                result = analyze_image(img_bgr, grad_model, gate)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.stop()
        if result["fundus_score"] < 0.5:
            st.warning(f"The image quality checker gave a low fundus score ({result['fundus_score']:.0%}). Confirm that this is a retinal fundus image before interpreting the result.")
            override = st.checkbox("I confirm this is a retinal fundus image; show the model output anyway")
            if not override:
                st.stop()
        grade = result["grade"]
        st.markdown("#### Screening summary")
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("PREDICTED GRADE", CLASS_NAMES[grade], f"Class index {grade}")
        with c2:
            kpi("CLASS CONFIDENCE", f"{result['probs'][grade]:.1%}", "Probability assigned to predicted class")
        with c3:
            kpi("DR PROBABILITY ESTIMATE", f"{result['dr_probability']:.1%}", "1 − No DR class probability")
        st.write("")
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.markdown(f'<div class="result-label">Model output · {html.escape(filename)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result-value">{html.escape(CLASS_NAMES[grade])}</div>', unsafe_allow_html=True)
        st.write(ADVICE[grade])
        st.markdown('</div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("#### Visual analysis")
        a, b, c = st.columns(3)
        with a:
            st.image(result["original_rgb"], caption="Original image", use_container_width=True)
        with b:
            st.image(result["processed_rgb"], caption="Preprocessed input", use_container_width=True)
        with c:
            st.image(result["overlay_rgb"], caption="Grad-CAM overlay", use_container_width=True)
        st.caption("Grad-CAM is an approximate visualization of model sensitivity, not proof of a clinical finding.")
        st.markdown("#### Class probability distribution")
        chart_df = pd.DataFrame({"Grade": CLASS_NAMES, "Probability": result["probs"]})
        chart = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Grade:N", sort=CLASS_NAMES, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.condition(
                alt.datum.Grade == CLASS_NAMES[grade],
                alt.value("#167D83"),
                alt.value("#B8C8D8"),
            ),
            tooltip=["Grade", alt.Tooltip("Probability:Q", format=".1%")],
        ).properties(height=280)
        st.altair_chart(chart, use_container_width=True)
        st.download_button(
            "Download screening report (HTML)",
            data=report_html(filename, result).encode("utf-8"),
            file_name=f"{os.path.splitext(filename)[0]}_screening_report.html",
            mime="text/html",
            use_container_width=False,
        )
        st.caption("Clinical disclaimer: Model predictions are experimental and must be confirmed by a qualified eye-care professional.")

# ============================================================
# Batch screening
# ============================================================
elif page == "Batch Screening":
    st.markdown("### Batch screening")
    st.caption("Upload multiple images to create a CSV of model predictions. Review every result individually.")
    uploads = st.file_uploader(
        "Choose multiple retinal images", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True, key="batch_upload"
    )
    if uploads and st.button("Analyse batch", type="primary"):
        rows = []
        progress = st.progress(0, text="Preparing batch…")
        for i, item in enumerate(uploads):
            try:
                img = decode_image(item.getvalue())
                result = analyze_image(img, grad_model, gate)
                g = result["grade"]
                rows.append({
                    "filename": item.name,
                    "predicted_grade_index": g,
                    "predicted_grade": CLASS_NAMES[g],
                    "class_confidence": round(float(result["probs"][g]), 6),
                    "estimated_dr_probability": round(result["dr_probability"], 6),
                    "fundus_quality_score": round(result["fundus_score"], 6),
                    **{f"prob_{name.lower().replace(' ', '_')}": round(float(p), 6)
                       for name, p in zip(CLASS_NAMES, result["probs"])}
                })
            except Exception as exc:
                rows.append({"filename": item.name, "error": str(exc)})
            progress.progress((i + 1) / len(uploads), text=f"Analysed {i+1} of {len(uploads)} images")
        df = pd.DataFrame(rows)
        st.session_state["batch_results"] = df
        progress.empty()
    if "batch_results" in st.session_state:
        df = st.session_state["batch_results"]
        good = df[df["predicted_grade"].notna()] if "predicted_grade" in df.columns else pd.DataFrame()
        st.dataframe(df, use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("FILES PROCESSED", str(len(df)), "Includes any files with errors")
        with c2:
            kpi("SUCCESSFUL PREDICTIONS", str(len(good)), "Predictions returned by the model")
        with c3:
            kpi("FILES WITH ERRORS", str(len(df) - len(good)), "Inspect the table for details")
        st.download_button(
            "Download batch results (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="dr_batch_screening_results.csv",
            mime="text/csv",
            use_container_width=False,
        )
        st.warning("Batch predictions are research outputs only. Do not use this CSV as a clinical diagnosis or triage decision.")

# ============================================================
# Model evaluation
# ============================================================
elif page == "Model Evaluation":

    st.markdown("### Model Evaluation")
    st.write(
        "Compare three deep-learning architectures for "
        "five-class diabetic retinopathy grading."
    )

    st.info(
        "Research evaluation only. These results are preliminary. "
        "VGG-16 was evaluated using direct resizing, and its original "
        "preprocessing must be verified before making a definitive "
        "comparison with the other models."
    )

    # --------------------------------------------------------
    # Load actual evaluation results
    # --------------------------------------------------------
    comparison_path = "final_model_comparison.csv"
    fallback_path = "results.csv"

    metrics_path = (
        comparison_path
        if os.path.isfile(comparison_path)
        else fallback_path
    )

    if os.path.isfile(metrics_path):

        try:
            metrics_df = pd.read_csv(metrics_path)

            required_columns = [
                "Model",
                "Accuracy",
                "Macro Precision",
                "Macro Recall",
                "Macro F1",
                "Quadratic Weighted Kappa"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in metrics_df.columns
            ]

            if missing_columns:
                st.error(
                    "The results file is missing these columns: "
                    + ", ".join(missing_columns)
                )
                st.stop()

            # Keep the expected models and metric columns
            metrics_df = metrics_df[required_columns].copy()

            # Convert metrics to numeric values
            metric_columns = required_columns[1:]

            for col in metric_columns:
                metrics_df[col] = pd.to_numeric(
                    metrics_df[col],
                    errors="coerce"
                )

            if metrics_df[metric_columns].isna().any().any():
                st.error(
                    "Some evaluation metrics are missing or invalid. "
                    "Please check the CSV file."
                )
                st.stop()

            # ------------------------------------------------
            # Model comparison table
            # ------------------------------------------------
            st.markdown("#### Model Comparison")

            display_df = metrics_df.copy()

            for col in metric_columns:
                display_df[col] = display_df[col].map(
                    lambda value: f"{value:.4f}"
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # ------------------------------------------------
            # Best model according to each metric
            # ------------------------------------------------
            st.markdown("#### Performance Summary")

            best_accuracy = metrics_df.loc[
                metrics_df["Accuracy"].idxmax()
            ]

            best_f1 = metrics_df.loc[
                metrics_df["Macro F1"].idxmax()
            ]

            best_kappa = metrics_df.loc[
                metrics_df["Quadratic Weighted Kappa"].idxmax()
            ]

            c1, c2, c3 = st.columns(3)

            with c1:
                kpi(
                    "BEST ACCURACY",
                    best_accuracy["Model"],
                    f"{best_accuracy['Accuracy']:.2%}"
                )

            with c2:
                kpi(
                    "BEST MACRO F1",
                    best_f1["Model"],
                    f"{best_f1['Macro F1']:.2%}"
                )

            with c3:
                kpi(
                    "BEST QUADRATIC KAPPA",
                    best_kappa["Model"],
                    f"{best_kappa['Quadratic Weighted Kappa']:.4f}"
                )

            # ------------------------------------------------
            # Interactive metric chart
            # ------------------------------------------------
            st.markdown("#### Compare Individual Metrics")

            selected_metric = st.selectbox(
                "Select evaluation metric",
                metric_columns,
                index=0
            )

            chart_df = metrics_df[["Model", selected_metric]].copy()

            chart = alt.Chart(chart_df).mark_bar(
                cornerRadiusTopLeft=6,
                cornerRadiusTopRight=6
            ).encode(
                x=alt.X(
                    "Model:N",
                    sort=None,
                    title="Model",
                    axis=alt.Axis(labelAngle=0)
                ),
                y=alt.Y(
                    f"{selected_metric}:Q",
                    title=selected_metric,
                    scale=alt.Scale(domain=[0, 1])
                ),
                color=alt.Color(
                    "Model:N",
                    legend=None
                ),
                tooltip=[
                    "Model",
                    alt.Tooltip(
                        f"{selected_metric}:Q",
                        format=".4f"
                    )
                ]
            ).properties(height=350)

            st.altair_chart(
                chart,
                use_container_width=True
            )

            # ------------------------------------------------
            # Saved comparison graph
            # ------------------------------------------------
            st.markdown("#### Overall Performance Comparison")

            graph_path = "final_model_comparison.png"

            if os.path.isfile(graph_path):
                st.image(
                    graph_path,
                    caption="Comparison of the three evaluated models",
                    use_container_width=True
                )
            else:
                st.info(
                    "final_model_comparison.png was not found. "
                    "The interactive chart above is still available."
                )

            # ------------------------------------------------
            # Download evaluation data
            # ------------------------------------------------
            st.download_button(
                "Download Model Comparison (CSV)",
                data=metrics_df.to_csv(index=False).encode("utf-8"),
                file_name="final_model_comparison.csv",
                mime="text/csv"
            )

            # ------------------------------------------------
            # Confusion matrices
            # ------------------------------------------------
            st.markdown("#### Confusion Matrices")

            confusion_files = {
                "VGG-16": "vgg16_confusion_matrix.png",
                "VGG-19": "vgg-19_confusion_matrix.png",
                "Custom CNN": "custom_cnn_confusion_matrix.png"
            }

            available_models = [
                model_name
                for model_name, image_path in confusion_files.items()
                if os.path.isfile(image_path)
            ]

            if available_models:

                tabs = st.tabs(available_models)

                for tab, model_name in zip(tabs, available_models):

                    with tab:
                        st.image(
                            confusion_files[model_name],
                            caption=f"{model_name} Confusion Matrix",
                            use_container_width=True
                        )

            else:
                st.info(
                    "No confusion matrix images were found. "
                    "Place the generated PNG files in the application folder."
                )

            # ------------------------------------------------
            # Interpretation
            # ------------------------------------------------
            st.markdown("#### Interpretation")

            st.write(
                f"Based on the currently recorded metrics, "
                f"**{best_accuracy['Model']}** has the highest "
                f"accuracy ({best_accuracy['Accuracy']:.2%})."
            )

            st.write(
                f"**{best_f1['Model']}** has the highest macro F1-score "
                f"({best_f1['Macro F1']:.2%}), while "
                f"**{best_kappa['Model']}** has the highest quadratic "
                f"weighted kappa "
                f"({best_kappa['Quadratic Weighted Kappa']:.4f})."
            )

            st.caption(
                "Accuracy measures overall correctness. Macro F1 "
                "gives equal weight to each class, while quadratic "
                "weighted kappa accounts for the ordered nature of "
                "the five DR grades. Validation metrics do not establish "
                "clinical diagnostic performance."
            )

        except Exception as exc:
            st.error(
                f"Could not display the evaluation results: {exc}"
            )

    else:
        st.warning(
            "No evaluation CSV was found. Place "
            "final_model_comparison.csv in the application folder."
        )

    st.divider()

    st.caption(
        "RetinaLab | Diabetic Retinopathy Research Prototype | "
        "For research and educational use only."
    )

    st.warning(
        "These model predictions and evaluation results are not "
        "a substitute for examination by a qualified eye-care professional."
    )
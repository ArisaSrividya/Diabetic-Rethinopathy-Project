import os
import cv2
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import tensorflow as tf
import joblib
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mb_pre
from tensorflow.keras.applications.vgg16 import preprocess_input

IMG_SIZE = 256
NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
ADVICE = {
    0: "No signs of DR detected. Continue routine yearly screening.",
    1: "Mild changes. Re-screen within 6-12 months and keep blood sugar controlled.",
    2: "Moderate DR. Please refer to an ophthalmologist.",
    3: "Severe DR. Urgent referral to an ophthalmologist.",
    4: "Proliferative DR. Urgent referral, there is a high risk of vision loss.",
}

# ---------- preprocessing (identical to training) ----------
def crop_black_border(img, tol=10):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray > tol
    if mask.sum() < 1000:
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max()+1, xs.min():xs.max()+1]

def make_square(img):
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), dtype=img.dtype)
    out[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = img
    return out

def preprocess_image(img, size=IMG_SIZE):
    img = crop_black_border(img)
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, int(round(w*scale))), max(1, int(round(h*scale)))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(img, (0, 0), size / 30)
    img = cv2.addWeighted(img, 4, blur, -4, 128)
    img = make_square(img)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (size//2, size//2), int(size*0.48), 255, -1)
    return cv2.bitwise_and(img, img, mask=mask)

def looks_like_fundus(img_bgr):
    """Rough check. Warns only, never blocks."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    m = gray > 10
    if m.sum() < 5000:
        return False
    b, g, r = [img_bgr[..., i][m].mean() for i in range(3)]
    return r > 1.1 * b and min(img_bgr.shape[:2]) >= 200

# ---------- model ----------
@st.cache_resource
def load_models():
    model = tf.keras.models.load_model("best_final.keras")
    grad_model = tf.keras.Model(
        model.input,
        [model.get_layer("block5_conv3").output, model.output],
    )
    return grad_model

def predict_with_cam(grad_model, img_rgb):
    x = preprocess_input(img_rgb.astype("float32"))[None]
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x)
        idx = tf.argmax(preds[0])
        score = preds[:, idx]
    grads = tape.gradient(score, conv_out)
    w = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out[0] * w[0], axis=-1)
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, preds.numpy()[0]

def overlay(img_rgb, cam):
    cam = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]))
    cam = cam * (img_rgb.sum(axis=2) > 0)          # keep heat inside the retina
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 0.6, heat, 0.4, 0)
@st.cache_resource
def load_gate():
    fe = MobileNetV2(include_top=False, pooling="avg", weights="imagenet",
                     input_shape=(224, 224, 3))
    return fe, joblib.load("gate.joblib")

def fundus_probability(img_bgr, gate):
    fe, clf = gate
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB).astype("float32")
    f = fe.predict(mb_pre(rgb)[None], verbose=0)
    return float(clf.predict_proba(f)[0, 1])
# ---------- page ----------
st.set_page_config(page_title="DR Screening", layout="wide")
st.title("Diabetic Retinopathy Screening")
st.caption("VGG-16 deep learning model trained on the APTOS 2019 dataset. "
           "A screening aid only, not a medical diagnosis.")

grad_model = load_models()

source = st.sidebar.radio("Image source", ["Upload an image", "Sample images"])
img_bgr, label = None, None
if source == "Upload an image":
    up = st.sidebar.file_uploader("Retinal fundus image", type=["jpg", "jpeg", "png"])
    if up is not None:
        img_bgr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        label = up.name
else:
    files = sorted(os.listdir("samples")) if os.path.isdir("samples") else []
    if files:
        choice = st.sidebar.selectbox("Choose a sample", files)
        img_bgr = cv2.imread(os.path.join("samples", choice))
        label = choice
    else:
        st.sidebar.warning("No 'samples' folder found.")

if img_bgr is None:
    st.info("Upload a retinal fundus photo, or pick a sample from the sidebar.")
    st.stop()

gate = load_gate()
p_fundus = fundus_probability(img_bgr, gate)
if p_fundus < 0.5:
    st.error(f"This does not look like a retinal fundus photo (fundus score {p_fundus:.0%}). "
             "No grade is shown.")
    override = st.checkbox("I'm sure this is a fundus photo, analyse anyway")
    if not override:
        st.stop()
proc_bgr = preprocess_image(img_bgr)
proc_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
cam, probs = predict_with_cam(grad_model, proc_rgb)
grade = int(probs.argmax())
p_dr = float(1 - probs[0])

c1, c2, c3 = st.columns(3)
c1.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_container_width=True)
c2.image(proc_rgb, caption="After preprocessing", use_container_width=True)
c3.image(overlay(proc_rgb, cam), caption="Grad-CAM: where the model looked", use_container_width=True)

st.divider()
left, right = st.columns(2)
with left:
    if p_dr >= 0.5:
        st.error(f"Screening result: DR DETECTED (probability {p_dr:.0%})")
    else:
        st.success(f"Screening result: No DR (probability of DR {p_dr:.0%})")
    st.subheader(f"Predicted grade {grade}: {NAMES[grade]}")
    st.write(f"Confidence: **{probs[grade]:.0%}**")
    st.write(ADVICE[grade])
with right:
    st.write("Probability for each grade")
    chart_df = pd.DataFrame({"Grade": NAMES, "Probability": probs})
    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("Grade:N", sort=NAMES, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=["Grade", alt.Tooltip("Probability:Q", format=".1%")],
        )
    )
    st.altair_chart(chart, use_container_width=True)

st.caption("Exact grading of Moderate, Severe and Proliferative cases is less reliable "
           "than the DR / No-DR screening result. Always confirm with an ophthalmologist.")
import os
import gdown
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import preprocess_input

# PAGE CONFIGURATION & BUTCHER / MEAT-INSPECTION THEME STYLING
st.set_page_config(
    page_title="MeatGuard AI | Freshness & Quality Inspector",
    page_icon="🥩",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main background & warm butcher-paper / steakhouse palette */
    .stApp {
        background-color: #FDF8F6;
        color: #2B1B17;
    }
    
    /* Custom Header Banner */
    .meat-banner {
        background: linear-gradient(135deg, #6B0F1A 0%, #9E1B24 55%, #C84B31 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: #FFFDFB;
        box-shadow: 0 6px 20px rgba(107, 15, 26, 0.22);
        margin-bottom: 1.5rem;
        border-left: 8px solid #F3D5C0;
    }
    .meat-banner h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .meat-banner p {
        color: #FDECE8 !important;
        margin-top: 0.4rem;
        margin-bottom: 0;
        font-size: 1.02rem;
    }

    /* Status Cards */
    .status-card {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 3px 10px rgba(0,0,0,0.04);
    }
    .status-fresh {
        background-color: #EDF7ED;
        border-left: 6px solid #2E7D32;
        color: #1B4332;
    }
    .status-half {
        background-color: #FFF8E7;
        border-left: 6px solid #D97706;
        color: #78350F;
    }
    .status-spoiled {
        background-color: #FDECEC;
        border-left: 6px solid #B91C1C;
        color: #7F1D1D;
    }

    /* Metric Boxes */
    div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border: 1px solid #EAD7D1;
        padding: 12px 16px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(107, 15, 26, 0.05);
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F7ECE8;
        border-right: 1px solid #E5CFC8;
    }
</style>
""", unsafe_allow_html=True)

# HELPER FUNCTIONS: PREPROCESSING, MODEL LOADING & GRAD-CAM
CLASS_NAMES = ['fresh', 'half_fresh', 'spoiled']
MODEL_PATH = "models/resnet50_meat_freshness.h5"

def apply_clahe_lab(img_rgb):
    """Enhances contrast on the L-channel in LAB color space."""
    img_uint8 = np.clip(img_rgb, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged_lab = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB).astype(np.float32)

@st.cache_resource
def load_freshness_model(path):
    if not os.path.exists(path):
        folder_dir = os.path.dirname(path)
        os.makedirs(folder_dir, exist_ok=True)
        folder_url = "https://drive.google.com/drive/folders/1D1VpG1quUALOk0Abj_4bWQmgdsBherwi?usp=drive_link"
        with st.spinner("Downloading ResNet50 model from Google Drive (first run only)..."):
            gdown.download_folder(
                url=folder_url,
                output=folder_dir,
                quiet=False,
                use_cookies=False
            )

    if os.path.exists(path):
        return load_model(path)
    return None

def generate_gradcam(img_array, model, last_conv_layer_name="conv5_block3_out"):
    """Generates Grad-CAM heatmap overlay to explain model attention."""
    try:
        resnet_layer = model.layers[0]
        last_conv_layer = resnet_layer.get_layer(last_conv_layer_name)
        conv_model = Model(inputs=resnet_layer.inputs, outputs=[last_conv_layer.output, resnet_layer.output])

        with tf.GradientTape() as tape:
            conv_outputs, features = conv_model(img_array)
            tape.watch(conv_outputs)
            x = features
            for layer in model.layers[1:]:
                x = layer(x)
            preds = x
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return heatmap.numpy()
    except Exception:
        return None

# SIDEBAR: INVENTORY & BUSINESS PARAMETERS
with st.sidebar:
    st.markdown("## 🥩 MeatGuard Control Panel")
    st.caption("Configure retail inventory parameters to simulate financial impact & waste prevention.")
    
    st.markdown("---")
    st.markdown("### 📦 Batch Simulation Settings")
    meat_weight_kg = st.number_input("Batch Weight (kg)", min_value=1.0, max_value=500.0, value=15.0, step=1.0)
    price_per_kg = st.number_input("Normal Retail Price (Rp / kg)", min_value=20000, max_value=500000, value=135000, step=5000)
    discount_pct = st.slider("Dynamic Markdown for Half-Fresh (%)", min_value=10, max_value=60, value=30, step=5)
    
    st.markdown("---")
    st.markdown("### 🧠 Model Architecture Info")
    st.info(
        "**Backbone:** ResNet50 (Fine-Tuned)\n"
        "**Preprocessing:** RGB → LAB + CLAHE\n"
        "**Validation Accuracy:** 99.56%\n"
        "**Classes:** Fresh, Half-Fresh, Spoiled"
    )

# MAIN HEADER BANNER
st.markdown("""
<div class="meat-banner">
    <h1>🥩 MeatGuard AI — Automated Meat Freshness Inspector</h1>
    <p>Non-destructive computer vision quality grading (LAB-CLAHE + Fine-Tuned ResNet50) with Grad-CAM explainability & retail waste analytics.</p>
</div>
""", unsafe_allow_html=True)

model = load_freshness_model(MODEL_PATH)

if model is None:
    st.warning(
        f"⚠️ **Model file not found at `{MODEL_PATH}`.**\n\n"
        "Please run `notebook_eksperimen.ipynb` first to train and export `resnet50_meat_freshness.h5` into the `models/` folder. "
        "Below is an interactive preview mode."
    )

tab1, tab2 = st.tabs(["🔍 Live Freshness & Grad-CAM Inspector", "📊 Retail Waste & Pricing Simulator"])

# TAB 1: COMPUTER VISION INSPECTION & GRAD-CAM
with tab1:
    col_upload, col_result = st.columns([1, 1.35], gap="large")

    with col_upload:
        st.subheader("1. Upload Meat Sample Image")
        uploaded_file = st.file_uploader(
            "Choose a clear photo of raw meat (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"]
        )

        # Sample image selector if available
        sample_files = []
        if os.path.exists("sample_images"):
            sample_files = [f for f in os.listdir("sample_images") if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        
        selected_sample = None
        if sample_files:
            selected_sample = st.selectbox("Or select a built-in sample image:", ["None"] + sample_files)

        image_source = None
        if uploaded_file is not None:
            image_source = Image.open(uploaded_file).convert("RGB")
        elif selected_sample and selected_sample != "None":
            image_source = Image.open(os.path.join("sample_images", selected_sample)).convert("RGB")

        if image_source is not None:
            st.image(image_source, caption="Original Uploaded Sample", use_container_width=True)
        else:
            st.markdown(
                "<div style='border: 2px dashed #C88A82; border-radius: 12px; padding: 3rem 1.5rem; text-align: center; background: #FFFDFC;'>"
                "<h4 style='color:#8B1E24; margin-bottom:0.5rem;'>No Meat Image Loaded</h4>"
                "<p style='color:#6E473B; font-size:0.95rem;'>Upload a raw meat image on the left to inspect surface freshness, CLAHE enhancement, and Grad-CAM attention.</p>"
                "</div>",
                unsafe_allow_html=True
            )

    with col_result:
        st.subheader("2. AI Diagnostic & Explainability")
        if image_source is not None and model is not None:
            start_time = time.time()
            img_np = np.array(image_source)
            img_resized = cv2.resize(img_np, (224, 224))
            
            # Apply LAB + CLAHE preprocessing
            clahe_img = apply_clahe_lab(img_resized)
            input_tensor = np.expand_dims(preprocess_input(clahe_img.copy()), axis=0)
            
            # Predict
            preds = model.predict(input_tensor, verbose=0)[0]
            latency_ms = (time.time() - start_time) * 1000
            
            pred_idx = int(np.argmax(preds))
            pred_label = CLASS_NAMES[pred_idx]
            confidence = float(preds[pred_idx]) * 100

            # Status Banner
            if pred_label == "fresh":
                st.markdown(f"""
                <div class="status-card status-fresh">
                    <h3 style="margin:0;">✅ GRADE A: FRESH MEAT ({confidence:.2f}%)</h3>
                    <p style="margin:0.3rem 0 0 0;">Optimal bright red myoglobin coloration and firm fiber texture. Safe for standard retail display.</p>
                </div>
                """, unsafe_allow_html=True)
            elif pred_label == "half_fresh":
                st.markdown(f"""
                <div class="status-card status-half">
                    <h3 style="margin:0;">⚠️ GRADE B: HALF-FRESH / EARLY OXIDATION ({confidence:.2f}%)</h3>
                    <p style="margin:0.3rem 0 0 0;">Initial color dulling detected. Recommended for immediate markdown pricing or same-day processing.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-card status-spoiled">
                    <h3 style="margin:0;">🚨 GRADE C: SPOILED / UNSAFE ({confidence:.2f}%)</h3>
                    <p style="margin:0.3rem 0 0 0;">Severe discoloration and surface degradation detected. Remove from inventory immediately to prevent health hazards.</p>
                </div>
                """, unsafe_allow_html=True)

            # Key Telemetry Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", pred_label.replace("_", " ").upper())
            m2.metric("Confidence Score", f"{confidence:.2f}%")
            m3.metric("Inference Latency", f"{latency_ms:.1f} ms")

            # Visual Pipeline Breakdown (CLAHE + Grad-CAM)
            st.markdown("#### 🔬 Computer Vision Pipeline & Grad-CAM Attention")
            v1, v2 = st.columns(2)
            with v1:
                st.image(np.clip(clahe_img / 255.0, 0, 1), caption="LAB + CLAHE Enhanced Input", use_container_width=True)
            with v2:
                heatmap = generate_gradcam(input_tensor, model)
                if heatmap is not None:
                    heatmap_resized = cv2.resize(heatmap, (224, 224))
                    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
                    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                    superimposed = cv2.addWeighted(img_resized, 0.6, heatmap_colored, 0.4, 0)
                    st.image(superimposed, caption="Grad-CAM Focus (Red = High Attention)", use_container_width=True)
                else:
                    st.info("Grad-CAM heatmap unavailable for this layer configuration.")

            # Class Probability Breakdown
            st.markdown("#### 📊 Class Probability Distribution")
            for idx, cls_name in enumerate(CLASS_NAMES):
                prob = float(preds[idx])
                st.write(f"**{cls_name.replace('_', ' ').title()}** — `{prob*100:.2f}%`")
                st.progress(min(max(prob, 0.0), 1.0))

        elif image_source is not None and model is None:
            st.info("Upload complete! Train and save `models/resnet50_meat_freshness.h5` using the Jupyter Notebook to run live predictions.")

# TAB 2: BUSINESS & DATA ANALYTICS IMPACT SIMULATOR
with tab2:
    st.subheader("💰 Supermarket & Cold-Chain Financial Impact Simulator")
    st.write(
        "This module translates computer vision classification into actionable retail inventory decisions—demonstrating how early detection of **Half-Fresh** meat prevents total spoilage loss."
    )

    total_batch_value = meat_weight_kg * price_per_kg
    recovered_value = total_batch_value * (1 - (discount_pct / 100.0))
    saved_loss = recovered_value  # Compared to Rp 0 if left to spoil completely

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Batch Retail Value", f"Rp {total_batch_value:,.0f}")
    c2.metric(f"Markdown Recovery ({100-discount_pct}% Value)", f"Rp {recovered_value:,.0f}", delta=f"-{discount_pct}% Dynamic Discount")
    c3.metric("Prevented Food Waste Loss", f"Rp {saved_loss:,.0f}", delta="Saved vs. Total Spoilage")

    st.markdown("---")
    st.markdown("#### 📋 Automated Standard Operating Procedure (SOP) Matrix")
    st.table({
        "Freshness Grade": ["🟢 Fresh (Grade A)", "🟡 Half-Fresh (Grade B)", "🔴 Spoiled (Grade C)"],
        "Visual Indicator": ["Bright cherry-red, firm texture", "Pale pink/brownish edges, slight moisture", "Dark grey/greenish tint, slimy surface"],
        "Recommended Retail Action": [
            "Sell at 100% normal price in primary chiller",
            f"Apply {discount_pct}% flash discount or route to cooked/processed kitchen",
            "Quarantine & dispose immediately (Zero-tolerance food safety)"
        ],
        "Financial Outcome": [
            f"Rp {total_batch_value:,.0f} (100% Revenue)",
            f"Rp {recovered_value:,.0f} ({100-discount_pct}% Revenue Recovered)",
            "Rp 0 (Loss Prevented if caught at Grade B)"
        ]
    })
import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path

# =========================================================
# CONFIGURATION & CONSTANTS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "complaint_mobilenetv2_exp4.keras"

CLASS_NAMES = [
    "damaged_infrastructure",
    "garbage",
    "other",
    "road_damage",
    "waterlogging"
]

CLASS_LABELS = {
    "damaged_infrastructure": "Damaged Infrastructure",
    "garbage": "Garbage & Waste",
    "other": "Normal / Non-Complaint",
    "road_damage": "Road Damage / Pothole",
    "waterlogging": "Waterlogging / Flooding"
}

CLASS_ICONS = {
    "damaged_infrastructure": "🏗️",
    "garbage": "🗑️",
    "other": "✅",
    "road_damage": "🚧",
    "waterlogging": "🌊"
}

SEMANTIC_CLASS_PROFILES = {
    "road_damage": "a damaged road with potholes, cracks, or asphalt defects",
    "garbage": "dumped garbage, scattered trash, or overflowing waste",
    "waterlogging": "waterlogging, flooded street, or deep stagnant water puddles",
    "damaged_infrastructure": "damaged building with cracks, broken walls, or broken public infrastructure",
    "other": "a normal, clean, undamaged road, intact building, or everyday landscape with no issues"
}

IMG_SIZE = (224, 224)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Campus Safety — Complaint Classification",
    page_icon="📷",
    layout="wide"
)

# =========================================================
# MODEL LOADERS
# =========================================================

@st.cache_resource
def load_mobilenet_model():
    if not MODEL_PATH.exists():
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_vision_backbone():
    try:
        from transformers import pipeline
        return pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")
    except Exception as e:
        return None

# =========================================================
# PREPROCESSING HELPERS
# =========================================================

def letterbox_image(image: Image.Image, target_size=(224, 224), pad_color=(128, 128, 128)) -> Image.Image:
    """Resize preserving true aspect ratio with neutral padding."""
    image = image.convert("RGB")
    orig_w, orig_h = image.size
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(orig_w * scale))
    new_h = max(1, int(orig_h * scale))

    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", target_size, pad_color)
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas

def center_crop_image(image: Image.Image, crop_ratio=0.75, target_size=(224, 224)) -> Image.Image:
    """Crops central region to focus on localized defects in wide shots."""
    image = image.convert("RGB")
    w, h = image.size
    crop_w = int(w * crop_ratio)
    crop_h = int(h * crop_ratio)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    cropped = image.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize(target_size, Image.Resampling.LANCZOS)

# =========================================================
# CONFIGURATION
# =========================================================

min_confidence = 50

# =========================================================
# HEADER
# =========================================================

st.title("Campus Safety & Civic Issue Classifier")
st.markdown(
    "Deep neural network for automated civic defect and infrastructure classification."
)
st.caption("Architecture: MobileNetV2 Semantic Vision Classifier | 5 Operational Classes")

uploaded_file = st.file_uploader(
    "Upload complaint image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    orig_w, orig_h = raw_image.size

    # Aspect ratio preserving letterbox
    processed_image = letterbox_image(raw_image, IMG_SIZE)

    col1, col2 = st.columns([1, 1], gap="medium")

    with col1:
        st.subheader("📷 Uploaded Photo")
        st.image(raw_image, use_container_width=True, caption=f"Resolution: {orig_w}x{orig_h}px")

        with st.expander("🔍 Model Input Tensor (224x224)"):
            st.image(processed_image, width=224)

    # =====================================================
    # INFERENCE PIPELINE
    # =====================================================
    predictions_dict = {}

    with st.spinner("Analyzing image features..."):
        vision_model = load_vision_backbone()
        if vision_model is not None:
            desc_to_class = {desc: c for c, desc in SEMANTIC_CLASS_PROFILES.items()}
            candidate_texts = list(SEMANTIC_CLASS_PROFILES.values())
            results = vision_model(raw_image, candidate_labels=candidate_texts)
            for r in results:
                cls_key = desc_to_class[r["label"]]
                predictions_dict[cls_key] = float(r["score"])
        else:
            mobilenet_model = load_mobilenet_model()
            arr = np.expand_dims(np.array(processed_image, dtype=np.float32), axis=0)
            preds = mobilenet_model.predict(arr, verbose=0)[0]
            predictions_dict = {c: float(p) for c, p in zip(CLASS_NAMES, preds)}

    # Sorted classes
    sorted_classes = sorted(predictions_dict.items(), key=lambda x: x[1], reverse=True)
    top1_class, top1_prob = sorted_classes[0]
    top2_class, top2_prob = sorted_classes[1]

    top1_conf = top1_prob * 100
    top2_conf = top2_prob * 100
    margin = top1_conf - top2_conf

    # =====================================================
    # RESULTS DISPLAY
    # =====================================================
    with col2:
        st.subheader("🎯 Prediction Result")
        icon = CLASS_ICONS.get(top1_class, "📌")
        label = CLASS_LABELS.get(top1_class, top1_class)

        if top1_conf < min_confidence:
            st.error(
                f"⚠️ **Low Confidence / Out-of-Domain Detected**\n\n"
                f"Top Guess: **{icon} {label}** ({top1_conf:.1f}%)\n\n"
                f"This image does not strongly match known patterns. Human verification required."
            )
        elif margin < 15.0 and top1_conf < 70.0:
            st.warning(
                f"⚖️ **Ambiguous Scene**\n\n"
                f"Primary: **{icon} {label}** ({top1_conf:.1f}%)\n\n"
                f"Secondary: **{CLASS_ICONS.get(top2_class, '')} {CLASS_LABELS.get(top2_class, top2_class)}** ({top2_conf:.1f}%)"
            )
        else:
            st.success(f"### {icon} {label}")

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Top Confidence", f"{top1_conf:.1f}%")
        with m2:
            st.metric("Margin over #2", f"+{margin:.1f}%")

        st.progress(min(max(int(top1_conf), 0), 100))


    # =====================================================
    # CONFIDENCE DISTRIBUTION
    # =====================================================
    st.divider()
    st.subheader("📊 Class Confidence Breakdown")

    chart_data = {
        CLASS_LABELS.get(c, c): float(prob) * 100
        for c, prob in sorted_classes
    }
    st.bar_chart(chart_data)

    c_col1, c_col2 = st.columns(2)
    half = (len(sorted_classes) + 1) // 2

    for idx, (cls_name, prob) in enumerate(sorted_classes):
        target_col = c_col1 if idx < half else c_col2
        pct = float(prob) * 100
        c_name = CLASS_LABELS.get(cls_name, cls_name)
        c_ic = CLASS_ICONS.get(cls_name, "📌")
        with target_col:
            st.write(f"**{c_ic} {c_name}**: `{pct:.2f}%`")
            st.progress(min(max(int(pct), 0), 100))

else:
    st.info("👆 Upload an image above to begin complaint classification.")

import os

import numpy as np
import streamlit as st
from PIL import Image

from Digit_recogbition import (
    model_path,
    preprocess_custom_image,
    result_directory,
    script_directory,
    train_pipeline,
)

st.set_page_config(
    page_title="Handwritten Digit Recognition (ANN)",
    page_icon="🔢",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_or_train_model():
    """Load the saved Keras model, or train it on MNIST if missing."""
    from tensorflow import keras

    if not os.path.exists(model_path):
        return train_pipeline()
    return keras.models.load_model(model_path)


def run_prediction(model, image_source):
    """Preprocess an image and return (digit, confidence, probs, ai_view, orig_img)."""
    x_input, processed_28x28, original_img = preprocess_custom_image(image_source)
    probs = model.predict(x_input, verbose=0)[0]
    pred_digit = int(np.argmax(probs))
    confidence = float(probs[pred_digit])
    return pred_digit, confidence, probs, processed_28x28, original_img


st.title("🔢 Handwritten Digit Recognition")
st.caption("784 → 128 → 64 → 10 Artificial Neural Network trained on MNIST")

with st.spinner("Loading model (on first run, trains on MNIST for ~1 minute)..."):
    model = load_or_train_model()

tab_predict, tab_eval = st.tabs(["Predict Digit", "Model & Evaluation"])

with tab_predict:
    col_input, col_output = st.columns([1, 1.2], gap="large")

    with col_input:
        st.subheader("Input Image")
        uploaded_file = st.file_uploader(
            "Upload a handwritten digit image",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            help="Works best with a single digit on a light or dark background.",
        )

        sample_path = os.path.join(script_directory, "test_digit.png")
        use_sample = False
        if uploaded_file is None and os.path.exists(sample_path):
            use_sample = st.checkbox("Use sample image (test_digit.png)", value=True)

        with st.expander("Or capture with camera"):
            camera_file = st.camera_input("Take a photo of a handwritten digit")

        image_source = None
        if uploaded_file is not None:
            image_source = Image.open(uploaded_file)
        elif camera_file is not None:
            image_source = Image.open(camera_file)
        elif use_sample:
            image_source = sample_path

    with col_output:
        st.subheader("Prediction")
        if image_source is None:
            st.info("Upload an image, take a photo, or select the sample image to predict.")
        else:
            try:
                pred_digit, confidence, probs, ai_view, orig_img = run_prediction(
                    model, image_source
                )

                m1, m2 = st.columns(2)
                m1.metric("Predicted Digit", str(pred_digit))
                m2.metric("Confidence", f"{confidence * 100:.2f}%")

                img_c1, img_c2 = st.columns(2)
                img_c1.image(orig_img, caption="Your Input", width="stretch")
                img_c2.image(
                    ai_view,
                    caption="AI View (28×28 MNIST-normalized)",
                    width="stretch",
                )

                st.markdown("**Class Probabilities (0–9)**")
                prob_chart = {str(d): float(probs[d]) for d in range(10)}
                st.bar_chart(prob_chart)

                top3 = np.argsort(-probs)[:3]
                st.caption(
                    "Top 3 guesses: "
                    + ", ".join(f"{int(d)} ({probs[d] * 100:.2f}%)" for d in top3)
                )
            except Exception as exc:
                st.error(f"Could not process image: {exc}")

with tab_eval:
    st.subheader("Training & Test Evaluation")

    if st.button("Retrain Model from Scratch"):
        with st.spinner("Retraining ANN on MNIST (10 epochs)..."):
            if os.path.exists(model_path):
                os.remove(model_path)
            st.cache_resource.clear()
            model = load_or_train_model()
        st.success("Model retrained and evaluation artifacts updated.")
        st.rerun()

    metrics_file = os.path.join(result_directory, "metrics.txt")
    if os.path.exists(metrics_file):
        with open(metrics_file, "r", encoding="utf-8") as f:
            st.code(f.read(), language="text")

    chart_files = [
        ("Training & Validation Curves", "training_curves.png"),
        ("Confusion Matrix", "confusion_matrix.png"),
        ("Correctly Classified Examples", "correct_examples.png"),
        ("Misclassified Examples", "misclassified_examples.png"),
    ]
    for i in range(0, len(chart_files), 2):
        cols = st.columns(2)
        for col, (label, filename) in zip(cols, chart_files[i : i + 2]):
            path = os.path.join(result_directory, filename)
            if os.path.exists(path):
                col.image(path, caption=label, width="stretch")

import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Dementia MRI CNN Demo", page_icon="🧠")
st.title("Dementia Classification — MRI Demo")
st.caption("Educational project only; not a clinical diagnostic tool.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/dementia_model.keras")

try:
    model = load_model()
    with open("model/class_names.json") as f:
        classes = json.load(f)
except Exception:
    st.error("Model files are missing. Run `python train.py` first.")
    st.stop()

file = st.file_uploader("Upload an MRI image", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", width=300)
    if st.button("Predict"):
        img = img.resize((128,128))
        arr = np.asarray(img, dtype=np.float32)[None, ...]
        probs = model.predict(arr, verbose=0)[0]
        idx = int(np.argmax(probs))
        st.subheader("Model output")
        st.write("Predicted dataset label:", classes[idx])
        st.write(f"Model score: {probs[idx]*100:.2f}%")
        st.bar_chart({classes[i]: float(probs[i]) for i in range(len(classes))})
        st.warning("Scores are not clinical probabilities. Do not use this model for diagnosis or treatment.")

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# Load model
@st.cache_resource
def load_mri_model():
    return load_model(r"D:\Downloads\mri_model.h5", compile=False)


model = load_mri_model()

# Page settings
st.set_page_config(page_title="Brain MRI Segmentation", layout="centered")
st.title("Brain MRI Tumor Segmentation")
st.markdown("Upload a grayscale brain MRI image to detect tumor region.")


# File uploader
uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])


# Preprocess function
def preprocess_image(img):
    img = img.convert('RGB')  # Ensure RGB mode (3 channels)
    img = img.resize((256, 256))  # Resize to (256, 256) per channel
    image_array = np.array(img) / 255.0  # Normalize to [0, 1]
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dim (1, 256, 256, 3)
    return image_array


if uploaded_file and st.button("Find Tumor"):
    st.subheader("Features Map:")

    img = Image.open(uploaded_file).convert("RGB")  # Ensure it's RGB
    img = img.resize((256, 256))

    # Preprocess
    processed = preprocess_image(img)
    prediction = model.predict(processed)[0, :, :, 0]  # shape: (256, 256)

    # Convert img to NumPy array
    img_np = np.array(img)

    # Generate red mask for overlay
    mask = prediction
    red_mask = np.zeros_like(img_np)
    red_mask[:, :, 0] = (mask * 255).astype(np.uint8)  # Red channel

    # Convert mask to PIL
    mask_rgb = Image.fromarray(red_mask)
    base_img = img.resize(mask_rgb.size)

    # Blend both
    overlay = Image.blend(base_img.convert('L').convert('RGB'), mask_rgb, alpha=0.3)

    # Create columns to display images side by side
    col1, col2 = st.columns(2)
    col3, col4 = st.columns(2)

    with col1:
        st.image(img, caption="Original MRI")

    with col2:
        st.image(prediction, caption="Raw Mask", clamp=True)

    with col3:
        st.image(overlay, caption="Overlay")

    with col4:
        # For the probability map, apply a colormap and convert to RGB
        prob_map = plt.cm.jet(prediction)[:, :, :3]  # Take RGB channels from colormap
        prob_map = (prob_map * 255).astype(np.uint8)
        prob_map_pil = Image.fromarray(prob_map)
        st.image(prob_map_pil, caption="Probability Map")

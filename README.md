# 🧠 Brain Tumor MRI Segmentation using U-Net

This project focuses on segmenting brain tumors from MRI images using a U-Net architecture, a powerful convolutional neural network designed for biomedical image segmentation. The trained model is also deployed using **Streamlit** for real-time, interactive predictions.

---

## 📌 Project Overview

- **Task**: Semantic segmentation of brain tumors in MRI scans.
- **Model**: U-Net (encoder-decoder structure with skip connections).
- **Data**: Public brain MRI datasets (e.g., BRATS).
- **Deployment**: Streamlit web app for real-time inference.
- **Input**: Grayscale brain MRI image.
- **Output**: Binary tumor mask overlaid on the original scan.

---

## 🧠 Model Architecture

- Encoder: Downsampling path using convolution + max pooling layers.
- Decoder: Upsampling path using transposed convolutions + skip connections.
- Loss Function: Binary Crossentropy / Dice Loss
- Input Size: 256x256 grayscale images
- Output: 256x256 binary mask

---

## 🚀 Deployment (Streamlit)
You can launch the app locally using:

## 📁 Folder Structure
├── 📓 brain-tumor-mri-segmentation-using-unet.ipynb   # Full notebook (training + evaluation)
├── 🚀 app.py                                          # Streamlit deployment script
├── 📄 README.md                                       # Project documentation
└── 📁 model.h5                                        # Model Url (Present at the end of the notebook)

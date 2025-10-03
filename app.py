import streamlit as st
import joblib
import cv2  # สำคัญ! ต้อง import
from PIL import Image
import numpy as np

# --- Load the trained model ---
with open("svm_image_classifier_model.pkl", "rb") as f:
    model = joblib.load(f)

# --- Streamlit UI ---
st.title("Fruit Classifier")
st.write("Upload an image of an **apple** or **orange**, and the model will predict it.")

# --- File uploader ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

# --- Define class labels ---
class_dict = {0: "Apple", 1: "Orange"}

if uploaded_file is not None:
    # แสดงภาพที่อัปโหลด
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # ปุ่มทำนาย
    if st.button("Predict"):
        # Resize ให้เป็น 100x100 เหมือนตอนฝึก
        image_resized = image.resize((100, 100))

        # แปลงเป็น numpy array
        image_array = np.array(image_resized)

        # แปลง RGB → BGR (ตามลำดับของ OpenCV)
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

        # Flatten และ reshape ให้เป็น input สำหรับโมเดล
        image_flat = image_array.flatten().reshape(1, -1)

        # ทำนาย
        prediction = model.predict(image_flat)[0]
        prediction_name = class_dict.get(prediction, "Unknown")

        # แสดงผล
        st.markdown(f"### Prediction: **{prediction_name}**")


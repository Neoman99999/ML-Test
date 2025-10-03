import streamlit as st
import joblib
import numpy as np
from PIL import Image

# โหลดโมเดล
with open("svm_image_classifier_model.pkl", "rb") as f:
    model = joblib.load(f)

# ส่วน UI
st.title("🍎🍊 Fruit Classifier")
st.write("อัปโหลดภาพผลไม้ (Apple หรือ Orange) เพื่อให้โมเดลทำนาย")

# อัปโหลดไฟล์ภาพ
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

# กำหนด class dictionary ให้ตรงกับโมเดล
class_dict = {0: "Apple", 1: "Orange"}

if uploaded_file is not None:
    # แสดงภาพที่อัปโหลด
    image = Image.open(uploaded_file).convert("RGB")  # ✅ บังคับเป็น RGB
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # ---- Preprocessing ----
    image = image.resize((100, 100))                   # resize 100x100
    image_array = np.array(image, dtype=np.float32)    # (100,100,3)
    st.write(f"DEBUG: image_array.shape = {image_array.shape}")

    # normalize pixel ให้เป็น 0-1
    image_array = image_array / 255.0

    # flatten → 1D (1, 30000 features)
    image_array = image_array.flatten().reshape(1, -1)
    st.write(f"DEBUG: after flatten = {image_array.shape}")

    # ---- Predict ----
    try:
        prediction = model.predict(image_array)[0]
        prediction_name = class_dict.get(prediction, "Unknown")
        st.success(f"### ✅ ผลลัพธ์การทำนาย : **{prediction_name}**")
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาด: {e}")

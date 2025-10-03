
import streamlit as st
import joblib
import pickle
from PIL import Image
import numpy as np
import os
print(os.getcwd())
# ---                 ---
with open("svm_image_classifier_model.pkl", "rb") as f:
    model = joblib.load(f)

# ---   UI ---
st.title("Fruit Classifier")
st.write("                   ")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png","jpeg"])

class_dict = {0: "🍎", 1: "🍊"}
if uploaded_file is not None:
    #
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)

    # ---   train feature flattened image 100x100 ---
    image = image.resize((100, 100))
    image_array = np.array(image)   # ID array
    print(image_array.shape)
    image_array = image_array.flatten().reshape(1, -1)
    
    prediction = model.predict(image_array)[0]
    prediction_name = class_dict[prediction]

    st.write(f"**Prediction:  **{prediction_name}**")

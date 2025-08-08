import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load the trained model
model = tf.keras.models.load_model('waste_classification_model.h5')

# Define class labels
class_names = ['plastic', 'organic', 'recyclable', 'hazardous']

# App title
st.title("♻️ AI-Based Waste Classifier")
st.write("Upload an image of waste material and get its classification.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# Prediction function
def predict_image(img):
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = img_array.reshape(1, 128, 128, 3)
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)
    return predicted_class, confidence

# Show image and prediction
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)

    if st.button("Predict"):
        label, conf = predict_image(image)
        st.success(f"Predicted Category: *{label}* with *{conf:.2f}* confidence 🎯")
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # needed for keras-facenet on Keras 3 (requires tf-keras)

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image
from keras_facenet import FaceNet

st.set_page_config(page_title="Face Recognition", page_icon="🙂")
st.title("Face Recognition with FaceNet")
st.write("Upload a photo (or use the camera). Faces are detected, embedded with FaceNet\nand classified with an SVM.")


@st.cache_resource
def load_resources():
    facenet = FaceNet().model
    bundle = joblib.load("face_classifier.joblib")
    cascade = cv2.CascadeClassifier(
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    return facenet, bundle["model"], bundle["classes"], cascade


facenet, clf, classes, cascade = load_resources()


def get_embedding(model, face):
    """Same preprocessing as phase 2."""
    face = face.astype("float32")
    mean, std = face.mean(), face.std()
    std = max(std, 1.0 / np.sqrt(face.size))
    face = (face - mean) / std
    emb = model.predict(np.expand_dims(face, axis=0), verbose=0)[0]
    return emb / np.linalg.norm(emb)


def recognize(rgb, threshold):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    out = rgb.copy()
    results = []
    for (x, y, w, h) in boxes:
        face = cv2.resize(rgb[y:y + h, x:x + w], (160, 160))
        emb = get_embedding(facenet, face)
        probs = clf.predict_proba([emb])[0]
        best = int(np.argmax(probs))
        name = classes[best] if probs[best] >= threshold else "Unknown"
        results.append((name, float(probs[best])))
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(out, f"{name} ({probs[best]:.2f})", (x, max(y - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    return out, results


threshold = st.sidebar.slider("Confidence threshold (below = Unknown)", 0.0, 1.0, 0.5, 0.05)
source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"]) if source == "Upload" else st.camera_input("Take a picture")

if file is not None:
    rgb = np.array(Image.open(file).convert("RGB"))
    annotated, results = recognize(rgb, threshold)
    st.image(annotated, use_container_width=True)
    if not results:
        st.warning("No face detected. Try a clearer, frontal photo.")
    for i, (name, p) in enumerate(results, 1):
        st.write(f"Face {i}: **{name}** (confidence {p:.2f})")

st.caption("Known people: " + ", ".join(classes))

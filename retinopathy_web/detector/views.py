# views.py
import joblib
import os
import numpy as np
from django.conf import settings
from django.shortcuts import render
from .forms import ImageUploadForm
from PIL import Image
import cv2

def extract_color_histogram(image):
    hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist = hist.flatten()
    return hist

def extract_edge_features(image):
    edges = cv2.Canny(image, 100, 200)
    edge_feature = np.sum(edges)
    return edge_feature

def extract_features(image):
    color_hist = extract_color_histogram(image)
    edge_feature = extract_edge_features(image)
    combined_features = np.concatenate([color_hist, [edge_feature]])
    return combined_features

def preprocess_image(image):
    img = Image.open(image)
    img = img.resize((128, 128))
    img = np.array(img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    features = extract_features(img)
    return features.reshape(1, -1)

def index(request):
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = request.FILES['image']

            model_path = os.path.join(settings.MODEL_DIR, 'hybridXGRF_model.pkl')
            scaler_path = os.path.join(settings.MODEL_DIR, 'scaler.pkl')
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
            if not os.path.exists(scaler_path):
                raise FileNotFoundError(f"Scaler dosyası bulunamadı: {scaler_path}")

            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)

            processed_image = preprocess_image(image)
            processed_image_scaled = scaler.transform(processed_image)

            if hasattr(model, 'predict_proba'):
                prediction_proba = model.predict_proba(processed_image_scaled)
                probability = prediction_proba[0][1] * 100
            else:
                prediction = model.predict(processed_image_scaled)
                probability = prediction[0] * 100

            result = f"Hasta olma olasılığınız: %{probability:.2f}"

            return render(request, 'detector/result.html', {'result': result})
    else:
        form = ImageUploadForm()
    return render(request, 'detector/index.html', {'form': form})

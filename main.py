from src.preprocessing import (
    load_images,
    augment_image,
    apply_grayscale_and_equalize,
    apply_clahe,
    apply_gaussian_blur,
    normalize_image
)
from src.feature_extraction import (
    extract_color_histogram,
    extract_edge_features,
    extract_features
)
from src.models import (
    get_classical_models,
    train_lightgbm,
    train_vgg16_model,
    train_catboost_xgboost_hybrid
)
from src.utils import evaluate_model

import numpy as np
from sklearn.model_selection import train_test_split

# --- 1. Load original images ---
# Load images from 'data/healthy' and 'data/disease' folders
healthy_images = load_images("data/healthy")
disease_images = load_images("data/disease")

# --- 2. Data Augmentation ---
# Apply augmentation only to disease images (optional)
augmented_disease_images = []
for img in disease_images:
    augmented_disease_images.extend(augment_image(img))

# Combine original + augmented data
all_images = healthy_images + disease_images + augmented_disease_images
labels = [0] * len(healthy_images) + [1] * (len(disease_images) + len(augmented_disease_images))

# --- 3. Feature Extraction ---
# Extract color histograms from all images
features = extract_features(all_images)

# --- 4. Split dataset ---
X_train, X_test, y_train, y_test = train_test_split(
    features, labels, test_size=0.2, random_state=42, stratify=labels
)

# --- 5. Train and evaluate classical ML models ---
models = get_classical_models()

for name, model in models.items():
    print(f"\nTraining model: {name}")
    model.fit(X_train, y_train)
    evaluate_model(name, model, X_test, y_test)

# --- 6. LightGBM training and evaluation ---
print("\nTraining LightGBM model...")
train_lightgbm(X_train, y_train, X_test, y_test)

# --- 7. Hybrid Model: CatBoost + XGBoost ---
print("\nTraining CatBoost + XGBoost hybrid model...")
train_catboost_xgboost_hybrid(X_train, y_train, X_test, y_test)

# --- 8. Deep Learning: VGG16 Transfer Learning ---
# For VGG16, we use the original images (not just features)
# Concatenate healthy and disease images
dl_images = healthy_images + disease_images
dl_labels = [0] * len(healthy_images) + [1] * len(disease_images)

# Convert to numpy arrays
dl_images = np.array(dl_images)
dl_labels = np.array(dl_labels)

# Train VGG16 model
print("\nTraining VGG16 deep learning model...")
train_vgg16_model(dl_images, dl_labels)

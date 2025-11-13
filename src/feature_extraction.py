import cv2
import numpy as np

def extract_edge_features(image):
    return cv2.Canny(image, 100, 200)

def extract_color_histogram(image):
    hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    return hist.flatten()

def extract_features(images):
    features = []
    for img in images:
        hist = extract_color_histogram(img)
        features.append(hist)
    return np.array(features)

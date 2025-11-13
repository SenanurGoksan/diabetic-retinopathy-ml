import cv2
import numpy as np
from keras.preprocessing.image import ImageDataGenerator

def load_images(folder_path, img_size=(224, 224)):
    import os
    images = []
    for filename in os.listdir(folder_path):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(folder_path, filename)
            img = cv2.imread(path)
            if img is not None:
                img = cv2.resize(img, img_size)
                images.append(img)
    return images

def augment_image(image):
    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    image = np.expand_dims(image, axis=0)
    it = datagen.flow(image, batch_size=1)
    aug_images = [it.next()[0].astype(np.uint8) for _ in range(5)]
    return aug_images

def apply_grayscale_and_equalize(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized_image = cv2.equalizeHist(gray_image)
    return gray_image, equalized_image

def apply_clahe(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)

def apply_gaussian_blur(image, kernel_size=(5, 5)):
    return cv2.GaussianBlur(image, kernel_size, 0)

def normalize_image(image):
    return cv2.normalize(image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

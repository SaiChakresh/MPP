import cv2
import numpy as np

def extract_shape_features(image_path):
    img = cv2.imread(image_path, 0)
    _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)

    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w)/h
    extent = area/(w*h)

    features = np.array([area, perimeter, aspect_ratio, extent], dtype=np.float32)

    # Normalize features
    features = features / (np.linalg.norm(features) + 1e-8)

    return features


import cv2
import numpy as np
from skimage.filters import frangi

def extract_venation(image_path):
    img = cv2.imread(image_path, 0)
    venation = frangi(img)
    venation = (venation * 255).astype(np.uint8)
    return venation

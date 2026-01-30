import numpy as np
import cv2

def resize_img(img: np.ndarray, scale_percent: int) -> np.ndarray:
    if scale_percent == 100:
        return img
    img_height = int(img.shape[0] * scale_percent / 100)
    img_width = int(img.shape[1] * scale_percent / 100)
    dim = (img_width, img_height)
    return cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
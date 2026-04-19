import cv2
import os
import random
from tqdm import tqdm
import numpy as np

input_dir = "datasets/images/train"
output_dir = "datasets/images_blur/train"
os.makedirs(output_dir, exist_ok=True)

def apply_motion_blur(img, kernel_size):
    kernel_motion_blur = np.zeros((kernel_size, kernel_size))
    kernel_motion_blur[int((kernel_size - 1)/2), :] = np.ones(kernel_size)
    kernel_motion_blur = kernel_motion_blur / kernel_size
    return cv2.filter2D(img, -1, kernel_motion_blur)

for filename in tqdm(os.listdir(input_dir)):
    if not filename.lower().endswith((".jpg", ".png")):
        continue
    img = cv2.imread(os.path.join(input_dir, filename))
    if random.random() < 0.4:  # 40% gambar diberi blur
        k = random.choice([5, 7, 9, 11, 13])
        img = apply_motion_blur(img, k)
    cv2.imwrite(os.path.join(output_dir, filename), img)

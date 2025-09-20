import numpy as np
import imageio.v3 as iio
import matplotlib.pyplot as plt

Template = iio.imread('data/templateMatch/templateNoPark.png').astype(np.float32)
Source = iio.imread('data/templateMatch/parking.png').astype(np.float32)

def normalize_image(img):
    Imean = img - np.mean(img)
    rms = np.sqrt(np.mean(img**2))
    return Imean/rms

def compute_crosscorrelation(T, S):
    h, w = T.shape[:2]
    H, W = S.shape[:2]
    ncc_map = np.zeros((H-h+1, W-w+1))
    T = normalize_image(T)
    for i in range(H-h+1):
        for j in range(W-w+1):
            patch = S[i:i+h, j:j+w]
            patch = normalize_image(patch)
            ncc_map[i, j] = np.sum(T * patch)
    return ncc_map


ncc_map = compute_crosscorrelation(Template, Source)

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.imshow(Template.astype(np.uint8))
plt.title("Original Image")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(ncc_map, cmap='hot')
plt.title("NCC Map")
plt.axis('off')
plt.colorbar()
plt.show()

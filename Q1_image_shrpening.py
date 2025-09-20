import numpy as np
import imageio.v3 as iio
import matplotlib.pyplot as plt

img1 = iio.imread('data/sharpen/moon.png').astype(np.float32)
img2 = iio.imread('data/sharpen/peacock.png').astype(np.float32)
img3 = iio.imread('data/sharpen/tiger.png').astype(np.float32)

# plt.imshow(img1.astype(np.uint8), extent=[0, img1.shape[1], 0, img1.shape[0]], cmap='jet')
# plt.show()
# plt.imshow(img2.astype(np.uint8), extent=[0, img2.shape[1], 0, img2.shape[0]], cmap='jet')
# plt.show()
# plt.imshow(img3.astype(np.uint8), extent=[0, img3.shape[1], 0, img3.shape[0]], cmap='jet')
# plt.show()

def oneD_gaussian(sigma=1.0,size=7):
    radius = size // 2
    x = np.arange(-radius, radius + 1)
    G = np.exp(-x**2 / (2*sigma**2))/(np.sqrt(2*np.pi)*sigma)
    return G 

G = oneD_gaussian(2,7)
sum = np.sum(G) 
print(G)
flipped = np.flip(G)
print(flipped)

def convolution(img, sigma=1.0, size=7):
    Gx = np.flip(oneD_gaussian(sigma, size))
    Gy = np.flip(oneD_gaussian(sigma, size))
    pad = size // 2

    if img.ndim == 2:
        img_padded = np.pad(img, ((pad,pad),(pad,pad)), mode='constant', constant_values=0)
        temp = np.zeros_like(img, dtype=np.float32)
        blurred = np.zeros_like(img, dtype=np.float32)
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                temp[i,j] = np.sum(img_padded[i+pad, j:j+size] * Gx)
        temp_padded = np.pad(temp, ((pad,pad),(0,0)), mode='constant', constant_values=0)
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                blurred[i,j] = np.sum(temp_padded[i:i+size, j] * Gy)
    else:
        blurred = np.zeros_like(img, dtype=np.float32)
        for c in range(img.shape[2]):
            img_padded = np.pad(img[...,c], ((pad,pad),(pad,pad)), mode='constant', constant_values=0)
            temp = np.zeros_like(img[...,c], dtype=np.float32)
            for i in range(img.shape[0]):
                for j in range(img.shape[1]):
                    temp[i,j] = np.sum(img_padded[i+pad, j:j+size] * Gx)
            temp_padded = np.pad(temp, ((pad,pad),(0,0)), mode='constant', constant_values=0)
            for i in range(img.shape[0]):
                for j in range(img.shape[1]):
                    blurred[i,j,c] = np.sum(temp_padded[i:i+size, j] * Gy)
    return blurred


def unsharp_masking(img, s):
    blurred_img = convolution(img1, sigma=2, size=7)
    sharpened = img + s * (img - blurred_img)
    sharpened = np.clip(sharpened, 0, 255)
    return sharpened

s_values = [1, 10]
sharp_imgs = [unsharp_masking(img1, s) for s in s_values]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Original
axes[0].imshow(img1.astype(np.uint8))
axes[0].set_title("Original")
axes[0].axis('off')

# Sharpened s=1
axes[1].imshow(sharp_imgs[0].astype(np.uint8))
axes[1].set_title("Sharpened (s=1)")
axes[1].axis('off')

# Sharpened s=10
axes[2].imshow(sharp_imgs[1].astype(np.uint8))
axes[2].set_title("Sharpened (s=10)")
axes[2].axis('off')

plt.show()
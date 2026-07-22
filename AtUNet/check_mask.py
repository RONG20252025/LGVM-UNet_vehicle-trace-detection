from PIL import Image
import numpy as np

img = Image.open('data/masks/00000-1495781884.png')
arr = np.array(img)
print('shape:', arr.shape)
print('dtype:', arr.dtype)
print('unique values:', np.unique(arr))
print('mode:', img.mode)

img2 = Image.open('data/imgs/00000-1495781884.png')
arr2 = np.array(img2)
print('\nimage shape:', arr2.shape)
print('image dtype:', arr2.dtype)
print('image mode:', img2.mode)

import os
import numpy as np
from PIL import Image

input_dir = "output_images"
output_dir = "output_images_png"
os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(input_dir):
    if filename.endswith(".npy"):
        file_path = os.path.join(input_dir, filename)
        img_array = np.load(file_path)
        
        # Scale float values (0.0 - 1.0) to standard uint8 pixel values (0 - 255)
        if img_array.dtype != np.uint8:
            img_array = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)
            
        img = Image.fromarray(img_array)
        img.save(os.path.join(output_dir, filename.replace(".npy", ".png")))

print(f"Successfully saved PNGs to {output_dir}")
import os
import numpy as np
import matplotlib.pyplot as plt

# Windows relative paths
input_dir = "NoisyLR"
output_dir = "output_images"

# Get first valid file
valid_files = [f for f in os.listdir(input_dir) if f.endswith(".npy") and not f.startswith(".")]

if not valid_files:
    print("No valid .npy files found in NoisyLR!")
else:
    sample_file = valid_files[0]
    
    input_path = os.path.join(input_dir, sample_file)
    output_path = os.path.join(output_dir, sample_file)

    input_img = np.load(input_path)
    output_img = np.load(output_path)

    # Render side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(input_img, cmap='gray')
    axes[0].set_title(f"Degraded Input ({sample_file})")
    axes[0].axis('off')

    axes[1].imshow(output_img, cmap='gray')
    axes[1].set_title(f"Restored Output ({sample_file})")
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()
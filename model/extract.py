import zipfile

zip_path = "test_NoisyLR.zip"
extract_dir = "input_images"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print(f"Extracted all test images to '{extract_dir}' folder!")
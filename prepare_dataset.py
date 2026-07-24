import os
import re
import cv2
import pywt
import numpy as np
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split


ANNOTATION_FOLDER = "data_label"
IMAGE_ROOT = "."
WAVELET_TYPE = 'haar'
ENHANCEMENT_FACTOR = 1.2   
IMAGE_W = 256
IMAGE_H = 256
BOX_SIZE = 4
TRAIN_RATIO = 0.8
OUTPUT_DATASET = "irstd_dataset"


def find_image_folder(root, base_name):
    """
    Find the actual image folder, handling nested structures like:
    - data1/0.bmp
    - data1/data1/0.bmp
    """
  
    path1 = os.path.join(root, base_name)
    if os.path.isdir(path1) and os.path.exists(os.path.join(path1, "0.bmp")):
        return path1
    
    path2 = os.path.join(root, base_name, base_name)
    if os.path.isdir(path2) and os.path.exists(os.path.join(path2, "0.bmp")):
        return path2
    
    return None

def parse_line(line):
    nums = re.findall(r'\d+', line)
    if len(nums) >= 3:
        return int(nums[0]), int(nums[-2]), int(nums[-1])
    return None, None, None

def apply_wavelet_enhancement(image_gray, wavelet='haar', factor=1.2):
    
    try:
        img_float = image_gray.astype(np.float64)
        coeffs = pywt.dwt2(img_float, wavelet)
        cA, (cH, cV, cD) = coeffs
        
      
        enhanced_coeffs = (cA, (cH * factor, cV * factor, cD * factor))
        reconstructed = pywt.idwt2(enhanced_coeffs, wavelet)
        
        if reconstructed.ndim == 3:
            reconstructed = reconstructed[:, :, 0]
      
        if reconstructed.shape != image_gray.shape:
            reconstructed = cv2.resize(reconstructed, (image_gray.shape[1], image_gray.shape[0]))
        
        reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(reconstructed)
    except Exception as e:
        print(f"   Wavelet Error: {e}")
        return None

def convert_to_yolo(x, y):
    x_c = max(0.0, min(1.0, x / IMAGE_W))
    y_c = max(0.0, min(1.0, y / IMAGE_H))
    w = min(BOX_SIZE / IMAGE_W, 2 * min(x_c, 1 - x_c))
    h = min(BOX_SIZE / IMAGE_H, 2 * min(y_c, 1 - y_c))
    return f"0 {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n"

print("=" * 60)
print("PREPARING STATE-OF-THE-ART IRSTD DATASET")
print("   (Supports nested folders: data1/data1/0.bmp)")
print("=" * 60)

# Create output structure
os.makedirs(f"{OUTPUT_DATASET}/train/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DATASET}/train/labels", exist_ok=True)
os.makedirs(f"{OUTPUT_DATASET}/val/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DATASET}/val/labels", exist_ok=True)

all_data = []  # Stores tuples of (unique_name, img_path, frame_num, x, y)

# 1. Scan all annotation files
for txt_file in sorted(os.listdir(ANNOTATION_FOLDER)):
    if not txt_file.endswith(".txt"):
        continue
    base_name = txt_file.replace(".txt", "")
    txt_path = os.path.join(ANNOTATION_FOLDER, txt_file)
    
    # FIX: Find the image folder (handles nested folders)
    image_folder = find_image_folder(IMAGE_ROOT, base_name)
    
    if image_folder is None:
        print(f"Could not find image folder for {base_name}. Skipping.")
        continue
    
    print(f"📖 Processing {txt_file} (images found in: {image_folder})")
    
    with open(txt_path, 'r') as f:
        for line in f:
            frame_num, x, y = parse_line(line)
            if frame_num is None:
                continue
            
            img_path = os.path.join(image_folder, f"{frame_num}.bmp")
            if os.path.exists(img_path):
                unique_name = f"{base_name}_{frame_num}"
                all_data.append((unique_name, img_path, frame_num, x, y))

print(f"Found {len(all_data)} valid images.")

if len(all_data) == 0:
    print("No data found! Check your folders.")
    exit()

# 2. Split data (80% train, 20% val)
train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)
print(f"Split: {len(train_data)} train, {len(val_data)} val")

# 3. Process Training Set
print("Generating Training Set...")
for idx, (unique_name, img_path, frame_num, x, y) in enumerate(train_data):
    if idx % 500 == 0:
        print(f"   Progress: {idx}/{len(train_data)}")
    
    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        continue
    
    enhanced = apply_wavelet_enhancement(img_gray, WAVELET_TYPE, ENHANCEMENT_FACTOR)
    if enhanced is None:
        continue
    
    
    out_img_path = os.path.join(f"{OUTPUT_DATASET}/train/images", f"{unique_name}.png")
    cv2.imwrite(out_img_path, enhanced)
    
    label_path = os.path.join(f"{OUTPUT_DATASET}/train/labels", f"{unique_name}.txt")
    with open(label_path, 'w') as lf:
        lf.write(convert_to_yolo(x, y))


print("🔄 Generating Validation Set...")
for idx, (unique_name, img_path, frame_num, x, y) in enumerate(val_data):
    if idx % 500 == 0:
        print(f"   Progress: {idx}/{len(val_data)}")
    
    img_gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        continue
    
    enhanced = apply_wavelet_enhancement(img_gray, WAVELET_TYPE, ENHANCEMENT_FACTOR)
    if enhanced is None:
        continue
    
    out_img_path = os.path.join(f"{OUTPUT_DATASET}/val/images", f"{unique_name}.png")
    cv2.imwrite(out_img_path, enhanced)
    
    label_path = os.path.join(f"{OUTPUT_DATASET}/val/labels", f"{unique_name}.txt")
    with open(label_path, 'w') as lf:
        lf.write(convert_to_yolo(x, y))

# 5. Create data.yaml
yaml_content = f"""train: {OUTPUT_DATASET}/train/images
val: {OUTPUT_DATASET}/val/images

nc: 1
names: ['aircraft']
"""
with open(f"{OUTPUT_DATASET}/data.yaml", 'w') as f:
    f.write(yaml_content)

print(f" Dataset created successfully!")
print(f"   Train: {len(train_data)} images")
print(f"   Val: {len(val_data)} images")
print(f"   Path: {os.path.abspath(OUTPUT_DATASET)}")
print(" Done! You can now train the model.")
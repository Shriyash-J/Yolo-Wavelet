
import cv2
import numpy as np
from pathlib import Path


# CONFIGURATION

IMAGE_FOLDER = "irstd_dataset/train/images"
LABEL_FOLDER = "irstd_dataset/train/labels"
OUTPUT_FOLDER = "ground_truth_images"

SELECTED_IMAGES = [
    "data3_46",    
    "data7_118",     
    "data10_39",    
    "data19_664"      
]



BOX_SIZE = 50  

BOX_THICKNESS = 1

BOX_COLOR = (0, 255, 0) 



Path(OUTPUT_FOLDER).mkdir(exist_ok=True)

def draw_ground_truth(image_path, label_path, output_path):
    """Draw ground truth bounding boxes on the image."""
    
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f" Error: Could not read {image_path}")
        return False
    
    h, w = img.shape[:2]
    
    if not Path(label_path).exists():
        print(f"⚠️ Warning: Label file not found: {label_path}")
        cv2.imwrite(str(output_path), img)
        return True
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        print(f"Empty label file: {label_path}")
        cv2.imwrite(str(output_path), img)
        return True
    
    # Draw each bounding box
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        
        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])
                
        x1 = int((x_center - width/2) * w)
        y1 = int((y_center - height/2) * h)
        x2 = int((x_center + width/2) * w)
        y2 = int((y_center + height/2) * h)
        
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
    
    
    cv2.imwrite(str(output_path), img)
    print(f"✅ Saved: {output_path}")
    return True

print("=" * 60)
print("GENERATING GROUND TRUTH IMAGES")
print("=" * 60)
print(f" Box Size: {BOX_SIZE} pixels")
print(f"Box Thickness: {BOX_THICKNESS}")
print("=" * 60)

for img_name in SELECTED_IMAGES:
    img_path = None
    for ext in ['.png', '.bmp', '.jpg', '.jpeg']:
        temp_path = Path(IMAGE_FOLDER) / f"{img_name}{ext}"
        if temp_path.exists():
            img_path = temp_path
            break
    
    if img_path is None:
        print(f"Error: Image not found: {img_name}")
        continue
    
    label_path = Path(LABEL_FOLDER) / f"{img_name}.txt"
    output_path = Path(OUTPUT_FOLDER) / f"{img_name}_gt.png"
    
    draw_ground_truth(img_path, label_path, output_path)

print("=" * 60)
print("Check the 'ground_truth_images' folder.")
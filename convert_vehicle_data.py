import os
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path

ROOT_FOLDER = "C:/Users/joshi/Downloads/vehicle_test_dataset"  # 🔥 CHANGE THIS

FOLDER_IDS = range(1, 5)  

# Output folder for YOLO-format dataset
OUTPUT_FOLDER = "vehicle_dataset_yolo/vehichle"

KEEP_ORIGINAL_CLASS_IDS = False  


IMAGE_EXTENSION = ".bmp"


def parse_xml_to_yolo(xml_path):
    """
    Parse a VOC XML file and return:
    - image width and height
    - list of YOLO-format annotation strings
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Get image dimensions
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)
    
    yolo_lines = []
    
    for obj in root.findall('object'):
     
        class_id = int(obj.find('name').text)
        
        # Map to YOLO class
        if KEEP_ORIGINAL_CLASS_IDS:
            yolo_class_id = class_id - 1  
        else:
            yolo_class_id = 0 
        
        # Get bounding box
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
     
        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
      
        x_center = min(1.0, max(0.0, x_center))
        y_center = min(1.0, max(0.0, y_center))
        width = min(1.0, max(0.0, width))
        height = min(1.0, max(0.0, height))
        
        yolo_lines.append(f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return img_width, img_height, yolo_lines

def process_dataset():
    print("=" * 60)
    print("🚀 CONVERTING VEHICLE DATASET TO YOLO FORMAT")
    print("=" * 60)
    
    if not os.path.isdir(ROOT_FOLDER):
        print(f"❌ ERROR: Root folder '{ROOT_FOLDER}' not found!")
        print(f"   Please update the ROOT_FOLDER variable in the script.")
        return
    
  
    os.makedirs(f"{OUTPUT_FOLDER}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_FOLDER}/labels", exist_ok=True)
    
    total_processed = 0
    total_skipped = 0
    
    for folder_id in FOLDER_IDS:
        folder_name = str(folder_id)
        
        img_dir = os.path.join(ROOT_FOLDER, "Images", folder_name)
        ann_dir = os.path.join(ROOT_FOLDER, "Annotation", folder_name)
        
        print(f"\n📂 Processing folder {folder_name}...")
        

        if not os.path.isdir(img_dir):
            print(f"   ⚠️ Image folder not found: {img_dir}")
            total_skipped += 1
            continue
        if not os.path.isdir(ann_dir):
            print(f"   ⚠️ Annotation folder not found: {ann_dir}")
            total_skipped += 1
            continue
        
        image_files = [f for f in os.listdir(img_dir) if f.endswith(IMAGE_EXTENSION)]
        
        if not image_files:
            print(f"   ⚠️ No images found in {img_dir}")
            continue
        
        processed = 0
        for img_file in image_files:
            base_name = os.path.splitext(img_file)[0]
            
            xml_file = f"{base_name}.xml"
            xml_path = os.path.join(ann_dir, xml_file)
            
            if not os.path.exists(xml_path):
                print(f"   ⚠️ Missing XML for {img_file}, skipping")
                total_skipped += 1
                continue
            
            
            try:
                img_width, img_height, yolo_lines = parse_xml_to_yolo(xml_path)
            except Exception as e:
                print(f"   ⚠️ Error parsing {xml_file}: {e}, skipping")
                total_skipped += 1
                continue
            
           
            unique_name = f"{folder_name}_{base_name}"
            
           
            src_img = os.path.join(img_dir, img_file)
            dest_img = os.path.join(f"{OUTPUT_FOLDER}/images", f"{unique_name}.bmp")
            shutil.copy2(src_img, dest_img)
            
         
            label_path = os.path.join(f"{OUTPUT_FOLDER}/labels", f"{unique_name}.txt")
            with open(label_path, 'w') as f:
                if yolo_lines:
                    f.write('\n'.join(yolo_lines))
                    f.write('\n')  # Add newline at end
            
            processed += 1
            total_processed += 1
        
        print(f"    Processed {processed} images from folder {folder_name}")
    
    print("\n" + "=" * 60)
    print(" CONVERSION COMPLETE!")
    print(f"   Total images processed: {total_processed}")
    print(f"   Total skipped: {total_skipped}")
    print(f"   Output folder: {OUTPUT_FOLDER}")
    print("=" * 60)
    
    # Create a data.yaml file (for potential training)
    yaml_content = f"""train: {OUTPUT_FOLDER}/images
val: {OUTPUT_FOLDER}/images

nc: 1
names: ['vehicle']
"""
    with open(f"{OUTPUT_FOLDER}/data.yaml", 'w') as f:
        f.write(yaml_content)
    
    print(" Created data.yaml file.")
    print(" Done!")

if __name__ == "__main__":
    process_dataset()
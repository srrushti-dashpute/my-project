# semi_auto_label.py
import cv2
import os
import numpy as np

def semi_automatic_labeling():
    """Semi-automatic labeling with mouse drawing assistance for parking spaces"""
    
    image_dir = "car_park_new/images/train"
    label_dir = "car_park_new/labels/train"
    os.makedirs(label_dir, exist_ok=True)
    
    # Updated class mapping based on your folder names
    class_mapping = {
        "1": 0,      # Parking 1 unavailable
        "2": 1,      # Parking 2 unavailable
        "3": 2,      # Parking 3 unavailable
        "Full": 3    # No parking available (all spots taken)
    }
    
    # Class descriptions for display
    class_descriptions = {
        0: "Parking 1 UNAVAILABLE",
        1: "Parking 2 UNAVAILABLE", 
        2: "Parking 3 UNAVAILABLE",
        3: "FULL - No parking available"
    }
    
    # Get all images from subdirectories
    images = []
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(root, file))
    
    if not images:
        print("❌ No images found in data/images/train/")
        return
    
    print("🎯 Semi-Automatic Labeling - Parking Space Detection")
    print("=" * 50)
    print("Left-click: Select top-left corner")
    print("Right-click: Select bottom-right corner") 
    print("S: Save bounding box")
    print("C: Clear current box")
    print("N: Next image")
    print("Q: Quit")
    print("\nClass Mapping:")
    print("1: Parking 1 UNAVAILABLE (ID: 0)")
    print("2: Parking 2 UNAVAILABLE (ID: 1)")
    print("3: Parking 3 UNAVAILABLE (ID: 2)")
    print("4: FULL - No parking available (ID: 3)")
    
    current_image_index = 0
    
    # Mouse callback variables
    drawing = False
    ix, iy = -1, -1
    fx, fy = -1, -1
    bboxes = []  # Store multiple boxes per image
    
    def draw_bbox(event, x, y, flags, param):
        nonlocal ix, iy, fx, fy, drawing, bboxes
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            ix, iy = x, y
            fx, fy = x, y
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                fx, fy = x, y
                
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            fx, fy = x, y
            # Store the box temporarily
            if abs(fx - ix) > 10 and abs(fy - iy) > 10:  # Minimum size
                bboxes.append((min(ix, fx), min(iy, fy), abs(fx - ix), abs(fy - iy)))
    
    while current_image_index < len(images):
        image_path = images[current_image_index]
        
        # Detect class from folder name
        folder_name = os.path.basename(os.path.dirname(image_path))
        
        if folder_name in class_mapping:
            class_id = class_mapping[folder_name]
            current_class = class_descriptions[class_id]
        else:
            # Default to Parking 1 if folder name doesn't match
            class_id = 0
            current_class = class_descriptions[0]
            print(f"⚠️  Unknown folder '{folder_name}', defaulting to Parking 1")
        
        # Get relative path for label file
        rel_path = os.path.relpath(image_path, image_dir)
        label_file = os.path.splitext(rel_path)[0] + '.txt'
        label_path = os.path.join(label_dir, label_file)
        
        # Create directory for label if it doesn't exist
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            current_image_index += 1
            continue
        
        h, w = img.shape[:2]
        display_img = img.copy()
        
        # Create window and set mouse callback
        cv2.namedWindow('Semi-Auto Labeling - Parking Spaces')
        cv2.setMouseCallback('Semi-Auto Labeling - Parking Spaces', draw_bbox)
        
        # Check if label already exists
        if os.path.exists(label_path):
            print(f"⚠️  Label already exists for {rel_path}, skipping...")
            current_image_index += 1
            continue
        
        print(f"\n📝 Labeling: {rel_path} ({current_image_index + 1}/{len(images)})")
        print(f"   Folder: {folder_name} -> Class: {current_class} (ID: {class_id})")
        print("   Draw bounding box(es) with mouse, then press S to save")
        print("   Press 1-4 to change class if needed")
        print("   Note: For 'Full' class, you can draw multiple boxes for all occupied spots")
        
        while True:
            # Draw existing boxes
            temp_img = display_img.copy()
            
            # Draw all saved boxes
            for i, (x, y, width, height) in enumerate(bboxes):
                # Different colors for different classes
                if class_id == 0:  # Parking 1 - Blue
                    color = (255, 0, 0)
                elif class_id == 1:  # Parking 2 - Green
                    color = (0, 255, 0)
                elif class_id == 2:  # Parking 3 - Red
                    color = (0, 0, 255)
                else:  # Full - Yellow
                    color = (0, 255, 255)
                
                cv2.rectangle(temp_img, (x, y), (x + width, y + height), color, 2)
                
                # Add class label
                class_short = class_descriptions[class_id][:15] + "..."
                cv2.putText(temp_img, f"{class_short} {i+1}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Draw current box being drawn
            if ix != -1 and fx != -1 and drawing:
                cv2.rectangle(temp_img, (ix, iy), (fx, fy), (0, 0, 255), 2)
            
            # Display info
            info_text = [
                f"Image: {os.path.basename(image_path)}",
                f"Folder: {folder_name} | Class: {current_class} (ID: {class_id})",
                "1:Park1 2:Park2 3:Park3 4:Full | S:Save C:Clear N:Next Q:Quit",
                f"Boxes drawn: {len(bboxes)} | Image size: {w}x{h}"
            ]
            
            for i, text in enumerate(info_text):
                cv2.putText(temp_img, text, (10, 30 + i*25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Semi-Auto Labeling - Parking Spaces', temp_img)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('s'):  # Save boxes
                if bboxes:
                    with open(label_path, 'w') as f:
                        for x, y, width, height in bboxes:
                            # Convert to YOLO format
                            center_x = (x + width/2) / w
                            center_y = (y + height/2) / h
                            norm_width = width / w
                            norm_height = height / h
                            
                            f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}\n")
                    
                    print(f"💾 Saved {len(bboxes)} boxes to {label_file}")
                    print(f"   Class: {current_class} (ID: {class_id})")
                    bboxes = []
                    break
                else:
                    print("❌ No boxes to save!")
            
            elif key == ord('c'):  # Clear boxes
                bboxes = []
                ix, iy, fx, fy = -1, -1, -1, -1
                print("🧹 Cleared all boxes")
            
            elif key == ord('n'):  # Next image
                print("⏭️  Skipping to next image")
                break
            
            elif key == ord('q'):  # Quit
                print("👋 Exiting labeling")
                cv2.destroyAllWindows()
                return
            
            elif key == ord('1'):  # Switch to Parking 1
                class_id = 0
                current_class = class_descriptions[0]
                print(f"🅿️  Switched to: {current_class}")
            
            elif key == ord('2'):  # Switch to Parking 2
                class_id = 1
                current_class = class_descriptions[1]
                print(f"🅿️  Switched to: {current_class}")
            
            elif key == ord('3'):  # Switch to Parking 3
                class_id = 2
                current_class = class_descriptions[2]
                print(f"🅿️  Switched to: {current_class}")
            
            elif key == ord('4'):  # Switch to Full
                class_id = 3
                current_class = class_descriptions[3]
                print(f"🚫 Switched to: {current_class}")
        
        current_image_index += 1
        ix, iy, fx, fy = -1, -1, -1, -1
    
    cv2.destroyAllWindows()
    print("✅ Labeling completed!")
    
    # Print summary
    print("\n📊 Labeling Summary:")
    print("=" * 30)
    print(f"Total images processed: {current_image_index}")
    print("Class mapping used:")
    for class_id, desc in class_descriptions.items():
        print(f"  {class_id}: {desc}")

if __name__ == '__main__':
    semi_automatic_labeling()
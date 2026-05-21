import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import random
from pathlib import Path
import albumentations as A
import warnings
warnings.filterwarnings('ignore')

# Configuration
SOURCE_PATH = r"C:\Users\VISHAL\Downloads\Car_Park\car_park_new"
OUTPUT_PATH = r"C:\Users\VISHAL\Downloads\Car_Park\car_park_new_augmented"
IMAGES_PER_FOLDER = 50  # Number of augmented images to generate per original image
TARGET_SIZE = (224, 224)  # Target image size (adjust as needed)

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_PATH, exist_ok=True)

def basic_augmentations(image):
    """Basic PIL-based augmentations"""
    augmented_images = []
    
    # 1. Original image
    augmented_images.append(image)
    
    # 2. Horizontal flip
    augmented_images.append(ImageOps.mirror(image))
    
    # 3. Vertical flip
    augmented_images.append(ImageOps.flip(image))
    
    # 4. Rotations (90, 180, 270)
    augmented_images.append(image.rotate(90, expand=True))
    augmented_images.append(image.rotate(180, expand=True))
    augmented_images.append(image.rotate(270, expand=True))
    
    # 5. Brightness adjustments
    enhancer = ImageEnhance.Brightness(image)
    augmented_images.append(enhancer.enhance(0.7))  # Darker
    augmented_images.append(enhancer.enhance(1.3))  # Brighter
    augmented_images.append(enhancer.enhance(1.5))  # Even brighter
    
    # 6. Contrast adjustments
    enhancer = ImageEnhance.Contrast(image)
    augmented_images.append(enhancer.enhance(0.7))
    augmented_images.append(enhancer.enhance(1.3))
    augmented_images.append(enhancer.enhance(1.5))
    
    # 7. Sharpness adjustments
    enhancer = ImageEnhance.Sharpness(image)
    augmented_images.append(enhancer.enhance(0.5))
    augmented_images.append(enhancer.enhance(2.0))
    augmented_images.append(enhancer.enhance(3.0))
    
    # 8. Color adjustments
    enhancer = ImageEnhance.Color(image)
    augmented_images.append(enhancer.enhance(0.5))
    augmented_images.append(enhancer.enhance(1.5))
    augmented_images.append(enhancer.enhance(2.0))
    
    # 9. Blur
    augmented_images.append(image.filter(ImageFilter.GaussianBlur(radius=1)))
    augmented_images.append(image.filter(ImageFilter.GaussianBlur(radius=2)))
    augmented_images.append(image.filter(ImageFilter.BoxBlur(1)))
    
    return augmented_images

def advanced_augmentations(image):
    """Advanced augmentations using Albumentations (updated syntax)"""
    # Convert PIL to numpy array
    img_array = np.array(image)
    
    # Define augmentation pipeline with correct Albumentations syntax
    transform = A.Compose([
        A.RandomRotate90(p=0.5),
        A.HorizontalFlip(p=0.5),  # Changed from Flip to HorizontalFlip
        A.VerticalFlip(p=0.3),     # Added VerticalFlip separately
        A.Transpose(p=0.3),
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),  # Reduced blur limit
            A.MedianBlur(blur_limit=3, p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.3),
        A.OneOf([
            A.OpticalDistortion(distort_limit=0.3, p=1.0),  # Reduced distortion
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=1.0),
        ], p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.CoarseDropout(max_holes=4, max_height=50, max_width=50, p=0.2),  # Adjusted parameters
    ])
    
    augmented_images = []
    for i in range(15):  # Generate 15 variations
        try:
            augmented = transform(image=img_array)['image']
            augmented_pil = Image.fromarray(augmented)
            augmented_images.append(augmented_pil)
        except Exception as e:
            print(f"  Warning: Advanced augmentation failed: {e}")
            continue
    
    return augmented_images

def noise_augmentations(image):
    """Add various types of noise"""
    img_array = np.array(image)
    augmented_images = []
    
    # Gaussian noise (reduced intensity)
    noise = np.random.normal(0, 15, img_array.shape).astype(np.uint8)
    noisy = cv2.add(img_array, noise)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    augmented_images.append(Image.fromarray(noisy))
    
    # Salt and pepper noise (reduced amount)
    s_vs_p = 0.5
    amount = 0.01  # Reduced from 0.02
    out = img_array.copy()
    
    # Salt mode
    num_salt = np.ceil(amount * img_array.size * s_vs_p)
    coords = [np.random.randint(0, i-1, int(num_salt)) if i > 0 else [] for i in img_array.shape[:2]]
    if len(coords[0]) > 0:
        out[coords[0], coords[1], :] = 255
    
    # Pepper mode
    num_pepper = np.ceil(amount * img_array.size * (1. - s_vs_p))
    coords = [np.random.randint(0, i-1, int(num_pepper)) if i > 0 else [] for i in img_array.shape[:2]]
    if len(coords[0]) > 0:
        out[coords[0], coords[1], :] = 0
    
    augmented_images.append(Image.fromarray(out))
    
    # Add speckle noise
    noise = np.random.randn(*img_array.shape) * 25
    speckle = img_array + img_array * noise / 255
    speckle = np.clip(speckle, 0, 255).astype(np.uint8)
    augmented_images.append(Image.fromarray(speckle))
    
    return augmented_images

def create_augmented_images(input_folder, output_folder, num_images):
    """Main function to create augmented images"""
    
    # Find the PNG image in the folder
    png_files = list(Path(input_folder).glob("*.png"))
    if not png_files:
        print(f"No PNG image found in {input_folder}")
        return 0
    
    image_path = png_files[0]
    folder_name = os.path.basename(input_folder)
    
    print(f"Processing folder: {folder_name}")
    print(f"Image: {image_path.name}")
    
    # Load the original image
    try:
        original_image = Image.open(image_path).convert('RGB')
        # Resize to target size
        original_image = original_image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    except Exception as e:
        print(f"Error loading image: {e}")
        return 0
    
    # Create output folder for this class
    class_output_folder = os.path.join(output_folder, folder_name)
    os.makedirs(class_output_folder, exist_ok=True)
    
    # Save original image
    original_image.save(os.path.join(class_output_folder, "original.png"))
    
    # Generate augmentations
    all_augmented = []
    
    # Basic augmentations
    print("  - Generating basic augmentations...")
    basic_images = basic_augmentations(original_image)
    all_augmented.extend(basic_images)
    print(f"    Generated {len(basic_images)} basic variations")
    
    # Advanced augmentations
    print("  - Generating advanced augmentations...")
    advanced_images = advanced_augmentations(original_image)
    all_augmented.extend(advanced_images)
    print(f"    Generated {len(advanced_images)} advanced variations")
    
    # Noise augmentations
    print("  - Generating noise augmentations...")
    noise_images = noise_augmentations(original_image)
    all_augmented.extend(noise_images)
    print(f"    Generated {len(noise_images)} noise variations")
    
    # Remove duplicates by converting to set of tuples (simplified approach)
    unique_images = []
    seen = set()
    for img in all_augmented:
        # Create a simple hash based on image statistics
        img_array = np.array(img.resize((32, 32)))
        img_hash = hash(img_array.tobytes())
        if img_hash not in seen:
            seen.add(img_hash)
            unique_images.append(img)
    
    print(f"  - Total unique variations: {len(unique_images)}")
    
    # If we don't have enough images, generate more random variations
    if len(unique_images) < num_images:
        print(f"  - Generating {num_images - len(unique_images)} additional random variations...")
        
        # Simple random transformations
        for i in range(num_images - len(unique_images)):
            try:
                # Random rotation
                angle = random.uniform(-30, 30)
                rotated = original_image.rotate(angle, expand=False, fillcolor=None)
                
                # Random brightness
                factor = random.uniform(0.5, 1.5)
                enhancer = ImageEnhance.Brightness(rotated)
                img = enhancer.enhance(factor)
                
                unique_images.append(img)
            except:
                continue
    
    # Save all augmented images
    print(f"  - Saving {min(len(unique_images), num_images)} images...")
    saved_count = 0
    
    for i, img in enumerate(unique_images[:num_images]):
        output_path = os.path.join(class_output_folder, f"aug_{i+1:03d}.png")
        try:
            # Ensure image is in RGB mode and resize
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Ensure consistent size
            if img.size != TARGET_SIZE:
                img = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            
            img.save(output_path, 'PNG', optimize=True)
            saved_count += 1
            
            # Print progress every 10 images
            if (i + 1) % 10 == 0:
                print(f"    Saved {i + 1}/{min(len(unique_images), num_images)} images")
                
        except Exception as e:
            print(f"  Error saving image {i}: {e}")
    
    print(f"  ✓ Successfully saved {saved_count} images to {class_output_folder}")
    return saved_count

def check_albumentations_version():
    """Check and display albumentations version"""
    try:
        import albumentations
        print(f"Albumentations version: {albumentations.__version__}")
    except:
        print("Albumentations not found or version unknown")

def main():
    # Check albumentations
    check_albumentations_version()
    
    # Get all folders (1, 2, 3, Full)
    folders = [f for f in os.listdir(SOURCE_PATH) 
               if os.path.isdir(os.path.join(SOURCE_PATH, f)) and f in ['1', '2', '3', 'Full']]
    
    if not folders:
        # If specific folders not found, get all directories
        folders = [f for f in os.listdir(SOURCE_PATH) 
                   if os.path.isdir(os.path.join(SOURCE_PATH, f))]
    
    print(f"Found folders: {folders}")
    print(f"Generating up to {IMAGES_PER_FOLDER} images per folder...")
    print("-" * 50)
    
    total_images = 0
    
    for folder in folders:
        input_folder = os.path.join(SOURCE_PATH, folder)
        num_generated = create_augmented_images(
            input_folder, 
            OUTPUT_PATH, 
            IMAGES_PER_FOLDER
        )
        total_images += num_generated
        print()
    
    print("-" * 50)
    print(f"Augmentation complete!")
    print(f"Total images generated: {total_images}")
    print(f"Output saved to: {OUTPUT_PATH}")
    print("\nFolder structure:")
    print(f"{OUTPUT_PATH}/")
    for folder in folders:
        print(f"  ├── {folder}/")
        print(f"      ├── original.png")
        print(f"      ├── aug_001.png")
        print(f"      ├── ...")
        print(f"      └── aug_{IMAGES_PER_FOLDER:03d}.png (or less)")

if __name__ == "__main__":
    main()

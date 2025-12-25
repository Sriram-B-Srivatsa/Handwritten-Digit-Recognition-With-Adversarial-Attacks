import cv2
import numpy as np
import os
import random

# Create folder
folder_name = 'generated_digits'
if not os.path.exists(folder_name):
    os.makedirs(folder_name)

def draw_base_digit(digit):
    # Create blank white image
    img = np.ones((300, 300), dtype='uint8') * 255
    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    scale = random.uniform(6, 9)
    thickness = random.randint(8, 14) # Thick lines
    
    # Center text
    text_size = cv2.getTextSize(str(digit), font, scale, thickness)[0]
    text_x = (300 - text_size[0]) // 2
    text_y = (300 + text_size[1]) // 2
    
    cv2.putText(img, str(digit), (text_x, text_y), font, scale, (0), thickness, cv2.LINE_AA)
    return img

def apply_edge_case(img, case_type):
    rows, cols = img.shape
    
    if case_type == "extreme_rotate":
        # Rotate between 45 and 75 degrees 
        angle = random.choice([random.randint(45, 75), random.randint(-75, -45)])
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        img = cv2.warpAffine(img, M, (cols, rows), borderValue=(255))
        
    elif case_type == "occlusion":
        # Draw a big black box covering part of the number
        box_size = random.randint(50, 100)
        x = random.randint(50, 200)
        y = random.randint(50, 200)
        # Draw a white box (erasing the digit)
        cv2.rectangle(img, (x, y), (x+box_size, y+box_size), (255), -1)
        
    elif case_type == "heavy_noise":
        # Add massive amount of salt-and-pepper noise
        noise_amount = 0.15 # 15% of pixels are noise
        mask = np.random.rand(rows, cols)
        img[mask < noise_amount] = 0   # Black dots
        img[mask > (1 - noise_amount)] = 255 # White dots
        
    elif case_type == "blur":
        # Heavy Blur (Out of focus)
        ksize = 15 # Kernel size (odd number)
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        
    elif case_type == "strike_through":
        # Draw a line cutting through the number
        x1, y1 = random.randint(0, 300), random.randint(0, 300)
        x2, y2 = random.randint(0, 300), random.randint(0, 300)
        # Line color is black (0)
        cv2.line(img, (x1, y1), (x2, y2), (0), 15)

    return img

# ==========================================
# GENERATE
# ==========================================
print(f"Generating HARD MODE images in '{folder_name}'...")

edge_cases = ["normal", "extreme_rotate", "occlusion", "heavy_noise", "blur", "strike_through"]

for d in range(10): # For every digit 0-9
    for case in edge_cases:
        # Draw base
        img = draw_base_digit(d)
        
        # Apply difficulty
        if case != "normal":
            img = apply_edge_case(img, case)
            
        # Save
        filename = f"{folder_name}/digit_{d}_{case}.png"
        cv2.imwrite(filename, img)
        print(f"Saved {filename}")

print("\nDone!")
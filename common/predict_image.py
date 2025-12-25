import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import pickle
import os

# ==========================================
# 1. SETUP
# ==========================================
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(784, 300)
        self.fc2 = nn.Linear(300, 100)
        self.fc3 = nn.Linear(100, 10)
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

device = torch.device("cpu")
model = Net().to(device)

# Load Model
try:
    with open('weights.pkl', "rb") as f:
        weights_dict = pickle.load(f)
    for param in model.named_parameters():
        if param[0] in weights_dict:
            param[1].data = weights_dict[param[0]].data
    model.eval()
except Exception as e:
    print(f"Error: {e}")
    exit()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ==========================================
# 2. RUN TESTS
# ==========================================
folder_path = 'generated_digits'
images = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]

print(f"\nScanning images in '{folder_path}'...\n")
print(f"{'FILENAME':<35} | {'REAL':<5} | {'PRED':<5} | {'STATUS'}")
print("-" * 70)

correct_count = 0
total_count = 0

# Track failures by category
category_stats = {} 

for img_name in images:
    img_path = os.path.join(folder_path, img_name)
    
    try:
        # Get Real Label from filename (e.g., digit_5_normal.png)
        parts = img_name.split('_')
        real_digit = int(parts[1])
        category = "_".join(parts[2:]).replace(".png", "") # e.g., "normal", "extreme_rotate"
        
        # Initialize stats for this category if new
        if category not in category_stats:
            category_stats[category] = {'total': 0, 'correct': 0}
            
        # Image Processing
        img = Image.open(img_path).convert('L')
        img = ImageOps.invert(img) # Invert colors
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            prediction = output.argmax(dim=1, keepdim=True).item()
        
        # Check Result
        is_correct = (prediction == real_digit)
        status = "✅" if is_correct else "❌"
        
        # Update Counts
        total_count += 1
        category_stats[category]['total'] += 1
        if is_correct:
            correct_count += 1
            category_stats[category]['correct'] += 1
            
        print(f"{img_name:<35} | {real_digit:<5} | {prediction:<5} | {status}")
        
    except Exception:
        continue

# ==========================================
# 3. FINAL SUMMARY
# ==========================================
print("\n" + "="*30)
print("       TEST SUMMARY")
print("="*30)
accuracy = (correct_count / total_count) * 100
print(f"Total Images: {total_count}")
print(f"Correct:      {correct_count}")
print(f"Wrong:        {total_count - correct_count}")
print(f"Overall Acc:  {accuracy:.2f}%")
print("-" * 30)
print("BREAKDOWN BY CATEGORY:")
for cat, stats in category_stats.items():
    cat_acc = (stats['correct'] / stats['total']) * 100
    print(f"  - {cat:<15}: {cat_acc:.1f}%")
print("="*30)
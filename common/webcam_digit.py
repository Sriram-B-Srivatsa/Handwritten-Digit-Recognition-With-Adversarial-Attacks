import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
from torchvision import transforms

# ==========================================
# 1. DEFINE THE BRAIN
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

# ==========================================
# 2. LOAD THE MODEL (FORCED TO CPU)
# ==========================================
# Use 'gpu' instead of 'cpu' if you have a GPU and the model was trained on GPU 
device = torch.device("cpu") 
model = Net().to(device)

try:
    print("Attempting to load weights.pkl...")
    
    with open('weights.pkl', "rb") as f:
        weights_dict = pickle.load(f)
    
    for param in model.named_parameters():
        name = param[0]
        if name in weights_dict:
            # Copy data and force it to be on CPU
            param[1].data = weights_dict[name].data.to(device)
            
    model.eval()
    print("Model loaded successfully!")

except FileNotFoundError:
    print("ERROR: Could not find 'weights.pkl'. Run train_mnist.py first!")
    exit()
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# ==========================================
# 3. WEBCAM SETUP
# ==========================================
cap = cv2.VideoCapture(0)

print("\nStarting Webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Flip frame so it acts like a mirror
    frame = cv2.flip(frame, 1)
    
    height, width, _ = frame.shape
    
    # Define Green Box Region
    x1, y1 = int(width/2 - 150), int(height/2 - 150)
    x2, y2 = int(width/2 + 150), int(height/2 + 150)
    
    # Draw box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # Extract image
    roi = frame[y1:y2, x1:x2]
    
    if roi.size > 0:
        # PRE-PROCESSING
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Threshold: Invert colors (Paper=Black, Ink=White)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Resize to 28x28
        resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)
        
        # Prepare for PyTorch (Send to CPU)
        img_tensor = transforms.ToTensor()(resized)
        img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)
        img_tensor = img_tensor.unsqueeze(0).to(device) # Force to CPU
        
        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            prediction = output.argmax(dim=1, keepdim=True).item()
            confidence = torch.exp(output).max().item() * 100

        # Display result
        text = f"Digit: {prediction} ({confidence:.1f}%)"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # Show what the AI sees
        cv2.imshow("AI Vision", resized)

    cv2.imshow("Handwritten Digit Recognizer", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
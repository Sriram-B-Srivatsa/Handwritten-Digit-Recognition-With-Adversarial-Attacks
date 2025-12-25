import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import pickle
import os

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

def fgsm_attack(image, epsilon, data_grad):
    sign_data_grad = data_grad.sign()
    perturbed_image = image + epsilon * sign_data_grad
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image

# ==========================================
# 2. SETUP
# ==========================================
WEIGHTS_FILE = "weights.pkl"
if not os.path.exists(WEIGHTS_FILE):
    print("Error: weights.pkl not found.")
    exit()

model = Net()
with open(WEIGHTS_FILE, "rb") as f:
    weights = pickle.load(f)
for param in model.named_parameters():
    if param[0] in weights:
        param[1].data = weights[param[0]].data
model.eval()

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('../mnist', train=False, download=True, transform=transforms.ToTensor()),
    batch_size=1, shuffle=False) # Shuffle False to keep order consistent

# ==========================================
# 3. RUN ATTACK
# ==========================================
epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
results = {}

print("\nRunning FGSM Attack...")
print(f"{'EPSILON':<10} | {'ACCURACY':<10} | {'STATUS'}")
print("-" * 35)

for eps in epsilons:
    correct = 0
    adv_examples = []
    
    for i, (data, target) in enumerate(test_loader):
        if i >= 1000: break # Test 1000 images
        
        data.requires_grad = True
        
        output = model(data)
        init_pred = output.max(1, keepdim=True)[1] 

        if init_pred.item() != target.item():
            continue # Skip images the model was already wrong about

        loss = F.nll_loss(output, target)
        model.zero_grad()
        loss.backward()
        data_grad = data.grad.data
        
        # Attack
        perturbed_data = fgsm_attack(data, eps, data_grad)
        output = model(perturbed_data)
        final_pred = output.max(1, keepdim=True)[1]
        
        # Stats
        if final_pred.item() == target.item():
            correct += 1
            # SPECIAL CASE: For Epsilon 0, we will save correct images
            if eps == 0 and len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append( (init_pred.item(), final_pred.item(), adv_ex) )
        else:
            # For Epsilon > 0, we will save WRONG images (Successful attacks)
            if len(adv_examples) < 5:
                adv_ex = perturbed_data.squeeze().detach().cpu().numpy()
                adv_examples.append( (init_pred.item(), final_pred.item(), adv_ex) )

    final_acc = correct / 1000
    print(f"{eps:<10} | {final_acc*100:.1f}%     | {'🛡️ Safe' if final_acc > 0.9 else '⚠️ Broken'}")
    
    results[eps] = adv_examples

with open("fgsm_results.pkl", "wb") as f:
    pickle.dump(results, f)
import numpy as np 
import torch
import torch.nn as nn 
import torch.nn.functional as F 
import torch.optim as optim 
import pickle 
import os

# DEFINE NETWORK
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(28*28, 300)
        self.fc2 = nn.Linear(300, 100)
        self.fc3 = nn.Linear(100, 10)   
        # The noise parameter (The thing we will train)
        self.r   = nn.Parameter(data=torch.zeros(1,784), requires_grad=True)

    def forward(self, x):
        x = x + self.r 
        x = torch.clamp(x, 0, 1) # Ensure pixels stay valid
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
class Attack:
    def __init__(self, weights):
        self.net = Net() 
        self.softmaxwithxent = nn.CrossEntropyLoss()
        # Learning rate determines how fast we modify the pixels
        self.optimizer = optim.SGD(params=[self.net.r], lr=0.08) # Increased LR slightly for speed
        self.load_weights(weights) 

    def load_weights(self, weights):
        if not os.path.exists(weights):
            raise FileNotFoundError(f"Cannot find weights file: {weights}")
            
        with open(weights, "rb") as f:
            weights_dict = pickle.load(f)
        
        # Load weights but silence the print statements
        for param in self.net.named_parameters():
            if param[0] in weights_dict:
                param[1].data = weights_dict[param[0]].data 

    def attack(self, x, y_true, y_target, regularization="l2"):
        # Convert numpy to tensor
        _x = torch.FloatTensor(x).unsqueeze(0) # Add batch dimension
        _y_target = torch.LongTensor([y_target])

        # Reset noise to 0
        self.net.r.data = torch.zeros(1,784) 

        # Optimization Loop (Try to fool the Trained AI)
        iterations_used = 0
        success = False
        
        for iteration in range(500): 
            iterations_used = iteration
            self.optimizer.zero_grad() 
            outputs = self.net(_x)
            
            # Calculate Loss (Error)
            xent_loss = self.softmaxwithxent(outputs, _y_target) 

            # Add Regularization (To keep noise small)
            if regularization == "l2":
                adv_loss = xent_loss + torch.mean(torch.pow(self.net.r, 2))
            else:
                adv_loss = xent_loss

            adv_loss.backward() 
            self.optimizer.step() 

            # Check if we succeeded
            pred_digit = outputs.argmax().item()
            if pred_digit == y_target:
                success = True
                break 

        # Return results
        noise_level = np.abs(self.net.r.data.numpy()).mean()
        return self.net.r.data.numpy(), pred_digit, success, iterations_used, noise_level
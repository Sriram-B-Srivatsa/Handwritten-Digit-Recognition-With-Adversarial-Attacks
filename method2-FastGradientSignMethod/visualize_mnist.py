import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

if not os.path.exists("fgsm_results.pkl"):
    print("Error: Run mnist-fast-gradient.py first!")
    exit()

with open("fgsm_results.pkl", "rb") as f:
    results = pickle.load(f)

epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

plt.figure(figsize=(10, 10))
plt.suptitle("FGSM Attack: As Noise Increases, AI Fails", fontsize=16, fontweight='bold')

cnt = 0
for i, eps in enumerate(epsilons):
    examples = results[eps]
    
    # If for some reason we have no examples, skip
    if len(examples) == 0:
        continue

    for j in range(len(examples)):
        cnt += 1
        orig, adv, ex = examples[j]
        
        # Grid: 7 rows (epsilons), 5 columns (examples)
        plt.subplot(len(epsilons), 5, cnt)
        
        plt.xticks([], [])
        plt.yticks([], [])
        
        if j == 0:
            plt.ylabel(f"Eps: {eps}", fontsize=12, fontweight='bold')
            
        title = f"{orig} $\u2192$ {adv}"
        
        # Logic: Green if Correct, Red if Wrong
        color = 'green' if orig == adv else 'red'
        plt.title(title, color=color, fontsize=10)
        
        plt.imshow(ex, cmap="gray")

plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()
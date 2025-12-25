import numpy as np
import matplotlib.pyplot as plt 
import pickle 
import sys, os 

# Auto-detect filename
pkl_loc = "bulk_mnist_adversarial_examples.pkl"

if len(sys.argv) > 1:
    pkl_loc = sys.argv[1]

if not os.path.exists(pkl_loc):
    print(f"Error: Could not find {pkl_loc}. Run attack_mnist.py first.")
    exit()

print(f"Visualizing data from {pkl_loc}...")

with open(pkl_loc, "rb") as f: 
    adv_data_dict = pickle.load(f) 

xs = adv_data_dict["xs"]
y_trues = adv_data_dict["y_trues"]
noises  = adv_data_dict["noises"]
y_preds_adversarial = adv_data_dict["y_preds_adversarial"]  

total_samples = len(xs)
num_to_show = min(20, total_samples)

if total_samples == 0:
    print("No successful attacks found.")
    exit()

# Pick random images
idxs = np.random.choice(range(total_samples), size=(num_to_show,), replace=False)

plt.figure(figsize=(12, 12))

for matidx, idx in enumerate(idxs):
    orig_im = xs[idx].reshape(28,28)
    adv_im  = orig_im + noises[idx].reshape(28,28)
    
    # Concatenate side by side
    disp_im = np.concatenate((orig_im, adv_im), axis=1)
    
    plt.subplot(5, 4, matidx+1)
    plt.imshow(disp_im, "gray")
    plt.axis('off')
    
    plt.title(f"Orig: {y_trues[idx]} $\u2192$ Adv: {y_preds_adversarial[idx]}", fontsize=9)

plt.subplots_adjust(hspace=0.5, wspace=0.3)

print("Displaying grid...")
plt.show()
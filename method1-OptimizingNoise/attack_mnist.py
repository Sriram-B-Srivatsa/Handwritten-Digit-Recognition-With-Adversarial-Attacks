import numpy as np
import os, pickle
import random
import time
from attack import Attack 

# ==========================================
# CONFIG
# ==========================================
WEIGHTS_FILE = "weights.pkl"  
if not os.path.exists(WEIGHTS_FILE):
    # ORIGINAL LOCATION
    WEIGHTS_FILE = "../common/weights.pkl"

INPUT_FILE = "5k_samples.pkl"
OUTPUT_FILE = "bulk_mnist_adversarial_examples.pkl"

# ==========================================
# SETUP
# ==========================================
if not os.path.exists(INPUT_FILE):
    print(f"Error: {INPUT_FILE} not found. Run 'make_samples.py' first.")
    exit()

print(f"Loading Data from {INPUT_FILE}...")
with open(INPUT_FILE,"rb") as f: 
    samples = pickle.load(f) 
images = samples["images"]
labels = samples["labels"]

print(f"Loading Model from {WEIGHTS_FILE}...")
attacker = Attack(weights=WEIGHTS_FILE)

# Storage
xs, y_trues, y_preds_adversarial, noises = [], [], [], []
stats = {
    "total": 0,
    "success": 0,
    "fail": 0,
    "avg_iter": 0,
    "avg_noise": 0
}

print("\n" + "="*60)
print(f"{'PROGRESS':<10} | {'ORIG':<5} -> {'TARGET':<6} | {'STATUS':<10} | {'ITERS':<5} | {'NOISE'}")
print("="*60)

start_time = time.time()

# ==========================================
# ATTACK LOOP
# ==========================================
# We only process the first 50 images to save time 
for i, (x, y_true) in enumerate(zip(images[:50], labels[:50])):
    
    # 1. Pick a target that is NOT the real answer
    possible_targets = list(set(range(10)) - set([y_true]))
    y_target = random.choice(possible_targets)
    
    # 2. Run Attack
    noise, y_pred_adv, success, iters, noise_lvl = attacker.attack(x, y_true, y_target, regularization="l2")
    
    # 3. Update Stats
    stats["total"] += 1
    stats["avg_iter"] += iters
    stats["avg_noise"] += noise_lvl
    
    status_str = "SUCCESS" if success else "FAILED"
    color_code = "\033[92m" if success else "\033[91m" # Green or Red
    reset_code = "\033[0m"
    
    print(f"Img {i+1:<6} | {y_true:<5} -> {y_target:<6} | {color_code}{status_str:<10}{reset_code} | {iters:<5} | {noise_lvl:.5f}")

    if success:
        stats["success"] += 1
        xs.append(x)
        y_trues.append(y_true)
        y_preds_adversarial.append(y_pred_adv)
        noises.append(noise.squeeze())
    else:
        stats["fail"] += 1

# ==========================================
# FINAL SUMMARY
# ==========================================
stats["avg_iter"] /= stats["total"]
stats["avg_noise"] /= stats["total"]
duration = time.time() - start_time

print("\n" + "="*30)
print("      FINAL STATISTICS")
print("="*30)
print(f"Total Images:     {stats['total']}")
print(f"Successful Hacks: {stats['success']} ({(stats['success']/stats['total'])*100:.1f}%)")
print(f"Failed Hacks:     {stats['fail']}")
print(f"Avg Iterations:   {stats['avg_iter']:.1f}")
print(f"Avg Noise Level:  {stats['avg_noise']:.5f}")
print(f"Time Taken:       {duration:.1f} seconds")
print("="*30)

# Save
with open(OUTPUT_FILE,"wb") as f: 
    save_dict = {
        "xs": xs,
        "y_trues": y_trues,
        "y_preds_adversarial": y_preds_adversarial,
        "noises": noises
    }
    pickle.dump(save_dict, f) 
print(f"Results saved to {OUTPUT_FILE}")
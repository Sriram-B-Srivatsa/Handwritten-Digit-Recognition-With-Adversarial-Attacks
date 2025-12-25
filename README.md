# Adversarial Examples

Adversarial examples are inputs to machine learning models that an attacker has intentionally designed to cause the model to make a mistake; they’re like optical illusions for machines. However, they look almost identical to the original inputs when seen through the naked eye. 

Adversarial examples are an important aspect of AI research due to the security concerns regarding AI's widespread use in the real world. for e.g. An adversarialized stop sign might appear like a merge symbol to a self driving car, which compromises the safety of the vehicle.

This project is an attempt to implement 2 common methods to produce adversarial examples.The directory structure is as follows. 

```
.
+-- Method 1 - optimizing for noise --> 
|   +-- 5k_samples.pkl --> The 5k Images Extracted (from common/) on which we run Adversarial Attacks
|   +-- attack_mnist.py --> use attack.py on mnist dataset
|   +-- attack.py --> Class that performs the attack
|   +-- bulk_mnist_adversarial_examples.pkl --> The Model Trained on run Adversarial Examples (Improper Classification) via Optimization
|   +-- view_weights.py --> view '.pkl' files
|   +-- visualize_adv_examples.py --> vis the results
+-- Method 2 - Fast gradient sign method
|   +-- fgsm_results.pkl --> The Model Trained on run Adversarial Examples (Improper Classification) via FGSM
|   +-- mnist-fast-gradient.py  --> fgsm on Mnist dataset
|   +-- visualize_mnist.py --> vis the results
+-- common
|   +-- generated_digits --> Different Versions of Digits Generated for testing by Python's cv2 and numpy 
|   +-- mnist --> Training Data
|   +-- 5k_samples.pkl --> The 5k Images Extracted via 'generate_5k.py' on which we run Adversarial Attacks
|   +-- generate_5k.py --> extract 5k random mnist samples from the dataset 
|   +-- generate_test_data.py --> used to generated test data in 'generated_digits/' 
|   +-- predict_image.py --> used to test on data in 'generated_digits/' 
|   +-- train_mnist.py --> train a simple nn on mnist and save to weights.pkl
|   +-- view_weights.py --> view '.pkl' files
|   +-- webcam_digit.py --> Predicting Digit via Live Webcam (keep the digit inside the green box, ensure good lighting and ensure no obstruction)
|   +-- weights.pkl --> The initial trained weights based on mnist 
```

## Method 1 - Optimizing for noise

Neural networks are not stable to small perturbations in input space. Specifically, it is possible to optimize for a small perturbation that misclassifies an image but is visually similar to the original image. 

Here, we use SGD optimizer to find "r", we do this by fixing the input "x" and weights of the network and minimizing the cross entropy loss between network output and target label "l". 
We honor the 2nd constraint by clamping x+r to [0,1]. We also try to keep the values of "r" to a minimum by imposing L2/L1/No regularization. 

The following table shows the min, max and mean perturbation for No/L1/L2 regularization.

|                   |  Mean  |   Max   |   Min  |
|:-----------------:|:------:|:-------:|:------:|
| No regularization | 0.0151 | 1.00202 | -0.999 |
| L1 regularization | 0.0155 | 1.00323 | -1.000 |
| L2 regularization | 0.0150 | 1.00285 | -1.002 |

## Method 2 - Fast gradient sign method

This method makes use of the idea that deep models behave in a linear manner and that a large number of small variations in a high dimensional input space can cause a significant change in the output of the model.

Mean, Max, Min noise: 0.0373817, 0.1, -0.1

## Some observations 
1. FGSM is faster to compute in comparison to method 1. 
2. In FGSM, the noise is spread accross the entirety of the image instead of being localized. FGSM hence gives noticeably 'cleaner' images. 
3. The minimum epsilon required to change the classification of an image varies for each sample. Hence, to get the mimimum possible perturbation required for misclassification, one can run a bilinear search. 
4. In Method 1, it is possible to control the target class, however in FGSM it is not possible to do so. 
import pickle
file = "5k_samples.pkl"
data = pickle.load(open(file,"rb"))
print(data)
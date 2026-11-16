import numpy as np

def resample(X, factor=20):
    # averages every 20 neighbouring wavelengths: 4200 columns -> 210
    return X.reshape(len(X), -1, factor).mean(2)

def snv(X):
    # standardises each spectrum on its own (mean 0, std 1 per row)
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)

def preprocess(X):
    return snv(resample(X)).astype("float32")
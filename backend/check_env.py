
import sys
import numpy as np
import pandas as pd
import sklearn
import qiskit
import pennylane as qml
import torch

print("===== QuantumMed AI Environment =====")

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Qiskit:", qiskit.__version__)
print("PennyLane:", qml.__version__)
print("PyTorch:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

print("\nEnvironment verification completed!")

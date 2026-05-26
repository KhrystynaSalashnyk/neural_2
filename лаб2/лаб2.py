import math
import numpy as np
import matplotlib.pyplot as plt

# 1. REFERENCE PATTERNS (NETWORK MEMORY)
# Black = 1, White = -1
patterns = {
    'Ring': [
        -1,  1,  1, -1,
         1, -1, -1,  1,
         1, -1, -1,  1,
        -1,  1,  1, -1
    ],
    'Zigzag': [
         1, -1, -1,  1,
         1,  1, -1,  1,
         1, -1,  1,  1,
         1, -1, -1,  1
    ]
}

# 2. TEST INPUTS
test_vectors = {
    'Similar_to_Ring': [
        -1,  1,  1, -1,
         1, -1, -1,  1,
         1, -1, -1,  1,
         -1,  -1,  -1,  -1   # bottom row is noisy
    ],
    'Similar_to_Zigzag': [
         1, -1, -1,  1,
         1,  1, -1,  1,
         1, -1, -1,  1,  # one central pixel changed
         1, -1, -1,  1
    ],
    'Hybrid_Mix': [
         1,  1,  1,  1,
         1,  1, -1,  1,
         1, -1, -1,  1,
        -1,  1,  1, -1
    ]
}

# 3. PARAMETERS

pattern_names = list(patterns.keys())
N = 16                 # number of input neurons (pixels)
M = 2                  # number of output neurons (classes)
eps = 0.05             # inhibition coefficient
T = N / 2.0            # activation threshold
Emax = 0.001           # stabilization tolerance

# First layer weights (memory matrix)
weights = [[0.5 * x for x in patterns[name]] for name in pattern_names]

# Clipped linear activation
def activation(s, threshold):
    if s <= 0:
        return 0
    if s > threshold:
        return threshold
    return s

# 4. MAIN RECOGNITION LOOP
results = {}

for t_name, t_vec in test_vectors.items():
    print(f"--- Analyzing test: {t_name} ---")
    
    # STEP 1: Hamming layer (similarity computation)
    y1 = []
    for i in range(M):
        s = sum(t_vec[j] * weights[i][j] for j in range(N))
        y1.append(activation(s, T))
    
    # STEP 2: MAXNET competitive layer
    y2 = y1.copy()
    iteration = 0
    
    while True:
        y2_next = []
        for i in range(M):
            inhibition = eps * sum(y2[j] for j in range(M) if j != i)
            new_val = activation(y2[i] - inhibition, T)
            y2_next.append(new_val)
        
        diff = math.sqrt(sum((y2_next[i] - y2[i])**2 for i in range(M)))
        y2 = y2_next.copy()
        iteration += 1
        
        if diff <= Emax or iteration > 200:
            break
    
    winner_idx = y2.index(max(y2))
    results[t_name] = pattern_names[winner_idx]
    
    print(f"Final Y2 values: {y2}") 
    print(f"WINNER: {pattern_names[winner_idx]}")
    print(f"Result: '{results[t_name]}' in {iteration} iterations.\n")

# 5. VISUALIZATION

plt.figure(figsize=(15, 6))

# Show reference patterns
for i, name in enumerate(pattern_names):
    plt.subplot(2, 3, i + 1)
    plt.imshow(np.array(patterns[name]).reshape(4,4), cmap='gray_r')
    plt.title(f"Reference: {name}")
    plt.axis('off')

# Show test inputs and classification results
for i, (t_name, t_vec) in enumerate(test_vectors.items()):
    plt.subplot(2, 3, i + 4)
    plt.imshow(np.array(t_vec).reshape(4,4), cmap='gray_r')
    plt.title(f"Input: {t_name}\nNetwork says: {results[t_name]}")
    plt.axis('off')

plt.tight_layout()
plt.show()
# ensemble.py
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

BEST_THRESHOLD = 0.43  # definido no validation set

WEIGHTS = {
    "VGG19": 0.4,
    "ResNet50": 0.35,
    "EfficientNetB3": 0.25
}

y_true = np.load("probs/y_val.npy")

probs = []
weights = []

for name, w in WEIGHTS.items():
    probs.append(np.load(f"probs/{name}_val_probs.npy"))
    weights.append(w)

probs = np.vstack(probs)
weights = np.array(weights)
weights /= weights.sum()

# 🔹 HARD VOTING
hard_preds = (probs >= BEST_THRESHOLD).astype(int)
y_hard = np.round(hard_preds.mean(axis=0))

# 🔹 SOFT VOTING
p_soft = probs.mean(axis=0)
y_soft = (p_soft >= BEST_THRESHOLD)

# 🔹 WEIGHTED SOFT VOTING
p_weighted = np.sum(weights[:, None] * probs, axis=0)
y_weighted = (p_weighted >= BEST_THRESHOLD)

for name, y_pred in {
    "Hard": y_hard,
    "Soft": y_soft,
    "Weighted Soft": y_weighted
}.items():
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred))

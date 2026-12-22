import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(21)
centers = [(25, 25), (75, 80), (85, 25), (25, 80), (55, 50)]
parts = [rng.normal(c, (9, 10), size=(100, 2)) for c in centers]
X = np.clip(np.vstack(parts), 1, 100)
df = pd.DataFrame(X, columns=["annual_income_index", "spending_score"])
scaler = StandardScaler()
scaled = scaler.fit_transform(df)
scores = {}
for k in range(2, 8):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
    scores[k] = silhouette_score(scaled, labels)
best_k = max(scores, key=scores.get)
model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["segment"] = model.fit_predict(scaled)
print("Silhouette scores:", {k: round(v, 3) for k, v in scores.items()})
print("\nSegment profiles:\n", df.groupby("segment").mean().round(1))
pca = PCA(n_components=2)
coords = pca.fit_transform(scaled)
plt.figure(figsize=(9, 6))
sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=df["segment"], palette="tab10", s=45)
plt.title(f"Customer Segments (K-Means, k={best_k})")
plt.xlabel("Principal component 1")
plt.ylabel("Principal component 2")
plt.tight_layout()
plt.savefig("customer_segments.png", dpi=160)
df.to_csv("segmented_customers.csv", index=False)
print("\nSaved customer_segments.png and segmented_customers.csv")

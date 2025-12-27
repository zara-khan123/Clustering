import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = np.array([[1, 2],[2, 3],[3, 4],[8, 8],[9, 10],[10, 12]])

kmeans = KMeans(n_clusters=2, random_state=21)
kmeans.fit(X)
labels = kmeans.labels_

plt.scatter(X[:,0], X[:,1], c=labels, cmap='viridis', marker='o')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='red', marker='x')
plt.title('K-mean clustering')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
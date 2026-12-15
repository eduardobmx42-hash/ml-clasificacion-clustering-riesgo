import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Dataset tabular con valores faltantes simulados
np.random.seed(42)
X = pd.DataFrame(np.random.randn(600, 6), columns=[f'Var_{i}' for i in range(6)])
X.iloc[0:30, 0] = np.nan
y = (X['Var_1'] + X['Var_2'] + np.random.randn(600)*0.5 > 0).astype(int)

# Preprocesamiento: Imputación por mediana + Estandarización
X_clean = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X))

# Reducción de Dimensionalidad (PCA a 2 componentes para visualización)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_clean)

# Segmentación no supervisada (K-Means)
clusters = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_pca)

# Comparación de 4 Modelos Supervisados
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.25, random_state=42)
modelos = {
    "Regresión Logística": LogisticRegression(),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(kernel='rbf'),
    "Árbol de Decisión": DecisionTreeClassifier(max_depth=4, random_state=42)
}

resultados = {}
for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    resultados[nombre] = accuracy_score(y_test, modelo.predict(X_test)) * 100

# Gráfica comparativa de exactitud + clusters PCA
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.7)
ax1.set_title('Segmentación K-Means sobre Componentes PCA')
ax1.set_xlabel('Componente Principal 1')
ax1.set_ylabel('Componente Principal 2')

ax2.barh(list(resultados.keys()), list(resultados.values()), color='#2b5c8f')
ax2.set_xlim(0, 100)
ax2.set_xlabel('Exactitud / Accuracy (%)')
ax2.set_title('Comparativa de Modelos de Clasificación')

plt.tight_layout()
plt.savefig('grafica_ml_pca_modelos.png', dpi=300)
plt.show()

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from mpl_toolkits.mplot3d import Axes3D

# ============================
# 1. Cargar dataset
# ============================
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
species = iris.target_names

# ============================
# 2. Entrenar modelo
# ============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ============================
# 3. Dashboard
# ============================
st.title("🌸 Clasificación de Especies de Iris")
st.write("Este dashboard permite predecir la especie de una flor Iris a partir de sus medidas.")

# ---- Métricas del modelo ----
st.header("📊 Métricas del Modelo")
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
rec = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

st.write(f"**Accuracy:** {acc:.2f}")
st.write(f"**Precision:** {prec:.2f}")
st.write(f"**Recall:** {rec:.2f}")
st.write(f"**F1-score:** {f1:.2f}")

# Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=species, yticklabels=species)
ax.set_xlabel("Predicción")
ax.set_ylabel("Real")
st.pyplot(fig)

# ---- Panel de entrada ----
st.header("🔮 Predicción de Nueva Flor")
sl = st.number_input("Sepal length (cm)", min_value=4.0, max_value=8.0, step=0.1)
sw = st.number_input("Sepal width (cm)", min_value=2.0, max_value=4.5, step=0.1)
pl = st.number_input("Petal length (cm)", min_value=1.0, max_value=7.0, step=0.1)
pw = st.number_input("Petal width (cm)", min_value=0.1, max_value=2.5, step=0.1)

if st.button("Predecir especie"):
    new_pred = model.predict([[sl, sw, pl, pw]])[0]
    st.success(f"La especie predicha es: **{species[new_pred]}**")

    # Gráfico 3D con el nuevo punto
    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(X['sepal length (cm)'], X['sepal width (cm)'], X['petal length (cm)'],
                         c=y, cmap='viridis', s=50)
    ax.scatter(sl, sw, pl, c='red', s=100, marker='*', label="Nueva muestra")
    ax.set_xlabel("Sepal length")
    ax.set_ylabel("Sepal width")
    ax.set_zlabel("Petal length")
    ax.legend()
    st.pyplot(fig)

# ---- Visualizaciones adicionales ----
st.header("📈 Visualizaciones del Dataset")
st.subheader("Distribución de características")
fig, ax = plt.subplots(2,2, figsize=(10,8))
sns.histplot(X['sepal length (cm)'], kde=True, ax=ax[0,0])
sns.histplot(X['sepal width (cm)'], kde=True, ax=ax[0,1])
sns.histplot(X['petal length (cm)'], kde=True, ax=ax[1,0])
sns.histplot(X['petal width (cm)'], kde=True, ax=ax[1,1])
plt.tight_layout()
st.pyplot(fig)

st.subheader("Matriz de dispersión")
fig = sns.pairplot(pd.DataFrame(X, columns=iris.feature_names).assign(species=[species[i] for i in y]),
                   hue="species")
st.pyplot(fig)

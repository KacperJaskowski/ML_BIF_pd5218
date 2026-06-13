# Importowanie bibliotek
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Wczytywanie danych

data = {
    'TP53_expr': [2.1, 8.5, 1.8, 6.2, 7.9, 3.1, 9.2, 2.8],
    'BRCA1_expr': [3.4, 7.2, 2.5, 6.1, 6.8, 4.0, 7.9, 3.9],
    'TF_motifs': [2, 6, 1, 4, 5, 2, 6, 3],
    'KRAS':   [1.2, 7.1, 0.9, 6.8, 1.5, 5.5, 1.0, 6.3],
    'Cancer_status': [0, 1, 0, 1, 1, 0, 1, 0]  
}

df = pd.DataFrame(data)
X = df[['TP53_expr', 'BRCA1_expr', 'TF_motifs', 'KRAS']]
y = df['Cancer_status']

#Podział danych
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Drzewo decyzyjne 

# Trenujemy drzewo
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)

# Predykcja
y_pred_tree = tree_model.predict(X_test)

# Ocena
print("Drzewo decyzyjne - Accuracy:", accuracy_score(y_test, y_pred_tree))
print("Classification Report:\n", classification_report(y_test, y_pred_tree))


plt.figure(figsize=(10,6))
plot_tree(tree_model, feature_names=X.columns, class_names=['Healthy', 'Cancer'], filled=True)
plt.title("Drzewo decyzyjne")
plt.show()

# Las losowy

# Trenujemy las losowy
forest_model = RandomForestClassifier(n_estimators=100, random_state=42)
forest_model.fit(X_train, y_train)

# Predykcja
y_pred_forest = forest_model.predict(X_test)

# Ocena
print("Las losowy - Accuracy:", accuracy_score(y_test, y_pred_forest))
print("Classification Report:\n", classification_report(y_test, y_pred_forest))

# Macierze błędów
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_tree, ax=ax[0], display_labels=["Healthy", "Cancer"])
ax[0].set_title("Drzewo decyzyjne")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_forest, ax=ax[1], display_labels=["Healthy", "Cancer"])
ax[1].set_title("Las losowy")

plt.tight_layout()
plt.show()


# Drzewo decyzyjne - Accuracy: 1.0
# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         1
#            1       1.00      1.00      1.00         1

#     accuracy                           1.00         2
#    macro avg       1.00      1.00      1.00         2
# weighted avg       1.00      1.00      1.00         2

# Las losowy - Accuracy: 1.0
# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         1
#            1       1.00      1.00      1.00         1

#     accuracy                           1.00         2
#    macro avg       1.00      1.00      1.00         2
# weighted avg       1.00      1.00      1.00         2

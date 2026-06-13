import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# Dane wejściowe
data = {
    'TP53_expr': [2.1, 8.5, 1.8, 6.2, 7.9, 3.1, 9.2, 2.8, 6.8, 4.3, 7.5, 3.6, 5.2, 8.1, 1.9, 3.7, 5.9, 2.2, 6.5, 7.8],
    'BRCA1_expr': [3.4, 7.2, 2.5, 6.1, 6.8, 4.0, 7.9, 3.9, 6.6, 4.2, 7.0, 4.1, 5.8, 7.3, 2.2, 3.8, 5.5, 3.0, 6.0, 7.1],
    'TF_motifs': [2, 6, 1, 4, 5, 2, 6, 3, 5, 3, 5, 2, 3, 6, 1, 3, 4, 2, 5, 5],
    'MYC_expr': [1.5, 4.8, 1.2, 3.9, 5.1, 2.0, 4.9, 1.8, 3.8, 2.4, 4.5, 2.2, 3.1, 4.7, 1.3, 2.5, 3.7, 1.6, 4.1, 5.0],
    'CDKN2A_expr': [0.8, 2.3, 0.6, 1.7, 2.5, 1.0, 2.4, 0.9, 1.8, 1.2, 2.1, 1.1, 1.6, 2.2, 0.7, 1.3, 1.9, 0.8, 2.0, 2.6],
    'Promoter_methylation': [70, 20, 85, 30, 25, 65, 15, 75, 35, 60, 18, 55, 40, 22, 80, 58, 33, 68, 28, 19],
    'Chromatin_accessibility': [0.35, 0.92, 0.25, 0.78, 0.89, 0.42, 0.94, 0.31, 0.74, 0.45, 0.90, 0.50, 0.63, 0.91, 0.22, 0.47, 0.70, 0.38, 0.81, 0.93],
    'Cancer_status': [0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# Przygotowanie danych
X = df.drop(columns='Cancer_status')
y = df['Cancer_status']


# Podział na zbiór treningowy i testowy
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.40, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

# Definicja i trenowanie sieci neuronowej
#mlp = MLPClassifier(hidden_layer_sizes=(8, 4), activation='relu', max_iter=1000, random_state=42)

# mlp = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', max_iter=2000, random_state=42)

mlp = MLPClassifier(hidden_layer_sizes=(5, 2), activation='relu', max_iter=300, random_state=42)



mlp.fit(X_train, y_train)

# Predykcja
y_pred = mlp.predict(X_test)

# Ocena
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

# Wyniki
print("Accuracy:", round(accuracy, 2))
print("Precision:", round(precision, 2))
print("Recall:", round(recall, 2))
print("F1-score:", round(f1, 2))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Wizualizacja macierzy pomyłek
plt.figure(figsize=(5, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Purples', xticklabels=['Zdrowy', 'Rak'], yticklabels=['Zdrowy', 'Rak'])
plt.xlabel('Przewidziana klasa')
plt.ylabel('Rzeczywista klasa')
plt.title('Macierz pomyłek - Sieć neuronowa MLP')
plt.tight_layout()
plt.show()


# Użyj powyższego przykładu i przetestuj sieć neuronową, zmieniając podział zbiorów testowych i treningowych 
# (wypróbuj przynajmniej 2 różne wartości) oraz zmień wartości zawierające się w modelu 
# - liczbę iteracji, ilość neuronów, czy funkcję aktywacji (wypróbuj minimum 2 warianty).  
# Oceń działanie sieci po zmianach, sprawdź czy zmieniły się metryki 
# (zawrzyj różnice lub ich brak w komentarzu na końcu kodu).

# Przetestowałem 3 warianty wielkosci grupy testowej (10%, 25% i 40%). Między grupami 25% i 40% nieznaczna różnica pojawiła sie
# dopiero przy zmianie parametrów sieci na warstwy ukryte: 5 i 2 neurony oraz ograniczeniu maksymalnej liczby iteracji do 300. 
# W tym najsłabszym wariancie model uległ niedouczeniu, co poskutkowało spadkiem Accuracy do 0.40 przy grupie testowej 25% oraz 0.38 przy grupie testowej 40%. 
# Sieć całkowicie zatraciła zdolność rozpoznawania pacjentów zdrowych (Precision i Recall dla klasy 0 wynoszą 0.0),
# masowo przypisując wszystkich do klasy 1 ("Rak"). Z kolei w przypadku modeli o wyższej złożoności (8,4 lub 16 neuronów i >1000 iteracji) wyniki były
# bezbłędne (Accuracy = 1.0) zarówno dla podziału 25%, jak i 40%, co dowodzi, że zbiór jest separowalny, jeśli tylko sieć ma wystarczająco dużo czasu i pojemności na naukę.
# Przy grupie testowej wynoszącej 10% (2 próbki) Precision, Recall i F1-score zawsze wynosiły 0.0. Do tak małego zbioru testowego nie trafiał ani jeden pacjent z klasy 1, 
# przez co matematyczne wyliczenie skuteczności wykrywania choroby przez algorytm stało się niemożliwe.


# ------------------------------------------------------
# 25% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(8, 4), activation='relu', max_iter=1000, random_state=42)
# Accuracy: 1.0
# Precision: 1.0
# Recall: 1.0
# F1-score: 1.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         3
#            1       1.00      1.00      1.00         2

#     accuracy                           1.00         5
#    macro avg       1.00      1.00      1.00         5
# weighted avg       1.00      1.00      1.00         5

# -------------------------------------------------------
#40% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(8, 4), activation='relu', max_iter=1000, random_state=42)
# Accuracy: 1.0
# Precision: 1.0
# Recall: 1.0
# F1-score: 1.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         5
#            1       1.00      1.00      1.00         3

#     accuracy                           1.00         8
#    macro avg       1.00      1.00      1.00         8
# weighted avg       1.00      1.00      1.00         8

# ------------------------------------------------------
# 10% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(8, 4), activation='relu', max_iter=1000, random_state=42)
# Accuracy: 1.0
# Precision: 0.0
# Recall: 0.0
# F1-score: 0.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         2

#     accuracy                           1.00         2
#    macro avg       1.00      1.00      1.00         2
# weighted avg       1.00      1.00      1.00         2

# ------------------------------------------------------
# 25% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', max_iter=2000, random_state=42)
# Accuracy: 1.0
# Precision: 1.0
# Recall: 1.0
# F1-score: 1.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         3
#            1       1.00      1.00      1.00         2

#     accuracy                           1.00         5
#    macro avg       1.00      1.00      1.00         5
# weighted avg       1.00      1.00      1.00         5

# -------------------------------------------------------
#40% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', max_iter=2000, random_state=42)
# Accuracy: 1.0
# Precision: 1.0
# Recall: 1.0
# F1-score: 1.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         5
#            1       1.00      1.00      1.00         3

#     accuracy                           1.00         8
#    macro avg       1.00      1.00      1.00         8
# weighted avg       1.00      1.00      1.00         8

# ------------------------------------------------------
# 10% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(16,), activation='relu', max_iter=2000, random_state=42)
# Accuracy: 1.0
# Precision: 0.0
# Recall: 0.0
# F1-score: 0.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       1.00      1.00      1.00         2

#     accuracy                           1.00         2
#    macro avg       1.00      1.00      1.00         2
# weighted avg       1.00      1.00      1.00         2

# ------------------------------------------------------
# 25% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(5, 2), activation='relu', max_iter=300, random_state=42)
# Accuracy: 0.4
# Precision: 0.4
# Recall: 1.0
# F1-score: 0.57

# Classification Report:
#                precision    recall  f1-score   support

#            0       0.00      0.00      0.00         3
#            1       0.40      1.00      0.57         2

#     accuracy                           0.40         5
#    macro avg       0.20      0.50      0.29         5
# weighted avg       0.16      0.40      0.23         5

# ------------------------------------------------------
# 40% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(5, 2), activation='relu', max_iter=300, random_state=42)
# Accuracy: 0.38
# Precision: 0.38
# Recall: 1.0
# F1-score: 0.55

# Classification Report:
#                precision    recall  f1-score   support

#            0       0.00      0.00      0.00         5
#            1       0.38      1.00      0.55         3

#     accuracy                           0.38         8
#    macro avg       0.19      0.50      0.27         8
# weighted avg       0.14      0.38      0.20         8

# ------------------------------------------------------
# 10% grupa testowa mlp = MLPClassifier(hidden_layer_sizes=(5, 2), activation='relu', max_iter=300, random_state=42)
# Accuracy: 0.0
# Precision: 0.0
# Recall: 0.0
# F1-score: 0.0

# Classification Report:
#                precision    recall  f1-score   support

#            0       0.00      0.00      0.00       2.0
#            1       0.00      0.00      0.00       0.0

#     accuracy                           0.00       2.0
#    macro avg       0.00      0.00      0.00       2.0
# weighted avg       0.00      0.00      0.00       2.0
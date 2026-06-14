# Do realizacji projektu należy wykorzystać język Python. Najważniejszą częścią projektu jest interpretacja wyników modelu, 
# określenie czy model został prawidłowo dobrany, czy model jest skuteczny, co mogłoby potencjalnie poprawić jego działanie i czy może można byłoby 
# wykorzystać inne modele (dlaczego tak i jakie? dlaczego nie?). Wysokość metryk modelu nie jest tak istotna jak interpretacja wyników i wnioski. 

# Kroki, które musi zawierać projekt: 
    # Pobranie danych
    # Eksploracja danych
    # Przetwarzanie danych
    # Podział na zbiory treningowy i testowy
    # Budowa modelu ML
    # Ewaluacja modelu i interpretacja wyników


# Projekt 1: Predykcja funkcji genów na podstawie ekspresji RNA-Seq
# Cel projektu
# Celem projektu jest stworzenie modelu uczenia maszynowego, który będzie przewidywał funkcję genów na podstawie ich ekspresji RNA-Seq. 
# Model powinien sklasyfikować geny do określonych kategorii biologicznych.

# Opis danych:
# Gene_ID: identyfikator genu (np. Gene_1)
# Tissue_1 do Tissue_10: ekspresja genu w różnych tkankach (TPM, dane syntetyczne)
# Gene_Function: przypisana funkcja biologiczna genu:
    # enzyme
    # receptor
    # transcription_factor
    # structural_protein

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold


df = pd.read_csv("dane_projekt1 (2).csv")
print("\n--- podstawowe statystyki ---")
print(df.describe())
print(df.info())

print("\n--- podział rodzajów funkcji pełnionych przez geny ---")
print(df['Gene_Function'].value_counts())

X = df.drop(['Gene_Function', 'Gene_ID'], axis=1) 
y = df['Gene_Function']


model_rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42,
    class_weight='balanced'
    )

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model_rf, X, y, cv=cv, scoring='accuracy')

print("\n--- wyniki walidacji krzyżowej ---")
print(f"Dokładność w poszczególnych podziałach: {np.round(scores, 2)}")
print(f"ŚREDNIA DOKŁADNOŚĆ MODELU: {scores.mean():.2f} (+/- {scores.std():.2f})")

model_rf.fit(X, y)
feature_importances = model_rf.feature_importances_

indices = np.argsort(feature_importances)[::-1]
features_sorted = X.columns[indices]
importances_sorted = feature_importances[indices]

plt.figure(figsize=(10, 6))
plt.bar(range(X.shape[1]), importances_sorted, color='blue', align='center')
plt.xticks(range(X.shape[1]), features_sorted, rotation=45, ha='right')
plt.title('Najbardziej znaczące cechy')
plt.ylabel('Poziom istotnoci')
plt.tight_layout()
plt.show()

# --- raport końcowy ---
# Z grupy danych przekazanych do nauki wykluczono kolumny z funkcjami genu, a także z ich ID. Ten zabieg wymusił na modelu naukę tylko z surowych danych. 
# Za pomocą walidacji krzyżowej dane zostały podzielone na 5 grup, a dzięki funkcji Stratified każda z tych grup zachowała balans rodzaju funkcji genu. 
# Taka decyzja została podjęta, ponieważ zbiór danych jest bardzo mały, a dzięki zastosowaniu walidacji krzyżowej
# ilość materiału, na którym uczył się i testował model, została zmaksymalizowana. Modelem ML, który został wybrany do analizy, jest Random Forest. 
# Wygenerowano 100 drzew o maksymalnej głębokości 3 pytań. Zdecydowano się na wielkość 3, żeby uniknąć overfittingu. Dodatkowo wyznaczono parametr class_weight jako balanced, 
# aby algorytm nie ignorował rzadziej występujących klas biologicznych.

# Po wytrenowaniu modelu, skuteczność w poszczególnych podziałach testowych ukształtowała się na następującym poziomie: 0.3, 0.3, 0.4, 0.2, 0.2.
# Średnia dokładność (Accuracy) modelu wyniosła: 0.28 (+/- 0.07). Pomimo niskiej skuteczności predykcji, udało się wykazać, 
# które parametry miały największy wpływ na podział decyzyjny drzew. Najbardziej znaczącymi diagnostycznie zmiennymi okazały się:
#     Tissue_5 – poziom istotności = 0.14
#     Tissue_1 – poziom istotności = 0.12
# Biorąc pod uwagę fakt, że zbiór zawierał 4 kategorie genów, wynik na poziomie 28% świadczy o tym, że model nie zdołał odnaleźć silnych reguł decyzyjnych. 
# Oznacza to, że same surowe wartości poziomu ekspresji w badanych tkankach nie niosą wystarczającego sygnału biologicznego, aby bezbłędnie sklasyfikować funkcję tych konkretnych genów.

# Alternatywnym modelem, który początkowo rozważano do przeprowadzenia klasyfikacji, był Support Vector Machine (SVM). Ostatecznie zrezygnowano z niego 
# na rzecz Lasów Losowych, ponieważ SVM jako model oparty na odległościach geometrycznych wymagałby skalowania i normalizacji danych wejściowych, podczas gdy drzewa decyzyjne 
# radzą sobie z surowymi wartościami liczbowymi.

# --- podstawowe statystyki ---
#         Tissue_1   Tissue_2   Tissue_3  ...   Tissue_8   Tissue_9  Tissue_10
# count  50.000000  50.000000  50.000000  ...  50.000000  50.000000  50.000000
# mean    9.650018  10.507886   9.594654  ...   9.753132  10.681131   9.582222
# std     4.662643   4.777863   4.953694  ...   4.328336   4.509407   5.430526
# min     0.406144   0.196161   0.337211  ...   0.201649   1.483088   0.062155
# 25%     5.926023   7.283070   6.277186  ...   7.009722   7.371066   6.159043
# 50%     9.812685  10.259566   9.876692  ...   9.849409  10.493319   9.169161
# 75%    11.891990  14.195351  13.383086  ...  12.246496  12.601090  13.034496
# max    21.573293  19.261391  20.610781  ...  19.483965  25.394404  29.263657

# [8 rows x 10 columns]
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 50 entries, 0 to 49
# Data columns (total 12 columns):
#  #   Column         Non-Null Count  Dtype  
# ---  ------         --------------  -----  
#  0   Gene_ID        50 non-null     object 
#  1   Tissue_1       50 non-null     float64
#  2   Tissue_2       50 non-null     float64
#  3   Tissue_3       50 non-null     float64
#  4   Tissue_4       50 non-null     float64
#  5   Tissue_5       50 non-null     float64
#  6   Tissue_6       50 non-null     float64
#  7   Tissue_7       50 non-null     float64
#  8   Tissue_8       50 non-null     float64
#  9   Tissue_9       50 non-null     float64
#  10  Tissue_10      50 non-null     float64
#  11  Gene_Function  50 non-null     object 
# dtypes: float64(10), object(2)
# memory usage: 4.8+ KB
# None

# --- podział rodzajów funkcji pełnionych przez geny ---
# Gene_Function
# receptor                16
# transcription_factor    13
# structural_protein      12
# enzyme                   9
# Name: count, dtype: int64

# --- wyniki walidacji krzyżowej ---
# Dokładność w poszczególnych podziałach: [0.3 0.3 0.4 0.2 0.2]
# ŚREDNIA DOKŁADNOŚĆ MODELU: 0.28 (+/- 0.07)

# --- najbardziej znaczące diagnostycznie tkanki ---
# Tissue_5 - poziom istotnosci = 0.14
# Tissue_1 - poziom istotnosci = 0.12


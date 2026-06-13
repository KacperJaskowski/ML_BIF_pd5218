import pandas as pd
from sklearn.model_selection import train_test_split


df = pd.read_csv("C:/Users/kacpe/Desktop/BioInf PJATK/ML/dane_projekt1 (1).csv")


print("\n--- podstawowe statystyki ---")
print(df.describe())

print(df.info())

print("\n--- podział rodzajów funkcji pełnionych przez geny ---")
print(df['Gene_Function'].value_counts())
X = df.drop(['Gene_Function', 'Gene_ID'], axis=1) 
y = df['Gene_Function']


# Dzielimy dane na 80% treningowe + walidacyjne, 20% testowe
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    stratify=y, 
    random_state=42
    )

# Dzielimy dane treningowe na 75% trening + 25% walidacja (czyli 60%/20% globalnie)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, 
                                                  test_size=0.25, 
                                                  stratify=y_temp, 
                                                  random_state=42
                                                  )

# Podsumowanie
print(f"Zbiór treningowy (X_train):   {X_train.shape}")
print(f"Zbiór walidacyjny (X_val):    {X_val.shape}")
print(f"Zbiór testowy (X_test):       {X_test.shape}")
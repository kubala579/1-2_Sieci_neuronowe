import pandas as pd #tabele z danymi
from sklearn.model_selection import train_test_split #podział danych na treningowe i testowe
from sklearn.neural_network import MLPClassifier #sieć neuronowa
from sklearn.metrics import accuracy_score #dokładność klasyfikacji

wiek = [15,20,40,17,24,44,16,48,37,19]
wzrost_cm = [170,177,180,190,190,187,199,169,166,183]
waga_kg = [70,88,95,68,99,75,72,80,87,90]
klasa = [0, 0, 1, 0, 1, 1, 0, 1, 1, 0]

df = pd.DataFrame(
    {
        'wiek':wiek,
        'wzrost_cm':wzrost_cm,
        'waga_kg':waga_kg,
        'klasa':klasa    
    }
)
print("Dane:\n" , df , "\n")
nowe_obiekty = df.sample(3, random_state=49)
df_train_test = df.drop(nowe_obiekty.index)
print("Wylosowane obiekty:\n" ,nowe_obiekty, "\n")
print("Dane treningowe i testowe:\n",df_train_test, "\n")
X = df_train_test[['wiek', 'wzrost_cm', 'waga_kg']]
y = df_train_test['klasa']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=49)  # podział danych na trening i test (2:1)
clf = MLPClassifier(hidden_layer_sizes=(1,), activation='relu', max_iter=500)  # tworzenie sieci: 1 warstwa ukryta z 1 neuronem, relu, max 500 iteracji
clf.fit(X_train, y_train)  # uczenie sieci na danych treningowych
y_pred = clf.predict(X_test)  # przewidywanie klas dla danych testowych
print("Dokładność na zbiorze testowym:", round(accuracy_score(y_test, y_pred), 2))
# Wybieramy cechy nowych obiektów
X_new = nowe_obiekty[['wiek', 'wzrost_cm', 'waga_kg']]
# Przewidywanie klas dla nowych obiektów
y_new_pred = clf.predict(X_new)
print("Przewidywane klasy dla nowych obiektów:", y_new_pred, "\n")
# Lista konfiguracji sieci do testów
configs = [
    {'hidden_layer_sizes': (2,), 'activation': 'relu'},      # 2 neurony w jednej warstwie
    {'hidden_layer_sizes': (1,), 'activation': 'tanh'},      # 1 neuron, tanh
    {'hidden_layer_sizes': (2,2), 'activation': 'logistic'}  # dwie warstwy po 2 neurony, sigmoid
]
for i, cfg in enumerate(configs, 1):
    clf = MLPClassifier(hidden_layer_sizes=cfg['hidden_layer_sizes'], 
                        activation=cfg['activation'], max_iter=5000)
    clf.fit(X_train, y_train)
    y_test_pred = clf.predict(X_test)
    y_new_pred = clf.predict(X_new)
    
    print(f"--- Eksperyment {i} ---")
    print("Konfiguracja sieci:", cfg)
    print("Dokładność na zbiorze testowym:", round(accuracy_score(y_test, y_test_pred), 2))
    print("Przewidywane klasy dla nowych obiektów:", y_new_pred, "\n")

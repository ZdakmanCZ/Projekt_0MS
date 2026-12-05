"""
Hlavný skript projektu „Spokojnosť pasažierov aeroliniek“.

Spúšťa sa príkazom:  python main.py

Postup:
  1. pripraví dáta (data_prep.py),
  2. natrénuje a vyhodnotí tri modely: Decision Tree, Random Forest a SVM
     (MethodsML.py),
  3. vypíše súhrnnú tabuľku výsledkov do terminálu,
  4. uloží súhrnný porovnávací graf pre poster do priečinka „grafy/“.
"""

import pandas as pd              # súhrnná tabuľka výsledkov
import matplotlib.pyplot as plt  # súhrnný graf
from data_prep import priprav_data                         # funkcia na prípravu dát
from MethodsML import decision_tree, random_forest, svm    # funkcie s tromi modelmi


# ------------------------------------------------------------------
# 1. Príprava dát
# ------------------------------------------------------------------
# Načíta CSV súbory, vyčistí ich a rozdelí na vstupy (X) a cieľovú premennú (y)
# pre trénovaciu aj testovaciu množinu
X_train, X_test, y_train, y_test = priprav_data("data/train.csv", "data/test.csv")

# ------------------------------------------------------------------
# 2. Spustenie a vyhodnotenie všetkých 3 modelov
# ------------------------------------------------------------------
# Každá funkcia model natrénuje, vyhodnotí, uloží svoje grafy a vráti
# slovník s metrikami.
vysledky = [
    decision_tree(X_train, X_test, y_train, y_test),
    random_forest(X_train, X_test, y_train, y_test),
    svm(X_train, X_test, y_train, y_test),
]

# ------------------------------------------------------------------
# 3. Súhrnná tabuľka v termináli
# ------------------------------------------------------------------
# Zo zoznamu slovníkov vznikne DataFrame: každý slovník je jeden riadok
# (model) a kľúče slovníka sú stĺpce (metriky).
tabulka = pd.DataFrame(vysledky)
print("=== SOUHRNNÉ SROVNÁNÍ MODELŮ ===")
# tabulka s hodnotami zaokruhlenymi na 2 desatinne miesta a bez cisiel riadkov
print(tabulka.round(2).to_string(index=False))

# ------------------------------------------------------------------
# 4. Súhrnný graf pre poster
# ------------------------------------------------------------------
# Jeden obrázok s dvoma grafmi vedľa seba
# ax1 = presnosť modelov, ax2 = čas trénovania.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Ľavý graf: stĺpcový graf Accuracy a F1 pre každý model.
# set_index("Model") nastaví názvy modelov ako popisky na osi x,
# s vodorovnym textom.
tabulka.set_index("Model")[["Accuracy (%)", "F1 (%)"]].plot(
    kind="bar", ax=ax1, color=["steelblue", "darkorange"], rot=0
)
ax1.set_title("Porovnání přesnosti modelů")
ax1.set_ylabel("Úspěšnost (%)")
# Keďže všetky modely majú vysokú úspešnosť, os y začína na 85 %.
# preto vyzerajú rozdiely na grafe väčšie, než reálne sú.
ax1.set_ylim(85, 100)
# Nad každý stĺpec vypíše jeho presnú hodnotu na 2 desatinné miesta.
# ax1.containers obsahuje skupiny stĺpcov (jednu pre Accuracy, jednu pre F1).
for kontejner in ax1.containers:
    ax1.bar_label(kontejner, fmt="%.2f", fontsize=8)

# Pravý graf: čas trénovania (fit) každého modelu v sekundách.
# Ukazuje, že vyššia presnosť môže byť vykúpená výrazne dlhším výpočtom (SVM).
tabulka.set_index("Model")["Fit (s)"].plot(
    kind="bar", ax=ax2, color="seagreen", rot=0
)
ax2.set_title("Čas trénování modelů (fit)")
ax2.set_ylabel("Čas (sekundy)")
# Nad každý stĺpec vypíše čas s jedným desatinným miestom a jednotkou „s“.
for kontejner in ax2.containers:
    ax2.bar_label(kontejner, fmt="%.1f s", fontsize=9)

plt.tight_layout()                                     # aby sa grafy a popisky neprekrývali
plt.savefig("grafy/srovnani_modelu.png", dpi=300)      # uloženie vo vysokom rozlíšení pre poster
plt.close()
print("\nHotovo! Všechny grafy byly uloženy do složky 'grafy/'.")

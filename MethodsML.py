"""
Modely strojového učenia pre projekt „Spokojnosť pasažierov aeroliniek“.

Modul obsahuje tri funkcie, z ktorých každá natrénuje a vyhodnotí jeden
klasifikačný model:
  1. decision_tree()  – rozhodovací strom,
  2. random_forest()  – náhodný les (súbor mnohých rozhodovacích stromov),
  3. svm()            – metóda podporných vektorov (Support Vector Machine)
                        s RBF jadrom.

Každá funkcia:
  - natrénuje model na trénovacích dátach a zmeria čas trénovania,
  - urobí predikciu na testovacích dátach a zmeria jej čas,
  - vypočíta metriky Accuracy, Precision, Recall a F1,
  - uloží maticu zámen (a prípadne ďalšie grafy) do priečinka „grafy/“,
  - vráti slovník s výsledkami, z ktorého main.py zostaví súhrnnú tabuľku.

Pomocná funkcia uloz_matici_zamen() vykresľuje maticu zámen jednotne
pre všetky tri modely.
"""

import os                        # vytvorenie priečinka na grafy
import time                      # meranie času trénovania a predikcie
import pandas as pd              # práca s tabuľkami (tu na dôležitosť príznakov)
import matplotlib.pyplot as plt  # kreslenie grafov
import seaborn as sns            # heatmapa pre maticu zámen
from sklearn.tree import DecisionTreeClassifier, plot_tree  # rozhodovací strom a jeho vykreslenie
from sklearn.ensemble import RandomForestClassifier         # náhodný les
from sklearn.svm import SVC                                 # SVM klasifikátor
from sklearn.pipeline import make_pipeline                  # spojenie viacerých krokov do jedného modelu
from sklearn.preprocessing import StandardScaler            # štandardizácia (škálovanie) dát
from sklearn.metrics import (    # metriky na vyhodnotenie úspešnosti modelu
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def uloz_matici_zamen(cm, nazev_modelu, nazev_souboru):
    """
    Vykreslí a uloží maticu zámen (confusion matrix) ako obrázok.

    Matica zámen 2×2 ukazuje, koľko pasažierov model zaradil správne
    a koľko nesprávne:
                            Predikované 0   Predikované 1
        Skutočnosť 0           TN              FP
        Skutočnosť 1           FN              TP

        TN (true negative)  – nespokojný a model povedal „nespokojný“ (správne)
        FP (false positive) – nespokojný, ale model povedal „spokojný“ (chyba)
        FN (false negative) – spokojný, ale model povedal „nespokojný“ (chyba)
        TP (true positive)  – spokojný a model povedal „spokojný“ (správne)

    Parametre:
        cm            – matica zámen z funkcie confusion_matrix()
        nazev_modelu  – názov modelu, ktorý sa zobrazí v nadpise grafu
        nazev_souboru – názov výsledného PNG súboru v priečinku „grafy/“
    """
    os.makedirs("grafy", exist_ok=True)

    # ravel() „rozbalí“ maticu 2×2 na jednorozmerné pole v poradí
    # [TN, FP, FN, TP], ktoré dá do štyroch premenných.
    tn, fp, fn, tp = cm.ravel()

    # Vlastné popisky políčok: skratka (TN/FP/FN/TP) a pod ňou počet.
    popisky = [[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=popisky,     # do políčok vypíše popisky
        fmt="",            # popisky sú text, preto nepoužívame číselný formát
        cmap="Blues",      # čím tmavšia modrá, tým viac pasažierov v políčku
        xticklabels=["Nespokojený (0)", "Spokojený (1)"],  # stĺpce = predikcia modelu
        yticklabels=["Nespokojený (0)", "Spokojený (1)"],  # riadky = skutočná trieda
    )
    plt.title(f"Matice záměn – {nazev_modelu}")
    plt.xlabel("Predikováno")
    plt.ylabel("Skutečnost")
    plt.tight_layout()
    plt.savefig(f"grafy/{nazev_souboru}", dpi=300)  # vysoké rozlíšenie pre poster
    plt.close()


# ============================================================
# 1. DECISION TREE (rozhodovací strom)
# ============================================================
# Natrénuje a vyhodnotí rozhodovaci strom, ktorý delí dáta podľa Giniho indexu aby v 
# každom uzle vybral takú otázku ktorá najlepšie rozdelí spokojných a nespokojných. 
# Listy stromu určujú výslednú triedu, vráti slovník s metrikami a časmi pre main.py
# Výhoda: model je ľahko interpretovateľný (dá sa nakresliť a prečítať).
# Nevýhoda: pri veľkej hĺbke má sklon k pretrénovaniu (overfitting).
def decision_tree(X_train, X_test, y_train, y_test):
    print("--- Decision Tree ---")

    # max_depth=12   – strom bude mať najviac 12 úrovní. Obmedzenie hĺbky
    #       bráni pretrénovaniu,
    # random_state=42 – pevné nastavenie náhodnosti, aby výsledky boli pri
    #       každom spustení rovnaké
    model = DecisionTreeClassifier(max_depth=12, random_state=42)

    # Trénovanie modelu (fit) a meranie jeho trvania.
    # time.time() vráti aktuálny čas v sekundách; rozdiel = dĺžka trénovania.
    start = time.time()
    model.fit(X_train, y_train)
    cas_fit = time.time() - start

    # Predikcia na testovacích dátach, ktoré model počas trénovania nevidel,
    # a meranie jej trvania.
    start = time.time()
    y_pred = model.predict(X_test)
    cas_predict = time.time() - start

    # Výpočet metrík (vynásobené 100, aby boli v percentách):
    #   Accuracy  – podiel všetkých správnych predikcií: (TP + TN) / všetci
    #   Precision – z tých, ktorých model označil za spokojných, koľkí naozaj
    #               spokojní sú: TP / (TP + FP)
    #   Recall    – zo skutočne spokojných pasažierov, koľkých model našiel:
    #               TP / (TP + FN)
    #   F1        – harmonický priemer Precision a Recall; je vysoké, iba ak sú
    #               vysoké obe hodnoty: 2 · P · R / (P + R)
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100

    # Matica zámen a jej rozbalenie na jednotlivé počty (TN, FP, FN, TP)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Výpis výsledkov do terminálu
    print(f"Accuracy: {acc:.2f} % | Precision: {prec:.2f} % | Recall: {rec:.2f} % | F1: {f1:.2f} %")
    print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
    print(f"Čas fit: {cas_fit:.2f} s | Čas predict: {cas_predict:.4f} s\n")

    # Uloženie matice zámen ako obrázka
    uloz_matici_zamen(cm, "Decision Tree", "cm_decision_tree.png")

    # Vykreslenie stromu. Celý strom má 12 úrovní a bol by nečitateľný,
    # preto kreslíme iba horné 3 úrovne (max_depth=3). Práve v nich sú
    # najdôležitejšie rozhodnutia, takže je to čitateľný náhľad.
    #   feature_names – názvy príznakov, aby sa v uzloch zobrazili ich mená
    #   class_names   – názvy tried pre 0 a 1
    #   filled=True   – uzly sa vyfarbia podľa prevládajúcej triedy
    #   rounded=True  – zaoblené rohy rámčekov
    plt.figure(figsize=(22, 10))
    plot_tree(
        model,
        max_depth=3,
        feature_names=list(X_train.columns),
        class_names=["Nespokojený", "Spokojený"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Rozhodovací strom (horní 3 úrovně)", fontsize=16)
    plt.tight_layout()
    plt.savefig("grafy/strom_decision_tree.png", dpi=300)
    plt.close()

    # Výsledky vrátime ako slovník; v main.py sa z výsledkov všetkých
    # modelov zostaví jedna tabuľka (každý slovník = jeden riadok).
    return {
        "Model": "Decision Tree",
        "Accuracy (%)": acc,
        "Precision (%)": prec,
        "Recall (%)": rec,
        "F1 (%)": f1,
        "Fit (s)": cas_fit,
        "Predict (s)": cas_predict,
    }


# ============================================================
# 2. RANDOM FOREST (náhodný les)
# ============================================================
# Natrénuje a vyhodnotí náhodný les – súbor 100 rozhodovacích stromov.
# Každý strom sa učí na inej náhodnej vzorke dát a v uzloch vyberá len z náhodnej
# časti príznakov. Výsledok určí hlasovanie všetkých stromov (väčšina vyhráva).                                  
# Vráti slovník s metrikami a časmi pre main.py.                                                                 
# Výhoda: odolnejší voči pretrénovaniu než jeden strom, ukáže dôležitosť príznakov.                              
# Nevýhoda: horšie sa interpretuje (100 stromov sa nedá nakresliť ako jeden).                                    
def random_forest(X_train, X_test, y_train, y_test):
    print("--- Random Forest ---")

    # max_depth=20    – strom v lese môže mať najviac 20 úrovní, môže byť hlbší                                  
    #       než samostatný strom, lebo hlasovanie chyby stromov vyrovná                                          
    # random_state=42 – rovnaké výsledky pri každom spustení                                                     
    # n_jobs=-1       – stromy sa trénujú paralelne na všetkých jadrách procesora                                
    model = RandomForestClassifier(max_depth=20, random_state=42, n_jobs=-1)

    # Trénovanie modelu a meranie času (rovnako ako pri Decision Tree)                                           
    start = time.time()
    model.fit(X_train, y_train)
    cas_fit = time.time() - start

    # Predikcia na testovacích dátach a meranie času
    start = time.time()
    y_pred = model.predict(X_test)
    cas_predict = time.time() - start

    # Metriky v percentách a matica zámen (vysvetlené pri Decision Tree)                                         
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"Accuracy: {acc:.2f} % | Precision: {prec:.2f} % | Recall: {rec:.2f} % | F1: {f1:.2f} %")
    print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
    print(f"Čas fit: {cas_fit:.2f} s | Čas predict: {cas_predict:.4f} s")

    # Uloženie matice zámen ako obrázka
    uloz_matici_zamen(cm, "Random Forest", "cm_random_forest.png")

    # Dôležitosť príznakov (feature importance) – o koľko príznak v priemere                                     
    # zlepšil rozdelenie dát (Giniho index) vo všetkých stromoch. Súčet všetkých je 1,                           
    # čím vyššia hodnota, tým viac príznak pomáha rozlíšiť spokojných a nespokojných.                            
    # pd.Series priradí každej hodnote názov stĺpca, ku ktorému patrí.                                           
    dulezitost = pd.Series(model.feature_importances_, index=X_train.columns)

    # Výpis 5 najdôležitejších príznakov do terminálu                                                            
    print("Top 5 příznaků:")
    print(dulezitost.nlargest(5).round(4), "\n")

    # Graf 10 najdôležitejších príznakov. nlargest(10) vyberie 10 najväčších hodnôt                              
    # a sort_values() ich zoradí tak, aby bol najdôležitejší príznak v grafe úplne hore.                         
    # barh = vodorovný stĺpcový graf                                                                             
    top10 = dulezitost.nlargest(10).sort_values()
    plt.figure(figsize=(9, 6))
    plt.barh(top10.index, top10.values, color="steelblue")
    plt.title("Top 10 nejdůležitějších příznaků (Random Forest)")
    plt.xlabel("Důležitost příznaku")
    plt.tight_layout()
    plt.savefig("grafy/dulezitost_random_forest.png", dpi=300)
    plt.close()

    # Slovník s výsledkami pre súhrnnú tabuľku v main.py
    return {
        "Model": "Random Forest",
        "Accuracy (%)": acc,
        "Precision (%)": prec,
        "Recall (%)": rec,
        "F1 (%)": f1,
        "Fit (s)": cas_fit,
        "Predict (s)": cas_predict,
    }


# ============================================================
# 3. SVM (RBF) – metóda podporných vektorov
# ============================================================
# Natrénuje a vyhodnotí SVM (Support Vector Machine), ktorý hľadá hranicu medzi                                  
# spokojnými a nespokojnými s čo najväčším odstupom od najbližších bodov                                         
# (podporných vektorov). RBF jadro umožní, aby hranica nebola len rovná, ale aj zakrivená.                       
# Vráti slovník s metrikami a časmi pre main.py.                                                                 
# Výhoda: zvládne aj zložité, nelineárne hranice medzi triedami.                                                 
# Nevýhoda: na ~100 tis. riadkoch sa trénuje oveľa dlhšie než stromy.                                            
def svm(X_train, X_test, y_train, y_test):
    print("--- SVM (RBF) ---")

    # SVM počíta vzdialenosti medzi bodmi, preto mu vadia rôzne veľké čísla –                                    
    # napr. Flight Distance (tisíce km) by prevážila hodnotenia 0–5.                                             
    # StandardScaler preto prepočíta každý príznak na priemer 0 a odchýlku 1.                                    
    # make_pipeline spojí škálovanie a SVM do jedného modelu – škálovanie sa naučí                               
    # IBA z X_train, aby sme sa vyhli úniku dát (data leakage).                                                  
    # Stromy škálovanie nepotrebujú, lebo porovnávajú vždy len jeden príznak s hranicou.                         
    # kernel="rbf"     – jadro pre zakrivenú (nelineárnu) hranicu                                                
    # cache_size=1000  – 1000 MB pamäte na medzivýsledky, zrýchli trénovanie                                     
    # random_state=42  – rovnaké výsledky pri každom spustení                                                    
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", cache_size=1000, random_state=42),
    )

    # Trénovanie modelu a meranie času – najdlhší krok celého projektu                                           
    start = time.time()
    model.fit(X_train, y_train)
    cas_fit = time.time() - start

    # Predikcia na testovacích dátach a meranie času. Aj tá je pri SVM pomalšia,                                 
    # lebo každý pasažier sa porovnáva so všetkými podpornými vektormi.                                          
    start = time.time()
    y_pred = model.predict(X_test)
    cas_predict = time.time() - start

    # Metriky v percentách a matica zámen (vysvetlené pri Decision Tree)                                         
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"Accuracy: {acc:.2f} % | Precision: {prec:.2f} % | Recall: {rec:.2f} % | F1: {f1:.2f} %")
    print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
    print(f"Čas fit: {cas_fit:.2f} s | Čas predict: {cas_predict:.4f} s\n")

    # Uloženie matice zámen ako obrázka
    uloz_matici_zamen(cm, "SVM (RBF)", "cm_svm.png")

    # Slovník s výsledkami pre súhrnnú tabuľku v main.py
    return {
        "Model": "SVM (RBF)",
        "Accuracy (%)": acc,
        "Precision (%)": prec,
        "Recall (%)": rec,
        "F1 (%)": f1,
        "Fit (s)": cas_fit,
        "Predict (s)": cas_predict,
    }

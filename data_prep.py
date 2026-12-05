"""
Príprava dát pre projekt „Spokojnosť pasažierov aeroliniek“.

Modul obsahuje jedinú funkciu priprav_data(), ktorá:
  1. načíta trénovaciu a testovaciu množinu z CSV súborov,
  2. vypíše základný prehľad dát (EDA – exploratívna analýza dát),
  3. doplní chýbajúce hodnoty,
  4. vykreslí korelačnú maticu a vyradí nadbytočný stĺpec,
  5. oddelí vstupné premenné (X) od cieľovej premennej (y),
  6. prevedie textové kategórie na čísla (one-hot encoding).

Výsledkom sú štyri objekty X_train, X_test, y_train, y_test pripravené
priamo na trénovanie modelov strojového učenia v module MethodsML.py.
"""

import os                        # práca so súborovým systémom (vytvorenie priečinka na grafy)
import pandas as pd              # práca s tabuľkovými dátami (DataFrame)
import matplotlib.pyplot as plt  # kreslenie grafov
import seaborn as sns            # nadstavba nad matplotlibom, tu ju používame na heatmapu


def priprav_data(train_path="data/train.csv", test_path="data/test.csv"):
    """
    Načíta a predspracuje dáta pre modely strojového učenia.

    Parametre:
        train_path – cesta k CSV súboru s trénovacími dátami
        test_path  – cesta k CSV súboru s testovacími dátami

    Návratové hodnoty:
        X_train – vstupné premenné trénovacej množiny (DataFrame, iba čísla)
        X_test  – vstupné premenné testovacej množiny (rovnaké stĺpce ako X_train)
        y_train – cieľová premenná trénovacej množiny (1 = spokojný, 0 = nie)
        y_test  – cieľová premenná testovacej množiny (1 = spokojný, 0 = nie)
    """
    # Vytvorenie priečinka na grafy; ak už existuje, nevznikne chyba
    os.makedirs("grafy", exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Načítanie dát a odstránenie technických stĺpcov
    # ------------------------------------------------------------------
    # Dataset z Kaggle je už rozdeleny na trenovacie a testovacie sady
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Odstránenie stĺpcov „Unnamed: 0“ (pôvodný index) a „id“ pretože neobsahujú
    # žiadnu informáciu o spokojnosti, model by sa z nich učil nezmysly
    train_df = train_df.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    test_df = test_df.drop(columns=["Unnamed: 0", "id"], errors="ignore")

    # ------------------------------------------------------------------
    # 2. Základný prehľad datasetu (EDA)                                
    # ------------------------------------------------------------------
    # shape[0] = počet riadkov (pasažierov), shape[1] = počet stĺpcov (premenných)
    print("=== PŘEHLED DATASETU ===")
    print(f"Train: {train_df.shape[0]} řádků, {train_df.shape[1]} sloupců")
    print(f"Test:  {test_df.shape[0]} řádků, {test_df.shape[1]} sloupců")

    #sum() vypise pocet duplicitnych riadkov pre trenovacie aj testovacie udaje
    print(f"Duplicity (train / test): {train_df.duplicated().sum()} / {test_df.duplicated().sum()}")

    # isnull().sum() spočíta chýbajúce hodnoty (NaN) v každom stĺpci.
    # Vypíšeme iba stĺpce, v ktorých niečo chýba
    print("\nChybějící hodnoty v train:")
    chybejici = train_df.isnull().sum()
    print(chybejici[chybejici > 0])

    # Rozloženie cieľovej premennej v percentách, na porovnanie vyváženosti dát
    print("\nRozložení cílové proměnné (satisfaction):")
    print((train_df["satisfaction"].value_counts(normalize=True) * 100).round(2))

    # ------------------------------------------------------------------
    # 3. Doplnenie chýbajúcich hodnôt
    # ------------------------------------------------------------------
    # Medián nahradí chýbajúce hodnoty meškaní
    # Medián počítame IBA z trénovacích dát, aby sme sa vyhli úniku dát (data leakage)
    median_zpozdeni = train_df["Arrival Delay in Minutes"].median()
    train_df["Arrival Delay in Minutes"] = train_df["Arrival Delay in Minutes"].fillna(median_zpozdeni)
    test_df["Arrival Delay in Minutes"] = test_df["Arrival Delay in Minutes"].fillna(median_zpozdeni)

    # ------------------------------------------------------------------
    # 4. Korelačná matica číselných stĺpcov
    # ------------------------------------------------------------------
    # Vyberieme iba číselné stĺpce
    ciselne = train_df.select_dtypes(include="number")

    # Pearsonov korelačný koeficient medzi každou dvojicou stĺpcov. 
    # 1 = silná priama závislosť, -1 = silná nepriama (opačná) závislosť,
    # 0 = žiadna lineárna závislosť
    korelace = ciselne.corr()

    # Meškanie odletu a meškanie príletu spolu korelujú takmer dokonale takže sa jedného môžeme zbaviť
    # .loc[riadok, stĺpec] vrati hodnotu tejto korelacie
    r = korelace.loc["Departure Delay in Minutes", "Arrival Delay in Minutes"]
    print(f"\nKorelace Departure vs. Arrival Delay: {r:.3f} -> vyřazuji Arrival Delay")

    # Vykreslenie korelačnej matice ako heatmapy (farebnej mriežky):
    #   cmap="coolwarm" – modrá = záporná korelácia, červená = kladná,
    #   center=0        – biela farba zodpovedá nulovej korelácii,
    #   annot=True      – do každého políčka vypíše číselnú hodnotu,
    #   fmt=".2f"       – hodnoty zaokrúhlené na 2 desatinné miesta,
    #   annot_kws       – menšie písmo, aby sa čísla do políčok zmestili.
    plt.figure(figsize=(14, 11))
    sns.heatmap(korelace, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
    plt.title("Korelační matice číselných příznaků")
    plt.tight_layout()                                     # aby sa popisky neprekrývali ani neorezali
    plt.savefig("grafy/korelacni_matice.png", dpi=300)     # dpi=300 = vysoké rozlíšenie vhodné na tlač postera
    plt.close()                                            # zatvorí obrázok, aby sa neukladal do pamäte

    # Odstranenie stlpca s arrival meskanim 
    train_df = train_df.drop(columns=["Arrival Delay in Minutes"])
    test_df = test_df.drop(columns=["Arrival Delay in Minutes"])

    # ------------------------------------------------------------------
    # 5. Oddelenie vstupov (X) a cieľovej premennej (y)
    # ------------------------------------------------------------------
    # Cieľová premenná „satisfaction“ má dve textové hodnoty:
    #  (1) = spokojny / (0) = nespokojny
    # astype vrati 1/0 z True/False porovnanie satisfaction
    y_train = (train_df["satisfaction"] == "satisfied").astype(int)
    y_test = (test_df["satisfaction"] == "satisfied").astype(int)

    # Vstupné premenné X sú všetky ostatné stĺpce okrem cieľovej premennej.
    X_train = train_df.drop(columns=["satisfaction"])
    X_test = test_df.drop(columns=["satisfaction"])

    # ------------------------------------------------------------------
    # 6. Zakódovanie textových kategórií (one-hot encoding)
    # ------------------------------------------------------------------
    # Modely strojového učenia vedia pracovať iba s číslami. Textové stĺpce
    # sa prevedu na 0/1 stĺpce.
    # drop_first=True – vynechá prvú kategóriu, lebo ju vieme odvodiť
    #    (ak sú ostatné stĺpce 0, ide o vynechanú kategóriu);
    #    tým sa zbavíme zbytočnej, úplne závislej premennej,
    #    Príklad: Class (Business / Eco / Eco Plus) -> stĺpce Class_Eco a Class_Eco Plus.ň
    #    Business nemá vlastný stĺpec: pasažier s nulami v oboch stĺpcoch je Business.ň
    #    Podobne Gender -> iba Gender_Male (0 = Female).ň
    # dtype=int – stĺpce budú mať hodnoty 0/1 namiesto True/False.
    X_train = pd.get_dummies(X_train, drop_first=True, dtype=int)
    X_test = pd.get_dummies(X_test, drop_first=True, dtype=int)

    # Zarovnanie stĺpcov testovacej množiny podľa trénovacej.
    # reindex zabezpečí rovnaké stĺpce v rovnakom poradí a do prazdnych da 0.
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    print(f"Data připravena: X_train {X_train.shape}, X_test {X_test.shape}\n")
    return X_train, X_test, y_train, y_test

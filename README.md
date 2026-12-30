# Analiza absencji pracowniczej – identyfikacja czynników i predykcja czasu nieobecności

- **Autor:** [Agnieszka Ludwiczak]
- **Kierunek / Studia:** [Data Science-Analiza baz danych od podstaw]
- **Opiekun:** [Natalia Piórkowska]
- **Wersja Pythona:** Python 3.11+ (zweryfikowano na Python 3.13.0)
- **Źródło danych:** *Absenteeism at work (Part I)*, UCI Machine Learning Repository (ID 445), licencja **CC BY 4.0** (`https://archive.ics.uci.edu/dataset/445/absenteeism-at-work`)
- **Publikacja źródłowa:** Martiniano, A., Ferreira, R. P., Sassi, R. J., & Affonso, C. (2012). *Application of a neuro fuzzy network in prediction of absenteeism at work*. In Information Systems and Technologies (CISTI), 7th Iberian Conference on (pp. 1–4). IEEE.

---

## Struktura projektu

- `src/config.py` – ścieżki, stałe (`RANDOM_STATE`), rozdział zmiennych liczbowych/kategorycznych/binarnych oraz słowniki etykiet (kody ICD-10, dni tygodnia, wykształcenie).
- `src/data_prep.py` – wczytanie danych, `clean_data()` (usunięcie 3 niekompletnych rekordów i współliniowych `Weight`/`Height`), `filter_absence_records()` (wyłączenie zdarzeń dyscyplinarnych i `0 h`, usunięcie redundantnego `Seasons`), podział grupowy po `ID` pracownika, odtwarzanie chronologicznego roku oraz `ColumnTransformer`.
- `01_eda.py` – eksploracyjna analiza danych (rozdzielone statystyki liczbowe i kategoryczne, analiza 44 rekordów `0 h` i 34 duplikatów, rozkład rekordów na pracownika, korelacje cech liczbowych, weryfikacja `Month of absence` vs `Seasons`, wykresy `wykres_01`–`wykres_04`).
- `02_modele.py` – strojenie hiperparametrów przez `GridSearchCV` + `GroupKFold` wyłącznie na zbiorach treningowych, główna ocena w powtarzanej walidacji grupowej (`20x GroupShuffleSplit`), uzupełniający podział `80/20` po `ID` (zapisywany do `outputs/podzial_danych.joblib`), walidacja czasowa (`2007–2009` → `2010`) oraz alternatywne zadanie klasyfikacji binarnej (`> 8 h` vs `<= 8 h`).
- `03_diagnostyka_i_istotnosc.py` – wczytanie zapisanego podziału z `02_modele.py`, diagnostyka reszt (wykres Q-Q wyłącznie dla modelu liniowego Ridge; wykres rzeczywiste vs przewidywane dla modelu boostingowego), analiza top 10 błędów, `permutation_importance` uśrednione na 5 foldach `GroupKFold` (wszyscy pracownicy) oraz współczynniki Ridge z liczbą obserwacji treningowych.
- `tests/test_pipeline.py` – testy automatyczne `pytest` (m.in. usuwanie 3 niekompletnych rekordów przez `clean_data()`, rozłączność `ID` między zbiorem treningowym a testowym, poprawność filtrowania i transformacji).
- `main.bat` / `main.sh` – skrypty uruchamiające kolejno wszystkie etapy pipeline'u (`01` → `02` → `03`).

---

## Odtworzenie wyników

> **Ważne:** wszystkie skrypty i testy **należy uruchamiać z katalogu głównego projektu** (np. `cd projekt_absencja`), ponieważ korzystają z importów pakietu `src` (`from src...`).

### 1. Przygotowanie środowiska (Python 3.11+)

Umieść plik `Absenteeism_at_work.csv` w katalogu `data/` (jest już dołączony w repozytorium).

**Windows (PowerShell / CMD):**
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS (bash / zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Uruchomienie całego potoku obliczeniowego

**Windows (automatycznie przez `main.bat`):**
```bat
main.bat
```
lub ręcznie z katalogu głównego:
```bat
python 01_eda.py
python 02_modele.py
python 03_diagnostyka_i_istotnosc.py
```

**Linux / macOS (automatycznie przez `main.sh`):**
```bash
bash main.sh
```
lub ręcznie z katalogu głównego:
```bash
python3 01_eda.py && python3 02_modele.py && python3 03_diagnostyka_i_istotnosc.py
```

### 3. Uruchomienie testów automatycznych (`pytest`)

Z katalogu głównego projektu:
```bash
pytest -v
```

---

## Kluczowe decyzje metodologiczne i uczciwa ocena wyników

### 1. Zakres danych i wyłączenie zdarzeń z czasem `0 h`
- **Surowy zbiór:** 740 wierszy, 36 unikalnych `ID` pracowników, brak wartości `NaN`.
- **Czyszczenie wstępne (`clean_data()`):** usunięcie 3 niekompletnych wierszy końcowych z `Month of absence == 0` (pozostaje **737 rekordów**, 34 `ID` – znikają `ID=4` i `ID=35`) oraz kolumn `Weight` i `Height` (deterministycznie współliniowych z `Body mass index`).
- **Rekordy z zerowym czasem nieobecności (łącznie 44 w surowym zbiorze):**
  - 3 ww. rekordy z `Month of absence == 0` (`Reason == 0`, `Disciplinary failure == 0`),
  - 40 rekordów z `Disciplinary failure == 1` (wszystkie mają `Reason == 0` oraz czas `0 h` – nie są to nieobecności, lecz zdarzenia dyscyplinarne),
  - 1 rekord anomalny (`ID=34`, `Month=1`, `Reason=27` Fizjoterapia, `Disciplinary failure == 0`, czas `0 h`).
- W modelowaniu czasu nieobecności (`filter_absence_records()`) wyłączono zdarzenia dyscyplinarne oraz rekord `0 h`, pozostawiając **696 rzeczywistych absencji o dodatnim czasie trwania** (33 unikalnych pracowników; `ID=8` występował wyłącznie jako zdarzenie dyscyplinarne i `Month=0`). Po odfiltrowaniu cecha `Disciplinary failure` jest stała (`0`), więc zostaje usunięta z macierzy cech.

### 2. Analiza duplikatów (34 powtarzające się wiersze)
W oczyszczonym zbiorze występują 34 nadmiarowe duplikaty wierszy (łącznie 60 wierszy w grupach duplikatów). Nie są to błędy eksportu – w zbiorze brak dokładnej daty dziennej lub numeru tygodnia, a zmienne `Work load Average/day` oraz `Hit target` przyjmują stałe wartości w obrębie całego miesiąca. Powtarzające się w kolejnych tygodniach tego samego miesiąca krótkie absencje (głównie fizjoterapia `27` oraz konsultacje lekarskie/stomatologiczne `23`, `28` tego samego pracownika w ten sam dzień tygodnia) dają identyczne rekordy. Duplikaty zachowano jako rzeczywiste, niezależne zdarzenia absencyjne.

### 3. Moment predykcji, ograniczenia czasowe i eliminacja `Seasons`
- **Moment wykonania predykcji:** model zakłada predykcję **w momencie rozpoczęcia / zgłoszenia nieobecności**, gdy znana jest już deklarowana przyczyna (`Reason for absence`), dzień tygodnia, miesiąc oraz miesięczne obciążenie pracą.
- **Okres danych i walidacja czasowa:** rekordy są ułożone chronologicznie od **lipca 2007 r. do lipca 2010 r.** (37 kolejnych miesięcy, potwierdzonych unikalnymi wartościami `Work load Average/day` w każdym bloku miesięcznym), ale zbiór nie zawiera jawnej kolumny roku (`Month of absence` łączy te same miesiące z różnych lat). Oprócz walidacji grupowej po `ID` w `02_modele.py` dodano **walidację czasową** (trening na latach 2007–2009: `n=533`, test na 2010 r.: `n=163`), sprawdzającą generalizację w czasie dla obecnej załogi.
- **Redundancja `Seasons` vs `Month of absence`:** tabela krzyżowa (`eda_miesiace_vs_seasons.csv`) pokazuje prawie deterministyczne mapowanie miesięcy na pory roku (dodatkowo w dokumentacji UCI etykiety pór roku są przesunięte względem półkuli południowej – Brazylii). Do modelowania pozostawiono wyłącznie bardziej szczegółową cechę `Month of absence`, usuwając `Seasons`.

### 4. Charakterystyka zmiennej celu, dobór metryk i wyniki modeli
- Zmienna celu `Absenteeism time in hours` (dla `n=696`) jest **dyskretna** (dominują `8 h`: 208 rekordów, `2 h`: 157, `3 h`: 112, `1 h`: 88, `4 h`: 60) i **silnie prawoskośna** (mediana `3,0 h`, średnia `7,36 h`, maksimum `120 h`, skośność `5,61`).
- **Powiązanie metryki z celem praktycznym:** z punktu widzenia operacyjnego planowania zastępstw na zmianach kluczowy jest **MAE** (typowy błąd w godzinach bez dominacji pojedynczych długich zwolnień chorobowych); **RMSE** silnie karze rzadkie skrajne błędy przy wielotygodniowych zwolnieniach, a **R²** mierzy część wariancji wyjaśnionej ponad stałą średnią.
- **Strojenie i walidacja bez wycieku:** wszystkie hiperparametry są dobierane przez `GridSearchCV` z `GroupKFold` wyłącznie wewnątrz zbiorów treningowych. Jako główny wynik raportowana jest **20-krotnie powtarzana walidacja grupowa (`GroupShuffleSplit`, `test_size=0,2`)** ze średnią i odchyleniem standardowym, natomiast pojedynczy podział `80/20` (tylko 7 pracowników w teście, od 1 do 113 rekordów na osobę) pełni rolę pomocniczą.

**Główne wyniki regresji (20x zagnieżdżona walidacja grupowa, `n=696`, średnia ± odch. std.):**

| Model | CV MAE [h] | CV RMSE [h] | CV R² | Wygrane z `Baseline_Mediana` | Test MAE [h] (uzupeł.) |
|---|---:|---:|---:|---:|---:|
| `Baseline_Srednia` | 5,912 ± 0,960 | 12,883 ± 3,432 | -0,024 ± 0,031 | 8/20 | 5,581 |
| `Baseline_Mediana` | 5,739 ± 1,354 | 13,595 ± 3,636 | -0,141 ± 0,075 | 0/20 | 5,297 |
| `Ridge_MSE` (L2) | 6,467 ± 1,509 | 12,511 ± 3,252 | 0,027 ± 0,108 | 5/20 | 6,389 |
| `Las_Losowy_MSE` (L2) | 6,535 ± 1,632 | 12,714 ± 3,620 | 0,005 ± 0,121 | 4/20 | 5,653 |
| `Tweedie` (`power=1.5`) | 5,923 ± 1,127 | 12,631 ± 3,357 | 0,015 ± 0,041 | 8/20 | 5,703 |
| `Drzewo_MAE` | 5,168 ± 1,239 | 13,064 ± 3,656 | -0,046 ± 0,057 | 15/20 | 4,653 |
| `Ridge_Log1p` | 4,720 ± 1,081 | 12,318 ± 3,607 | 0,075 ± 0,065 | **20/20** | 4,636 |
| `Las_Losowy_Log1p` | 4,590 ± 0,975 | 12,339 ± 3,514 | 0,068 ± 0,050 | **19/20** | 4,282 |
| `HistGB_MAE` | 4,457 ± 1,076 | 12,496 ± 3,547 | 0,045 ± 0,042 | **19/20** | 4,046 |
| `Quantile_Mediana` | **4,126 ± 1,056** | 12,350 ± 3,548 | 0,069 ± 0,041 | **20/20** | 4,158 |

**Uczciwe wnioski dotyczące predykcji:**
1. Modele minimalizujące klasyczny błąd kwadratowy (`Ridge_MSE`, `Las_Losowy_MSE`) są ciągnięte przez rzadkie długie nieobecności (40–120 h) i w metryce MAE przegrywają z prostą medianą bazową (`Baseline_Mediana`).
2. Modele dopasowane do skośnej, dyskretnej zmiennej celu (regresja kwantylowa L1 `Quantile_Mediana`, `HistGradientBoostingRegressor(loss="absolute_error")` oraz transformacja `log1p`) poprawiają MAE o ok. `1,0–1,6 h` względem mediany bazowej i wygrywają w 19–20 na 20 losowań (również w walidacji czasowej 2010: `Quantile_Mediana` MAE = `4,888 h` wobec `5,828 h` mediany).
3. Mimo wyraźnej poprawy MAE, **zdolność wyjaśniania całkowitej wariancji pozostaje bardzo niska (`CV R² ≈ 0,045–0,075`, `CV RMSE ≈ 12,3–12,5 h`)**. Na podstawie dostępnych cech nie da się precyzyjnie przewidzieć dokładnej liczby godzin długotrwałych zwolnień lekarskich (40–120 h).

### 5. Alternatywne ujęcie: klasyfikacja binarna (`> 8 h`, nieobecność wielodniowa)
W praktyce HR bardziej użyteczne od prognozy dokładnej liczby godzin jest rozróżnienie krótkiej absencji (`<= 8 h`, do 1 dnia roboczego) od nieobecności wielodniowej (`> 8 h`, stanowiącej `9,1%` przypadków, tj. `63/696` rekordów). W 20-krotnej walidacji grupowej klasyfikatory osiągają wyraźną separację powyżej poziomu losowego:
- `Dummy_Najczestsza`: `ROC-AUC = 0,500`, `PR-AUC = 0,100 ± 0,026`
- `Regresja_Logistyczna`: `ROC-AUC = 0,766 ± 0,080`, `PR-AUC = 0,326 ± 0,093`, `Balanced Accuracy = 0,692`
- `Las_Losowy_Klasyfikator`: `ROC-AUC = 0,770 ± 0,080`, `PR-AUC = 0,319 ± 0,077`, `Balanced Accuracy = 0,719`
- `HistGB_Klasyfikator`: `ROC-AUC = 0,765 ± 0,079`, `PR-AUC = 0,312 ± 0,081`, `Balanced Accuracy = 0,695`

### 6. Interpretacja cech, cechy osobowe i diagnostyka
- **Cechy osobowe vs zdarzeniowe:** cechy takie jak `Age`, `Body mass index`, `Service time`, `Transportation expense`, `Distance from Residence to Work`, `Son`, `Pet`, `Social smoker`, `Social drinker` i `Education` są stałe dla danego pracownika (poza pojedynczą zmianą profilu dla `ID=29` między 2007 a 2010 r.). Informacja o nich pochodzi zatem zaledwie z **33 osób** (26 w zbiorze treningowym), a nie z 696 niezależnych obserwacji.
- **Permutation importance w `5-fold GroupKFold` (wszystkie 33 ID):** po przeniesieniu obliczeń z 7 pracowników testowych na wszystkie foldy walidacyjne `Reason for absence` pozostaje jedynym silnym i stabilnym predyktorem (`+1,71 h` MAE dla `Quantile_Mediana`, `+1,15 h` dla `Ridge_Log1p`, `+1,25 h` dla `Las_Losowy_Log1p`, `+1,14 h` dla `HistGB_MAE`). Wpływ cech osobowych oscyluje wokół zera.
- **Współczynniki Ridge:** w `wspolczynniki_ridge.csv` podano liczbę obserwacji treningowych (`Liczba_obserwacji_train`) dla każdej kategorii. Współczynników **nie należy interpretować przyczynowo**, a dla rzadkich kodów przyczyn (np. `n=3`) są one niestabilne.
- **Diagnostyka reszt (`wykres_05_diagnostyka_reszt.png`):** wykres Q-Q przedstawiono wyłącznie dla modelu liniowego `Ridge_Log1p` (normalność reszt ma znaczenie przy wnioskowaniu statystycznym, a nie przy samej dokładności predykcji punktowej; w naszym przypadku jest wyraźnie naruszona przez prawoskośne wartości odstające). Dla modeli drzewiastych/boostingowych (`HistGB_MAE`) normalność reszt nie jest założeniem modelu.

from pathlib import Path

RANDOM_STATE = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Absenteeism_at_work.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TARGET_COL = "Absenteeism time in hours"
GROUP_COL = "ID"

CATEGORICAL_COLS = [
    "Reason for absence",
    "Month of absence",
    "Day of the week",
    "Seasons",
    "Education",
]

# Kolumny współliniowe z BMI (BMI = Weight / Height^2)
COLLINEAR_COLS = ["Weight", "Height"]

DAY_NAMES = {
    2: "Poniedziałek",
    3: "Wtorek",
    4: "Środa",
    5: "Czwartek",
    6: "Piątek",
}

# Etykiety z dokumentacji UCI (uwaga: dane pochodzą z Brazylii - półkula południowa)
SEASON_NAMES = {
    1: "Kod 1 (dokumentacja UCI: lato / w danych: VI-IX)",
    2: "Kod 2 (dokumentacja UCI: jesień / w danych: XII-III)",
    3: "Kod 3 (dokumentacja UCI: zima / w danych: III-VI)",
    4: "Kod 4 (dokumentacja UCI: wiosna / w danych: IX-XII)",
}

EDUCATION_NAMES = {
    1: "Szkoła średnia (1)",
    2: "Licencjat / inżynier (2)",
    3: "Studia podyplomowe (3)",
    4: "Magister / doktor (4)",
}

REASON_NAMES = {
    0: "Brak kodu / zdarzenie dyscyplinarne",
    1: "I: Choroby zakaźne i pasożytnicze",
    2: "II: Nowotwory",
    3: "III: Choroby krwi i układu krwiotwórczego",
    4: "IV: Zaburzenia endokrynologiczne i metaboliczne",
    5: "V: Zaburzenia psychiczne i zachowania",
    6: "VI: Choroby układu nerwowego",
    7: "VII: Choroby oka i przydatków oka",
    8: "VIII: Choroby ucha i wyrostka sutkowatego",
    9: "IX: Choroby układu krążenia",
    10: "X: Choroby układu oddechowego",
    11: "XI: Choroby układu trawiennego",
    12: "XII: Choroby skóry i tkanki podskórnej",
    13: "XIII: Choroby układu mięśniowo-szkieletowego",
    14: "XIV: Choroby układu moczowo-płciowego",
    15: "XV: Ciąża, poród i połóg",
    16: "XVI: Stany okresu okołoporodowego",
    17: "XVII: Wady rozwojowe wrodzone",
    18: "XVIII: Objawy i nieprawidłowe wyniki badań",
    19: "XIX: Urazy, zatrucia i skutki czynników zewn.",
    20: "XX: Zewnętrzne przyczyny zachorowań",
    21: "XXI: Czynniki wpływające na stan zdrowia",
    22: "Wizyty kontrolne (follow-up)",
    23: "Konsultacja lekarska",
    24: "Oddanie krwi",
    25: "Badania laboratoryjne",
    26: "Nieobecność nieusprawiedliwiona",
    27: "Fizjoterapia",
    28: "Konsultacja stomatologiczna",
}

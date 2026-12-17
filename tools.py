"""tools.py - our data and our helper functions.

load_data() reads the raw file from Open Food Facts and returns one clean table.
app.py and keras_part.ipynb both use it, so the cleaning is the SAME everywhere.
"""
import pandas as pd

# the 7 numbers from the nutrition table (all per 100 g)
NUTRIENTS = ["fat", "sat_fat", "carbs", "sugar", "protein", "fibre", "salt"]

# words on the package that say "light / fit / protein" (Polish and English)
LIGHT_WORDS = "light|lekk|zero|^fit| fit|protein|białk|low|keto|bez cukru|bez dodatku cukru| 0%"
# "^fit| fit" = "fit" at the START of the name or after a space (so "Wafitki" wafers are NOT counted as fit)


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame)."""
    # 1. read the raw file; the barcode is a text, not a number (it can start with 0)
    data = pd.read_csv("data/food_labels_raw.csv", dtype={"code": str})

    # 2. short, simple column names
    data = data.rename(columns={
        "energy-kcal_100g": "kcal",
        "fat_100g": "fat",
        "saturated-fat_100g": "sat_fat",
        "carbohydrates_100g": "carbs",
        "sugars_100g": "sugar",
        "proteins_100g": "protein",
        "fiber_100g": "fibre",
        "salt_100g": "salt",
        "nutriscore_grade": "nutriscore",
    })

    # 3. the same product twice (e.g. a skyr listed as a yogurt AND as a cheese) -> keep the first one
    data = data.drop_duplicates(subset="code")

    # 4. products without a name -> "(no name)", so we can still show them in a table
    data["product_name"] = data["product_name"].fillna("(no name)")

    # 5. fibre is NOT required on EU labels, so a missing fibre value usually means "not written" -> 0
    data["fibre"] = data["fibre"].fillna(0)

    # 6. a product without kcal or one of the other numbers can't be used -> remove it
    data = data.dropna(subset=["kcal"] + NUTRIENTS)

    # 7. impossible values (typing mistakes in the database) -> remove them
    data = data[data["fat"] + data["carbs"] + data["protein"] <= 100]   # more than 100 g in 100 g? impossible
    data = data[data["sugar"] <= data["carbs"]]                          # sugar is a part of the carbohydrates
    data = data[data["sat_fat"] <= data["fat"]]                          # saturated fat is a part of the fat

    # 8. new column: does the NAME say light / fit / protein / zero...?  1 = yes, 0 = no
    data["light"] = data["product_name"].str.lower().str.contains(LIGHT_WORDS).astype(int)

    # 9. new column for model 2: Nutri-Score A/B = 1 (good), D/E = 0 (bad), C or unknown = missing (NaN)
    data["nutri_good"] = data["nutriscore"].map({"a": 1, "b": 1, "d": 0, "e": 0})

    data = data.reset_index(drop=True)                                   # index 0, 1, 2, ...
    return data


def compare_light(data, category):
    """kcal of "light" and normal products in ONE category -> two lists of numbers (for the t-test and the chart)."""
    one_category = data[data["category"] == category]
    light = one_category[one_category["light"] == 1]["kcal"]
    normal = one_category[one_category["light"] == 0]["kcal"]
    return light, normal

# Food labels – is "light" really light? 🥗

Final project · Introduction to Python and Machine Learning · Topic 13

**Website:** https://alk-final-food-labels-nvtcwdo9rtxbz7heg6iwaj.streamlit.app/
**Team (first names only):** EGE , DORUKAN , ARDA

## A. Our question and our hypothesis

**Question:** what makes food high in calories, and do "light / fit / protein / zero" products really have fewer
calories than normal products **in the same category**?

**Hypothesis (written on 19.12.2026, before the analysis):**
1. "Light" products have fewer kcal than normal products of the same kind, but the difference is not the same in every category.
2. Fat is the main reason for high kcal: a linear regression should find about 9 kcal per gram of fat and about 4 kcal per gram of carbohydrates and protein.
3. The nutrition table alone (fat, sugar, salt...) is enough to guess whether a product has Nutri-Score A/B or D/E.

## B. Our data

- **Source:** [Open Food Facts](https://world.openfoodfacts.org), a free, open database of food labels filled in by volunteers.
- **What:** products **sold in Poland**, 7 categories: yogurts, cheeses, biscuits, mayonnaises, sodas, breakfast cereals, crisps.
  We took the **60 most scanned products** in each category (Open Food Facts sorts by popularity), so we have **420 rows** in `data/food_labels_raw.csv`.
- **How we downloaded it:** for each category we opened this address in the browser (change `yogurts` to the other categories)
  and saved the product name, the Nutri-Score and the nutrition table per 100 g:
  `https://world.openfoodfacts.org/api/v2/search?countries_tags_en=poland&categories_tags_en=yogurts&fields=code,product_name,nutriscore_grade,nutriments&page_size=100`
  The numbers were rounded to 2 decimals.
- **Columns:** category, code (barcode), product_name, nutriscore_grade, energy-kcal_100g, fat_100g,
  saturated-fat_100g, carbohydrates_100g, sugars_100g, proteins_100g, fiber_100g, salt_100g.
- **How we chose the products (important!):** only popular products from 7 categories, not all food in a shop.
  The topic suggests copying labels from an online shop; we used Open Food Facts because it has the same nutrition
  tables for many more products, plus the Nutri-Score. Open Food Facts has **no prices**, so we have no price column.

## C. Cleaning (`load_data()` in `tools.py`)

1. The barcode is read as text (barcodes can start with 0).
2. Short column names (`kcal`, `fat`, `sat_fat`, `carbs`, `sugar`, `protein`, `fibre`, `salt`).
3. The same product in two categories (e.g. a skyr listed under yogurts **and** cheeses) → kept once.
4. Missing product name → "(no name)".
5. Missing fibre → 0, because fibre is **not required** on EU nutrition labels.
6. Rows with any other missing number → removed.
7. Impossible rows → removed: fat + carbohydrates + protein > 100 g per 100 g, sugar > carbohydrates, saturated fat > fat.
8. New column `light` = 1 if the name contains light, lekki/lekka, zero, fit, protein, białko, low, keto, bez cukru, bez dodatku cukru or " 0%".
9. New column `nutri_good` = 1 for Nutri-Score A/B, 0 for D/E, missing for C and unknown (used only in model 2).

After cleaning: TODO rows (the website shows the number).

## Files

| File | What it is |
|---|---|
| `app.py` | our website (6 sections = our presentation) |
| `tools.py` | `load_data()` (cleaning) and `compare_light()` |
| `keras_part.ipynb` | part I: our Keras network (runs on our computer / Colab, not on the website) |
| `data/food_labels_raw.csv` | the raw data from Open Food Facts |
| `results/` | made by `keras_part.ipynb`: learning curve, scores, the saved network |
| `requirements.txt` | the packages for Streamlit Cloud (no tensorflow!) |

Run locally: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Who did what

- TODO (EGE): data download and cleaning (`tools.py`)
- TODO (ARDA): charts and statistical tests (sections 2–3)
- TODO (DORUKAN): models, Keras notebook, "try it yourself" (sections 4–5)

## H. Is our result real?

See section 6 of the website: limitations, what surprised us, what the AI got wrong.

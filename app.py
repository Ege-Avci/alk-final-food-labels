"""app.py - our final project website: Food labels - is "light" really light?

Run it on your computer with:   streamlit run app.py
The six sections are the six parts of our 10-minute presentation - present from top to bottom.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import NUTRIENTS, compare_light, load_data

st.set_page_config(page_title="Is light really light?", page_icon="🥗")


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # model 1: train ONCE (classes 9+10)
def train_kcal_model(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data[KCAL_FEATURES], data["kcal"], test_size=0.25, random_state=0)
    model = LinearRegression().fit(X_train, y_train)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)     # "always guess the mean kcal"
    return model, baseline, X_test, y_test


@st.cache_resource                      # model 2: train ONCE
def train_nutri_model(data):
    rated = data.dropna(subset=["nutri_good"])                            # only products with Nutri-Score A, B, D or E
    X_train, X_test, y_train, y_test = train_test_split(
        rated[NUTRIENTS], rated["nutri_good"], test_size=0.25, random_state=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
    baseline = DummyClassifier().fit(X_train, y_train)                   # "always guess the most frequent class"
    return model, baseline, X_test, y_test


data = get_data()
KCAL_FEATURES = ["fat", "carbs", "protein"]          # model 1: kcal = a·fat + b·carbs + c·protein
CATEGORIES = sorted(data["category"].unique())

st.title("🥗 Food labels: is \"light\" really light?")
st.caption("Final project · Introduction to Python and ML · Team: Ege Arda Doruk")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** what makes food high in calories, and do "light / fit / protein / zero" products really have
fewer calories than normal products **in the same category**?

**What we expected (our hypothesis, written in the README on 15.12.2026 date):**
- "light" products have fewer kcal than normal products of the same kind - but not in every category;
- fat is the main reason for high kcal (1 g of fat ≈ 9 kcal, 1 g of carbohydrates or protein ≈ 4 kcal).
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown("""
**Source:** [Open Food Facts](https://world.openfoodfacts.org) - a free database of food labels.
We took products **sold in Poland** from 7 categories (60 per category, the most scanned ones):
yogurts, cheeses, biscuits, mayonnaises, sodas, breakfast cereals, crisps.
All numbers are **per 100 g** (or 100 ml), exactly as on the nutrition table of the package.

**What we cleaned (see `load_data()` in tools.py):**
- the same product in two categories → kept once;
- products with missing values → removed (missing fibre → 0, because fibre is not required on EU labels);
- impossible rows → removed: fat + carbohydrates + protein > 100 g, sugar > carbohydrates, saturated fat > fat;
- new column `light` = 1 if the name says light / lekki / zero / fit / protein / białko / keto / bez cukru...
""")
raw_rows = len(pd.read_csv("data/food_labels_raw.csv"))
col1, col2, col3 = st.columns(3)
col1.metric("Rows in the raw file", raw_rows)
col2.metric("Rows after cleaning", len(data))
col3.metric('"Light" products', int(data["light"].sum()))
st.dataframe(data.head(10))
st.write("Number of products per category (light = 1):")
st.dataframe(pd.crosstab(data["category"], data["light"]))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.dataframe(data[["kcal"] + NUTRIENTS].describe().round(1))     # mean, std, median (50%)...

# chart 1: kcal by category
mean_kcal = data.groupby("category")["kcal"].mean().sort_values()
fig, ax = plt.subplots()
ax.barh(mean_kcal.index, mean_kcal.values)
ax.set_xlabel("average kcal per 100 g")
ax.set_ylabel("category")
ax.set_title("Average kcal by category")
st.pyplot(fig)

# chart 2: sugar vs fat
fig, ax = plt.subplots()
for category in CATEGORIES:
    one = data[data["category"] == category]
    ax.scatter(one["fat"], one["sugar"], label=category, alpha=0.6)
ax.set_xlabel("fat [g per 100 g]")
ax.set_ylabel("sugar [g per 100 g]")
ax.set_title("Sugar vs fat")
ax.legend(fontsize=8)
st.pyplot(fig)

# chart 3 (changes with the widget): light vs normal in ONE category
category = st.selectbox("Choose a category", CATEGORIES, index=CATEGORIES.index("cheeses"))
light, normal = compare_light(data, category)
fig, ax = plt.subplots()
ax.boxplot([normal, light])
ax.set_xticks([1, 2], [f"normal ({len(normal)})", f"light ({len(light)})"])
ax.set_ylabel("kcal per 100 g")
ax.set_title(f"{category}: light vs normal products")
st.pyplot(fig)

# test 1: t-test, light vs normal in the chosen category
st.subheader("Test 1: t-test - light vs normal (in the chosen category)")
if len(light) >= 2:
    result = stats.ttest_ind(light, normal, equal_var=False)
    st.markdown(f"""
H₀: "light" and normal **{category}** have the same mean kcal.
Mean kcal: light **{light.mean():.0f}**, normal **{normal.mean():.0f}**. p-value = **{result.pvalue:.3f}**.
""")
    if result.pvalue < 0.05:
        st.success(f"p < 0.05: in {category}, the difference is real - \"light\" really has fewer kcal.")
    else:
        st.warning(f"p ≥ 0.05: in {category}, we can't say that \"light\" products have fewer kcal.")
else:
    st.info(f"Only {len(light)} light product(s) in {category} - too few for a t-test.")

# test 2: ANOVA, kcal in different categories
groups = [data[data["category"] == c]["kcal"] for c in CATEGORIES]      # one list of kcal per category
anova = stats.f_oneway(*groups)                                        # * = give every list as a separate argument
st.subheader("Test 2: ANOVA - kcal in different categories")
st.markdown(f"""
H₀: all 7 categories have the same mean kcal. p-value = **{anova.pvalue:.2g}**.
In plain words: the category matters a lot - a mayonnaise and a soda are simply different foods.
""")

# test 3: correlation, fat vs kcal and sugar vs kcal
fat_corr = stats.pearsonr(data["fat"], data["kcal"])
sugar_corr = stats.pearsonr(data["sugar"], data["kcal"])
st.subheader("Test 3: correlation - what goes together with kcal?")
st.markdown(f"""
H₀: no correlation. Fat vs kcal: r = **{fat_corr.statistic:.2f}** (p = {fat_corr.pvalue:.2g}).
Sugar vs kcal: r = **{sugar_corr.statistic:.2f}** (p = {sugar_corr.pvalue:.2g}).
In plain words: fat goes together with kcal much more strongly than sugar.
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our models")

st.subheader("Model 1: linear regression - kcal from fat, carbohydrates and protein")
kcal_model, kcal_baseline, X_test, y_test = train_kcal_model(data)
col1, col2 = st.columns(2)
col1.metric("Our model: average error (MAE)", f"{mean_absolute_error(y_test, kcal_model.predict(X_test)):.0f} kcal")
col2.metric("Baseline: always the mean", f"{mean_absolute_error(y_test, kcal_baseline.predict(X_test)):.0f} kcal")
coefficients = pd.DataFrame({
    "nutrient (1 g)": KCAL_FEATURES,
    "our model found [kcal]": kcal_model.coef_.round(2),
    "nutrition science says [kcal]": [9, 4, 4],
})
st.dataframe(coefficients)
st.markdown(f"""
Intercept: {kcal_model.intercept_:.1f} kcal. **Our model finds ≈ 9 / 4 / 4** - the same numbers as nutrition science.
So the kcal on a label are (almost) just *9·fat + 4·carbohydrates + 4·protein*.
The small differences come from fibre (≈ 2 kcal/g), sugar alcohols, rounding on labels and typing mistakes in the database.
""")

st.subheader("Model 2: logistic regression - Nutri-Score A/B (good) or D/E (bad)?")
nutri_model, nutri_baseline, Xc_test, yc_test = train_nutri_model(data)
col1, col2 = st.columns(2)
col1.metric("Our model: accuracy", f"{nutri_model.score(Xc_test, yc_test):.1%}")
col2.metric("Baseline: always the most frequent class", f"{nutri_baseline.score(Xc_test, yc_test):.1%}")
st.write("Confusion matrix (rows = real class, columns = predicted; 0 = D/E, 1 = A/B):")
st.dataframe(pd.DataFrame(confusion_matrix(yc_test, nutri_model.predict(Xc_test)),
                          index=["real D/E", "real A/B"], columns=["predicted D/E", "predicted A/B"]))
st.markdown("""
Inputs: the 7 numbers of the nutrition table. We scale them first (StandardScaler), because salt is ~1 g and
carbohydrates ~60 g. Accuracy = the share of products the model puts in the right group.
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.2f}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown("**Yes, the network won:** about 96% accuracy vs 90% for the logistic regression. **No overfitting:** the validation loss keeps going down together with the training loss and never goes back up.")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
st.write("Copy the nutrition table (per 100 g) from any package:")
col1, col2 = st.columns(2)
values = {}
values["fat"] = col1.slider("Fat [g]", 0.0, 100.0, 10.0, 0.5)
values["sat_fat"] = col1.slider("of which saturated fat [g]", 0.0, 100.0, 3.0, 0.5)
values["carbs"] = col1.slider("Carbohydrates [g]", 0.0, 100.0, 50.0, 0.5)
values["sugar"] = col1.slider("of which sugar [g]", 0.0, 100.0, 10.0, 0.5)
values["protein"] = col2.slider("Protein [g]", 0.0, 100.0, 8.0, 0.5)
values["fibre"] = col2.slider("Fibre [g]", 0.0, 50.0, 3.0, 0.5)
values["salt"] = col2.slider("Salt [g]", 0.0, 10.0, 0.5, 0.1)

if values["fat"] + values["carbs"] + values["protein"] > 100:
    st.error("Fat + carbohydrates + protein is more than 100 g per 100 g - that is impossible!")
elif values["sugar"] > values["carbs"] or values["sat_fat"] > values["fat"]:
    st.error("Sugar is a part of the carbohydrates, and saturated fat is a part of the fat - check your numbers.")
else:
    product = pd.DataFrame([values])                              # ONE product = a table with ONE row...
    kcal = kcal_model.predict(product[KCAL_FEATURES])[0]          # ...with the SAME columns as in training
    p_good = nutri_model.predict_proba(product[NUTRIENTS])[0, 1]  # column 1 = probability of class 1 (A/B)
    col1, col2 = st.columns(2)
    col1.metric("Expected kcal per 100 g", f"{kcal:.0f}")
    col2.metric("Probability of Nutri-Score A/B", f"{p_good:.0%}")
    st.write("Prediction:", "**good (A/B)** 👍" if p_good >= 0.5 else "**bad (D/E)** 👎")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** Open Food Facts is filled in by volunteers, so some numbers are typed wrong
  (we removed the impossible ones, but not all mistakes can be found). We took the 60 most scanned products per
  category - popular products, not *all* food. Only 7 categories, and in some (crisps, cereals) very few "light" products.
  We decided "light" from the product name only - a word on the front of the package that is not in the name is missed.
  No prices (Open Food Facts doesn't have them).
- **Limitations of our model:** model 1 only shows what nutrition science already knows. Model 2 learns the
  Nutri-Score formula without knowing the % of fruit/vegetables, and the formula for drinks is different.
- **What surprised us:** biscuits labelled "bez dodatku cukru" (no added sugar) still have about 512 kcal per 100 g, and "light" mayonnaise still has about 400 kcal, so "light" or "no sugar" doesn't mean low-calorie.
- **What the AI got wrong (and how we noticed):** the AI told us sugar would be the main reason for high kcal in "light" products. Our correlation test showed the opposite: fat goes together with kcal much more strongly than sugar (Test 3). We only noticed because we checked the claim against our own data.
- **With more time we would:** collect more products (especially more "light" ones), compare the same product in its light and normal version side by side, and try other models such as a random forest.
""")

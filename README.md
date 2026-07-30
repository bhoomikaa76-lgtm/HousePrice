# 🏠 House Price / Rent Predictor

A complete, runnable machine-learning project that predicts a property's
price (or rent) from features like area, bedrooms, location, age, etc.
Built with **pandas** + **scikit-learn**, with an optional **Streamlit**
web UI.

---

## 1. What this project does

Given details about a property — square footage, number of bedrooms/
bathrooms, location, age, floor, distance to city center, parking,
furnishing status — it predicts a price using a regression model trained
on historical listings.

**Real-world use:** before buying or renting, plug in a listing's
features and compare the model's estimate to the asking price. If the
asking price is way above the estimate, that's a signal to negotiate or
look further.

---

## 2. Project structure

```
house-price-predictor/
├── data/
│   ├── generate_data.py     # creates a synthetic housing.csv (swap for real data)
│   └── housing.csv          # the dataset (created after step 1 below)
├── src/
│   ├── preprocess.py        # cleaning: missing values, outliers, duplicates, text fixes
│   ├── train.py              # trains & compares 4 models, saves the best one
│   └── predict.py            # command-line prediction tool
├── models/
│   └── best_model.joblib    # saved trained model (created after training)
├── app.py                    # Streamlit web app (interactive UI)
├── requirements.txt
└── README.md
```

---

## 3. The dataset

This project ships **without** a real dataset, so `generate_data.py`
creates a realistic **synthetic** one (3,000 properties) with a genuine
price relationship plus noise, missing values, duplicate rows, and a
few outliers — so the cleaning step has real work to do, just like a
messy real-world CSV.

**Columns:**

| Column | Meaning |
|---|---|
| `location` | Neighborhood/area name |
| `area_sqft` | Size in square feet |
| `bedrooms`, `bathrooms` | Room counts |
| `age_years` | Age of the property |
| `floor`, `total_floors` | Floor number and building height |
| `distance_to_center_km` | Distance to city center |
| `parking_spaces` | Number of parking spots |
| `furnishing` | Unfurnished / Semi-Furnished / Fully-Furnished |
| `has_garden` | 0 or 1 |
| `price` | Target variable — what we predict |

**Using your own real data instead:** replace `data/housing.csv` with
your own CSV (e.g. downloaded from Kaggle, Zillow, 99acres, your local
property portal). If your column names differ, edit the `NUMERIC_COLS`
/ `CATEGORICAL_COLS` / `TARGET_COL` lists at the top of
`src/preprocess.py` to match. Everything else (training, prediction,
the app) works unchanged as long as those lists are correct.

---

## 4. How the pipeline works (the ML concepts)

1. **Cleaning (`preprocess.py`)**
   - Standardizes text (trims whitespace, fixes casing like `"downtown"` → `"Downtown"`)
   - Drops duplicate rows
   - Removes outliers using the IQR (interquartile range) rule
   - Fills missing numeric values with the **median** (robust to skew), and missing categorical values with the **mode** (most common category)

2. **Feature encoding (`train.py`, via a scikit-learn `ColumnTransformer`)**
   - Numeric columns → scaled with `StandardScaler` (mean 0, std 1) so no single feature dominates just because of its units
   - Categorical columns (`location`, `furnishing`) → converted to numbers with `OneHotEncoder` (one binary column per category)

3. **Model training & comparison (`train.py`)**
   Four models are trained on 80% of the data and evaluated on the
   held-out 20%:
   - Linear Regression (simple baseline)
   - Ridge Regression (linear + regularization)
   - Random Forest (ensemble of decision trees)
   - Gradient Boosting (sequential ensemble, usually strongest here)

   Each is scored with:
   - **MAE** (Mean Absolute Error) — average $ error, easy to interpret
   - **RMSE** (Root Mean Squared Error) — penalizes big misses more
   - **R²** — how much of the price variation the model explains (1.0 = perfect)

   The model with the best R² is automatically saved to
   `models/best_model.joblib`. On the synthetic dataset, Gradient
   Boosting typically wins with **R² ≈ 0.97**.

4. **Prediction (`predict.py` / `app.py`)**
   Loads the saved pipeline (preprocessing + model bundled together) and
   predicts a price for a new property in one call — no manual encoding
   needed at prediction time.

---

## 5. How to run it

### Step 0 — install dependencies
```bash
cd house-price-predictor
pip install -r requirements.txt
```
(Streamlit is only needed if you want the web app; skip it if you only
want the command line.)

### Step 1 — generate the dataset
```bash
python data/generate_data.py
```
This creates `data/housing.csv`. (Skip this and drop your own CSV in
`data/housing.csv` instead if you have real data — see section 3.)

### Step 2 — train the model
```bash
python src/train.py
```
This prints cleaning steps, then a comparison table like:
```
  Linear Regression       MAE:     32,578   RMSE:     42,562   R2: 0.8992
  Random Forest           MAE:     17,314   RMSE:     24,674   R2: 0.9661
  Gradient Boosting       MAE:     16,581   RMSE:     23,515   R2: 0.9692

Best model: Gradient Boosting (R2 = 0.9692)
Saved best model to models/best_model.joblib
```

### Step 3 — predict a price

**Option A — command line, one property at a time:**
```bash
python src/predict.py --location "Downtown" --area_sqft 1500 --bedrooms 3 \
    --bathrooms 2 --age_years 5 --floor 4 --total_floors 12 \
    --distance_to_center_km 3.5 --parking_spaces 1 \
    --furnishing "Semi-Furnished" --has_garden 0
```
Or run with no flags for an interactive prompt:
```bash
python src/predict.py
```

**Option B — web app (recommended for exploring):**
```bash
streamlit run app.py
```
Open the printed URL (usually `http://localhost:8501`), fill in the
form on the left, and click **Predict price**.

---

## 6. Extending this project

- **Try more features**: crime rate, school ratings, walkability score, year built vs. renovated
- **Try more models**: XGBoost/LightGBM often beat Gradient Boosting on tabular data
- **Hyperparameter tuning**: use `GridSearchCV` or `RandomizedSearchCV` in `train.py` to squeeze out more accuracy
- **Feature engineering**: `price_per_sqft`, `bedroom_to_bathroom_ratio`, `floor / total_floors` (relative position in building)
- **Cross-validation**: swap the single train/test split for `KFold` cross-validation for a more reliable performance estimate
- **Deploy**: `streamlit run app.py` works locally; for public hosting, Streamlit Community Cloud or a small Flask/FastAPI + Docker setup both work well

---

## 7. Notes

- The bundled dataset is **synthetic** — realistic in shape and relationships, but not real listings. Retrain on real data before trusting predictions for actual buying/renting decisions.
- The saved model is a full scikit-learn `Pipeline` (preprocessing + model), so `predict.py` and `app.py` never have to duplicate encoding logic — one `.predict()` call does everything.

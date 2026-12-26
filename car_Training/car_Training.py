# ============================================================
# CAR PRICE PREDICTION - FINAL VERSION (NO DATA LEAKAGE)
#
# What is new compared with the previous version:
#   - Fixed: cleaning is now applied to `car` (not to the last CSV file)
#   - Fixed: log1p is used for training and expm1 for the inverse
#   - New engineered features (age, mileage_per_year, ...)
#   - Many plots + correlation heatmaps (every plot uses plt.show())
#   - Section 15: Embedding (active) / One-Hot (commented) switch
#   - Neural network + 8 classical models (+ XGBoost / LightGBM if installed)
#   - Model comparison, error analysis, feature importance, embeddings plot
#
# Requirements: pip install seaborn   (xgboost / lightgbm optional)
# ============================================================
#
# Changes in this final version:
#   A) price_cat (10 price groups) is created BEFORE the split and used
#      only for a STRATIFIED split, then dropped (never a feature)
#   B) The best model is chosen by VALIDATION results, not test results.
#      The test set is used once, only to report the chosen model
#   C) Encoding option is a single switch ENCODING_MODE (section 15):
#      the old Option B ran silently even when Embedding was selected
#
# New pipeline order (to prevent data leakage):
#   1) Load -> row-level cleaning only (rules that learn nothing
#      from the data: duplicates, impossible values, invalid price)
#   2) TRAIN / VALIDATION / TEST split   <-- immediately after cleaning
#   3) Feature engineering (fixed formulas) applied to each part
#   4) EDA and correlations on the TRAINING part only
#   5) Anything that is fitted (empty/constant columns, imputer,
#      scaler, encoders, embeddings) is fitted on TRAIN only
#      and then only applied to validation / test
# ============================================================

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import glob
import copy
import time
import random

import numpy as np
import pandas as pd
import matplotlib

# Use a non-GUI backend to avoid Tkinter thread errors
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# مكتبات اختيارية: إذا لم تكن مثبتة يتم تخطي النموذج تلقائياً
# pip install xgboost lightgbm
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

sns.set_theme(style="whitegrid")


# ============================================================
# 2. RANDOM SEED AND DEVICE
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ============================================================
# 3. LOCATE AND LOAD DATASET
# ============================================================

path = r"C:\car_project\car"

if not os.path.isdir(path):
    raise FileNotFoundError(
        f"Directory not found: {path}"
    )


# ------------------------------------------------------------
# PLOT AND OUTPUT SETTINGS
# ------------------------------------------------------------

SHOW_PLOTS = False   # False = حفظ الرسومات فقط بدون فتح نوافذ
SAVE_PLOTS = False   # True = حفظ كل رسم كصورة PNG، False = لا تحفظ
# حفظ كل رسم كصورة PNG

# مجلد منفصل للمخرجات حتى لا تُقرأ ملفات النتائج كأنها بيانات
# عند إعادة تشغيل الكود (كانت تُحفظ سابقاً داخل مجلد البيانات)

OUTPUT_DIR = os.path.join(path, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(PLOTS_DIR, exist_ok=True)

plot_counter = 0


def show_plot(name, tight=True):
    # دالة موحدة: تحفظ الرسم ثم تعرضه باستخدام plt.show()

    global plot_counter

    plot_counter += 1

    if tight:
        plt.tight_layout()

    if SAVE_PLOTS:
        plt.savefig(
            os.path.join(PLOTS_DIR, f"{plot_counter:02d}_{name}.png"),
            dpi=120,
            bbox_inches="tight"
        )

    if SHOW_PLOTS:
        plt.show()

    plt.close("all")



# ------------------------------------------------------------
# LOAD ALL BRAND FILES
# ------------------------------------------------------------

# ملفات لا نريد تحميلها:
# cclass و focus  = نسخ جزئية مكررة من ملفي merc و ford
# unclean ...     = نسخ غير منظفة وأعمدتها مختلفة

SKIP_FILES = {
    "cclass",
    "focus",
    "unclean cclass",
    "unclean focus"
}

BRAND_NAMES = {
    "merc": "mercedes",
    "hyundi": "hyundai",
    "vw": "volkswagen"
}

files = glob.glob(
    os.path.join(path, "*.csv")
)

if not files:
    raise FileNotFoundError(
        f"No CSV files found in: {path}"
    )

dataframes = []

for file in files:

    file_name = os.path.splitext(
        os.path.basename(file)
    )[0]

    if file_name.lower() in SKIP_FILES:

        print("Skipping:", file_name)

        continue

    print("Reading:", file_name)

    df = pd.read_csv(file)

    df.columns = [col.strip() for col in df.columns]

    # ملف hyundai يسمي العمود tax(£) بدل tax

    df.columns = [
        "tax" if col.lower().startswith("tax") else col
        for col in df.columns
    ]
    # اسم الماركة يؤخذ من اسم الملف

    df["brand"] = BRAND_NAMES.get(
        file_name.lower(),
        file_name.lower()
    )

    dataframes.append(df)

car = pd.concat(
    dataframes,
    ignore_index=True,
    sort=False
)

# إزالة المسافات الزائدة من النصوص (مثل " 3 Series")

for col in car.columns:

    if car[col].dtype == object or pd.api.types.is_string_dtype(car[col]):

        car[col] = car[col].str.strip()

print("\nDataset Shape:")
print(car.shape)

print("\nDataset Info:")
car.info()

print("\nFirst 5 Rows:")
print(car.head())

print("\nRows per brand:")
print(car["brand"].value_counts())


# ============================================================
# 4. BASIC CLEANING
# ============================================================

REQUIRED_COLUMNS = [
    "model", "year", "price", "transmission", "mileage",
    "fuelType", "tax", "mpg", "engineSize", "brand"
]

missing_required = [
    col for col in REQUIRED_COLUMNS
    if col not in car.columns
]

if missing_required:
    raise KeyError(
        f"Missing required columns: {missing_required}"
    )

# رسم: القيم المفقودة في كل عمود (قبل التنظيف)

missing_counts = car.isna().sum()

plt.figure(figsize=(11, 4))
plt.bar(missing_counts.index, missing_counts.values, color="#C44E52")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Missing values")
plt.title(
    f"Missing values per column (total = {int(missing_counts.sum()):,})"
)
show_plot("missing_values_before_cleaning")


rows_before_cleaning = len(car)

car = car[REQUIRED_COLUMNS].copy()

car = car.drop_duplicates()
car = car.dropna(subset=REQUIRED_COLUMNS)

car = car[car["year"] <= 2020]            # البيانات جُمعت عام 2020
car = car[car["engineSize"] > 0]          # حجم محرك صفر = خطأ

# الفئات النادرة جداً في نوع الوقود لا تفيد

car = car[car["fuelType"].isin(["Petrol", "Diesel", "Hybrid"])]

car = car.reset_index(drop=True)

print(
    f"\nRemoved {rows_before_cleaning - len(car):,} rows, "
    f"{len(car):,} rows remain."
)


# ------------------------------------------------------------
# 4A. TARGET VALIDATION (row-level rule, learns nothing from data)
# ------------------------------------------------------------

target_column = "price"

if target_column not in car.columns:
    raise KeyError(
        f"Target column '{target_column}' not found."
    )

car[target_column] = pd.to_numeric(
    car[target_column],
    errors="coerce"
)

# إزالة الصفوف التي لا تحتوي على سعر صالح

car = car.dropna(
    subset=[target_column]
).copy()

car = car[
    np.isfinite(car[target_column]) &
    (car[target_column] > 0)
].copy()

car = car.reset_index(drop=True)

print("\nDataset shape after cleaning target:")
print(car.shape)


# ============================================================
# 4B. STRATIFIED TRAIN / VALIDATION / TEST SPLIT  (FIRST STEP BEFORE ANYTHING ELSE)
# ============================================================

# 80% training, 10% validation, 10% testing
# من هنا فصاعداً: لا تُحسب أي إحصائية أو ميزة أو رسم تحليلي
# من بيانات التحقق أو الاختبار.

# ------------------------------------------------------------
# PRICE CATEGORY: used ONLY to make the split fair (stratify)
# ------------------------------------------------------------
# نقسم السعر إلى 10 فئات متساوية العدد (deciles) ونستخدمها في stratify
# حتى يحصل التدريب والتحقق والاختبار على نفس توزيع الأسعار
# (رخيصة / متوسطة / غالية) ولا يقع تحيز بسبب تقسيم عشوائي غير متوازن.
#
# تنبيه مهم: هذا العمود مشتق من الهدف price، لذلك يُحذف مباشرة بعد
# التقسيم ولا يدخل كميزة أبداً.

N_PRICE_CATEGORIES = 10

car["price_cat"] = pd.qcut(
    car[target_column],
    q=N_PRICE_CATEGORIES,
    labels=False,
    duplicates="drop"
).astype(int)

print("\nRows per price category:")
print(car["price_cat"].value_counts().sort_index())

train_df, temp_df = train_test_split(
    car,
    test_size=0.20,
    random_state=SEED,
    stratify=car["price_cat"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["price_cat"]
)

# فحص: نسبة كل فئة سعرية في الأجزاء الثلاثة (يجب أن تتقارب جداً)

split_check = pd.DataFrame({
    "Train %": train_df["price_cat"].value_counts(normalize=True).sort_index() * 100,
    "Validation %": val_df["price_cat"].value_counts(normalize=True).sort_index() * 100,
    "Test %": test_df["price_cat"].value_counts(normalize=True).sort_index() * 100,
}).round(2)

print("\nPrice category share in each split:")
print(split_check)

# حذف price_cat حتى لا يتسرب الهدف إلى الميزات

train_df = train_df.drop(columns=["price_cat"])
val_df = val_df.drop(columns=["price_cat"])
test_df = test_df.drop(columns=["price_cat"])

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# نحذف المتغير الكامل حتى لا يُستخدم بالخطأ لاحقاً
del car, temp_df

print("\nTraining rows  :", len(train_df))
print("Validation rows:", len(val_df))
print("Testing rows   :", len(test_df))


# ============================================================
# 5. FEATURE ENGINEERING (AFTER THE SPLIT, FIXED FORMULAS ONLY)
# ============================================================

REFERENCE_YEAR = 2020                                # سنة جمع البيانات
LUXURY_BRANDS = ["mercedes", "bmw", "audi"]          # معرفة بالمجال (Domain knowledge)


def add_features(frame):

    # دالة واحدة لصنع الميزات الجديدة: نستخدمها هنا ومرة أخرى
    # عند توقع سعر سيارة جديدة حتى تبقى المعالجة متطابقة

    frame = frame.copy()

    # 1) عمر السيارة بدل سنة الصنع
    frame["age"] = REFERENCE_YEAR - frame["year"]

    # 2) متوسط الأميال في السنة (استخدام السيارة)
    frame["mileage_per_year"] = frame["mileage"] / (frame["age"] + 1)

    # 3) لوغاريتم المسافة (يخفف تأثير القيم الكبيرة جداً)
    frame["log_mileage"] = np.log1p(frame["mileage"])

    # 4) مربع العمر: يلتقط أن السعر ينخفض بسرعة في السنوات الأولى
    frame["age_squared"] = frame["age"] ** 2

    # 5) كفاءة الوقود بالنسبة لحجم المحرك
    frame["mpg_per_engine"] = frame["mpg"] / frame["engineSize"]

    # 6) الضريبة بالنسبة لحجم المحرك
    frame["tax_per_engine"] = frame["tax"] / frame["engineSize"]

    # 7) هل الماركة فاخرة؟
    frame["is_luxury_brand"] = frame["brand"].isin(LUXURY_BRANDS).astype(int)

    # 8) هل السيارة كثيرة الاستخدام؟ (أكثر من 10000 ميل سنوياً)
    frame["high_mileage_flag"] = (frame["mileage_per_year"] > 10000).astype(int)

    # 9) فئة العمر (ميزة نصية جديدة)
    frame["age_group"] = pd.cut(
        frame["age"],
        bins=[-1, 2, 5, 9, 1000],
        labels=["0-2 years", "3-5 years", "6-9 years", "10+ years"]
    ).astype(str)

    # 10) فئة حجم المحرك (ميزة نصية جديدة)
    frame["engine_class"] = pd.cut(
        frame["engineSize"],
        bins=[0, 1.2, 2.0, 3.0, 100],
        labels=["small", "medium", "large", "very_large"]
    ).astype(str)

    # سنة الصنع صارت مكررة بعد صنع العمر
    return frame.drop(columns=["year"])



# نطبق نفس الدالة على كل جزء على حدة (الصيغ ثابتة ولا تتعلم من البيانات)

train_df = add_features(train_df)
val_df = add_features(val_df)
test_df = add_features(test_df)

new_features = [
    "age", "mileage_per_year", "log_mileage", "age_squared",
    "mpg_per_engine", "tax_per_engine", "is_luxury_brand",
    "high_mileage_flag", "age_group", "engine_class"
]

print("\nNew features added:")
print(new_features)

print(train_df[new_features + ["price"]].head(10))



# (بيانات التدريب فقط) رسم: عدد الإعلانات لكل ماركة / نوع وقود / ناقل حركة

fig, axes = plt.subplots(1, 3, figsize=(20, 5))

sns.countplot(
    data=train_df, x="brand",
    order=train_df["brand"].value_counts().index,
    ax=axes[0], color="#4C72B0"
)
axes[0].set_title("Ads per brand")
axes[0].tick_params(axis="x", rotation=45)

sns.countplot(
    data=train_df, x="fuelType",
    order=train_df["fuelType"].value_counts().index,
    ax=axes[1], color="#55A868"
)
axes[1].set_title("Ads per fuel type")

sns.countplot(
    data=train_df, x="transmission",
    order=train_df["transmission"].value_counts().index,
    ax=axes[2], color="#DD8452"
)
axes[2].set_title("Ads per transmission")

show_plot("dataset_composition")

# ============================================================
# 6. EXPLORATORY DATA ANALYSIS (TRAINING DATA ONLY)
# ============================================================

price_sample = train_df.sample(
    min(6000, len(train_df)),
    random_state=SEED
)

# ------------------------------------------------------------
# 1) PRICE DISTRIBUTION (RAW AND LOG)
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

sns.histplot(train_df["price"], bins=60, kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Price distribution (GBP)")

sns.histplot(np.log1p(train_df["price"]), bins=60, kde=True, ax=axes[1], color="#55A868")
axes[1].set_title("log(1 + price) distribution")

show_plot("price_distribution")


# ------------------------------------------------------------
# 2) NUMERIC FEATURE HISTOGRAMS
# ------------------------------------------------------------

eda_numeric = [
    "mileage", "tax", "mpg", "engineSize",
    "age", "mileage_per_year", "mpg_per_engine", "tax_per_engine"
]

fig, axes = plt.subplots(2, 4, figsize=(22, 9))

for ax, col in zip(axes.ravel(), eda_numeric):

    clipped = train_df[col].clip(
        train_df[col].quantile(0.01),
        train_df[col].quantile(0.99)
    )

    sns.histplot(clipped, bins=40, kde=True, ax=ax, color="#8172B3")
    ax.set_title(col + " (1% - 99% range)")

show_plot("numeric_histograms")


# ------------------------------------------------------------
# 3) PRICE BY BRAND
# ------------------------------------------------------------

brand_order = (
    train_df.groupby("brand")["price"]
    .median()
    .sort_values(ascending=False)
    .index
)

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

sns.boxplot(
    data=train_df, x="brand", y="price", order=brand_order,
    showfliers=False, ax=axes[0], color="#4C72B0"
)
axes[0].set_title("Price by brand")
axes[0].tick_params(axis="x", rotation=45)

train_df.groupby("brand")["price"].mean().reindex(brand_order).plot(
    kind="bar", ax=axes[1], color="#C44E52"
)
axes[1].set_title("Average price by brand")
axes[1].tick_params(axis="x", rotation=45)

show_plot("price_by_brand")


# ------------------------------------------------------------
# 4) PRICE VS AGE
# ------------------------------------------------------------

young_cars = train_df[train_df["age"] <= 20]

fig, axes = plt.subplots(1, 2, figsize=(18, 6))

sns.boxplot(
    data=young_cars, x="age", y="price",
    showfliers=False, ax=axes[0], color="#8172B3"
)
axes[0].set_title("Price by car age (up to 20 years)")

young_cars.groupby(["age", "fuelType"])["price"].median().unstack().plot(
    ax=axes[1], marker="o"
)
axes[1].set_title("Median price by age and fuel type")
axes[1].set_ylabel("Median price")

show_plot("price_vs_age")


# ------------------------------------------------------------
# 5) PRICE VS NUMERIC FEATURES (SCATTER GRID)
# ------------------------------------------------------------

scatter_features = [
    "mileage", "mileage_per_year", "mpg",
    "tax", "engineSize", "mpg_per_engine"
]

fig, axes = plt.subplots(2, 3, figsize=(21, 11))

for ax, col in zip(axes.ravel(), scatter_features):

    ax.scatter(price_sample[col], price_sample["price"], s=6, alpha=0.25)

    ax.set_xlim(
        price_sample[col].quantile(0.005),
        price_sample[col].quantile(0.995)
    )

    ax.set_xlabel(col)
    ax.set_ylabel("price")
    ax.set_title(f"Price vs {col}")

show_plot("price_vs_numeric_features")


# ------------------------------------------------------------
# 6) PRICE BY CATEGORICAL FEATURES
# ------------------------------------------------------------

categorical_plot_columns = [
    "fuelType", "transmission", "age_group", "engine_class"
]

fig, axes = plt.subplots(2, 2, figsize=(17, 11))

for ax, col in zip(axes.ravel(), categorical_plot_columns):

    order = (
        train_df.groupby(col)["price"]
        .median()
        .sort_values()
        .index
    )

    sns.boxplot(
        data=train_df, x=col, y="price", order=order,
        showfliers=False, ax=ax, color="#55A868"
    )

    ax.set_title(f"Price by {col}")

show_plot("price_by_categories")


# ------------------------------------------------------------
# 7) EFFECT OF THE NEW BINARY FEATURES
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.boxplot(
    data=train_df, x="is_luxury_brand", y="price",
    showfliers=False, ax=axes[0], color="#C44E52"
)
axes[0].set_title("Price: luxury brand (1) vs other (0)")

sns.boxplot(
    data=train_df, x="high_mileage_flag", y="price",
    showfliers=False, ax=axes[1], color="#DD8452"
)
axes[1].set_title("Price: high mileage per year (1) vs normal (0)")

show_plot("new_binary_features")


# ------------------------------------------------------------
# 8) MEDIAN PRICE HEATMAP: BRAND x AGE GROUP
# ------------------------------------------------------------

age_group_order = ["0-2 years", "3-5 years", "6-9 years", "10+ years"]

price_pivot = train_df.pivot_table(
    index="brand", columns="age_group",
    values="price", aggfunc="median"
)

price_pivot = price_pivot.reindex(
    columns=[g for g in age_group_order if g in price_pivot.columns]
)

plt.figure(figsize=(10, 7))
sns.heatmap(price_pivot, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Median price by brand and age group")
show_plot("heatmap_brand_age_group")


# ------------------------------------------------------------
# 9) MOST COMMON MODELS
# ------------------------------------------------------------

top_models = train_df["model"].value_counts().head(15).index

top_model_stats = (
    train_df[train_df["model"].isin(top_models)]
    .groupby("model")["price"]
    .agg(["count", "median"])
    .sort_values("count")
)

fig, axes = plt.subplots(1, 2, figsize=(17, 7))

axes[0].barh(top_model_stats.index, top_model_stats["count"], color="#4C72B0")
axes[0].set_title("15 most common models (ads)")

axes[1].barh(top_model_stats.index, top_model_stats["median"], color="#C44E52")
axes[1].set_title("Median price of the same models")

show_plot("top_models")


# ============================================================
# 7. CORRELATION ANALYSIS (TRAINING DATA ONLY)
# ============================================================

# ------------------------------------------------------------
# NUMERIC CORRELATION (PEARSON AND SPEARMAN)
# ------------------------------------------------------------

corr_numeric_columns = train_df.select_dtypes(
    include=[np.number]
).columns.tolist()

pearson_corr = train_df[corr_numeric_columns].corr(method="pearson")
spearman_corr = train_df[corr_numeric_columns].corr(method="spearman")

fig, axes = plt.subplots(1, 2, figsize=(28, 12))

sns.heatmap(
    pearson_corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, vmin=-1, vmax=1, square=True,
    annot_kws={"size": 8}, ax=axes[0]
)
axes[0].set_title("Pearson correlation (linear relationships)")

sns.heatmap(
    spearman_corr, annot=True, fmt=".2f", cmap="coolwarm",
    center=0, vmin=-1, vmax=1, square=True,
    annot_kws={"size": 8}, ax=axes[1]
)
axes[1].set_title("Spearman correlation (monotonic relationships)")

show_plot("correlation_heatmaps")


# أقوى الأزواج المترابطة (ميزات متشابهة جداً)

upper_triangle = np.triu(
    np.ones(pearson_corr.shape, dtype=bool),
    k=1
)

corr_pairs = (
    pearson_corr.where(upper_triangle)
    .stack()
    .dropna()
    .sort_values(key=np.abs, ascending=False)
)

print("\nTop 10 most correlated feature pairs:")
print(corr_pairs.head(10))


# ------------------------------------------------------------
# CORRELATION WITH PRICE (NUMERIC FEATURES)
# ------------------------------------------------------------

price_corr = pearson_corr["price"].drop("price").sort_values()

plt.figure(figsize=(10, 6))
plt.barh(
    price_corr.index,
    price_corr.values,
    color=["#C44E52" if v < 0 else "#55A868" for v in price_corr.values]
)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Pearson correlation with price")
plt.title("Which numeric features move with the price?")
show_plot("correlation_with_price")


# ------------------------------------------------------------
# ASSOCIATION OF CATEGORICAL FEATURES WITH PRICE
# (correlation ratio: 0 = no relation, 1 = perfect relation)
# ------------------------------------------------------------

def correlation_ratio(categories, values):

    temp = pd.DataFrame({
        "category": pd.Series(categories).astype(str).to_numpy(),
        "value": np.asarray(values, dtype=float)
    })

    overall_mean = temp["value"].mean()

    stats = temp.groupby("category")["value"].agg(["count", "mean"])

    ss_between = (
        stats["count"] * (stats["mean"] - overall_mean) ** 2
    ).sum()

    ss_total = ((temp["value"] - overall_mean) ** 2).sum()

    if ss_total == 0:
        return 0.0

    return float(np.sqrt(ss_between / ss_total))


association_rows = []

for col in corr_numeric_columns:

    if col != "price":

        association_rows.append(
            (col, abs(pearson_corr.loc[col, "price"]), "numeric")
        )

for col in ["brand", "model", "transmission", "fuelType", "age_group", "engine_class"]:

    association_rows.append(
        (col, correlation_ratio(train_df[col], train_df["price"]), "categorical")
    )

association_df = pd.DataFrame(
    association_rows,
    columns=["feature", "strength", "type"]
).sort_values("strength")

plt.figure(figsize=(11, 8))
plt.barh(
    association_df["feature"],
    association_df["strength"],
    color=[
        "#4C72B0" if t == "numeric" else "#DD8452"
        for t in association_df["type"]
    ]
)
plt.xlabel("Association with price (0 to 1)")
plt.title("All features ranked by relation with price (blue = numeric, orange = categorical)")
show_plot("association_with_price")


# ------------------------------------------------------------
# PAIR PLOT OF THE MOST IMPORTANT FEATURES
# ------------------------------------------------------------

pair_columns = ["price", "age", "mileage", "engineSize", "mpg"]

pair_sample = train_df.sample(
    min(2000, len(train_df)),
    random_state=SEED
)[pair_columns + ["fuelType"]]

sns.pairplot(
    pair_sample, hue="fuelType", corner=True,
    plot_kws={"alpha": 0.4, "s": 14}
)
plt.suptitle("Pair plot of key features", y=1.02)
show_plot("pairplot_key_features", tight=False)



# ============================================================
# 8. SEPARATE FEATURES AND TARGET (EACH PART SEPARATELY)
# ============================================================

X_train = train_df.drop(columns=[target_column]).copy()
X_val = val_df.drop(columns=[target_column]).copy()
X_test = test_df.drop(columns=[target_column]).copy()

y_train = train_df[target_column].astype(np.float32).copy()
y_val = val_df[target_column].astype(np.float32).copy()
y_test = test_df[target_column].astype(np.float32).copy()

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)


# ============================================================
# 10. REMOVE COMPLETELY EMPTY COLUMNS (DECIDED FROM TRAIN ONLY)
# ============================================================

empty_columns = X_train.columns[
    X_train.isna().all()
].tolist()

print("\nCompletely empty columns:")
print(empty_columns)

X_train = X_train.drop(columns=empty_columns)
X_val = X_val.drop(columns=empty_columns)
X_test = X_test.drop(columns=empty_columns)


# ============================================================
# 12. REMOVE CONSTANT COLUMNS
# ============================================================

constant_columns = [
    col
    for col in X_train.columns
    if X_train[col].nunique(dropna=True) <= 1
]

print("\nConstant columns:")
print(constant_columns)

X_train = X_train.drop(
    columns=constant_columns
).copy()

X_val = X_val.drop(
    columns=constant_columns
).copy()

X_test = X_test.drop(
    columns=constant_columns
).copy()

# التأكد من ترتيب الأعمدة نفسه

X_val = X_val[X_train.columns]
X_test = X_test[X_train.columns]


# ============================================================
# 13. DETECT NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

numeric_columns = X_train.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_columns = X_train.select_dtypes(
    exclude=[np.number]
).columns.tolist()

print("\nNumerical columns:")
print(numeric_columns)

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumber of numerical columns:")
print(len(numeric_columns))

print("\nNumber of categorical columns:")
print(len(categorical_columns))


# ============================================================
# 14. NUMERICAL PREPROCESSING
# ============================================================

if numeric_columns:

    # استبدال القيم غير المنتهية بقيم مفقودة

    X_train[numeric_columns] = X_train[
        numeric_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_val[numeric_columns] = X_val[
        numeric_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test[numeric_columns] = X_test[
        numeric_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # تعويض القيم المفقودة بالوسيط

    num_imputer = SimpleImputer(
        strategy="median"
    )

    X_train_num = num_imputer.fit_transform(
        X_train[numeric_columns]
    )

    X_val_num = num_imputer.transform(
        X_val[numeric_columns]
    )

    X_test_num = num_imputer.transform(
        X_test[numeric_columns]
    )

    # توحيد المقاييس

    num_scaler = StandardScaler()

    X_train_num = num_scaler.fit_transform(
        X_train_num
    )

    X_val_num = num_scaler.transform(
        X_val_num
    )

    X_test_num = num_scaler.transform(
        X_test_num
    )

    X_train_num = X_train_num.astype(
        np.float32
    )

    X_val_num = X_val_num.astype(
        np.float32
    )

    X_test_num = X_test_num.astype(
        np.float32
    )

else:

    num_imputer = None
    num_scaler = None

    X_train_num = np.empty(
        (len(X_train), 0),
        dtype=np.float32
    )

    X_val_num = np.empty(
        (len(X_val), 0),
        dtype=np.float32
    )

    X_test_num = np.empty(
        (len(X_test), 0),
        dtype=np.float32
    )


print("\nNumeric training shape:")
print(X_train_num.shape)

print("\nMissing numerical values after imputation:")
print("Train:", np.isnan(X_train_num).sum())
print("Validation:", np.isnan(X_val_num).sum())
print("Test:", np.isnan(X_test_num).sum())


# ------------------------------------------------------------
# PLOT: BEFORE AND AFTER SCALING
# ------------------------------------------------------------

if numeric_columns:

    plot_column = "mileage" if "mileage" in numeric_columns else numeric_columns[0]

    column_index = numeric_columns.index(plot_column)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(
        X_train[plot_column], bins=50, kde=True,
        ax=axes[0], color="#4C72B0"
    )
    axes[0].set_title(f"'{plot_column}' before scaling")

    sns.histplot(
        X_train_num[:, column_index], bins=50, kde=True,
        ax=axes[1], color="#55A868"
    )
    axes[1].set_title(f"'{plot_column}' after median imputation + StandardScaler")

    show_plot("before_after_scaling")


# ============================================================
# 15. CATEGORICAL TO NUMERIC: EMBEDDING (A) OR ONE-HOT (B)
# ============================================================

# ------------------------------------------------------------
# ENCODING SWITCH (one variable only)
#
#   ENCODING_MODE = "embedding"  -> الشبكة تتعلم Embedding لكل عمود فئوي
#   ENCODING_MODE = "one-hot"    -> الأعمدة الفئوية تتحول إلى One-Hot
#
#   لمقارنة الطريقتين: شغّل الملف مرة بـ "embedding" ومرة بـ "one-hot".
#   بعد المرتين ستظهر رسومات المقارنة (على بيانات التحقق).
#
#   (كان الخياران A و B يعملان معاً سابقاً، وكان B يلغي A دائماً.
#    الآن يُنفَّذ فرع واحد فقط حسب هذا المتغير.)
# ------------------------------------------------------------

ENCODING_MODE = "one-hot"      # "embedding" أو "one-hot"

if ENCODING_MODE not in ("embedding", "one-hot"):
    raise ValueError(
        f"ENCODING_MODE must be 'embedding' or 'one-hot', got: {ENCODING_MODE}"
    )

encoding_mode = ENCODING_MODE
onehot_encoder = None

category_maps = {}
embedding_dimensions = {}

X_train_cat = {}
X_val_cat = {}
X_test_cat = {}


if encoding_mode == "embedding":

    # ########################################################
    # OPTION A : EMBEDDING
    # ########################################################

    category_maps = {}

    X_train_cat = {}
    X_val_cat = {}
    X_test_cat = {}

    embedding_dimensions = {}

    for col in categorical_columns:

        print("\nProcessing:", col)

        train_values = (
            X_train[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

        val_values = (
            X_val[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

        test_values = (
            X_test[col]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

        # إنشاء قاموس الفئات من التدريب فقط

        categories = sorted(
            train_values.unique().tolist()
        )

        # المعرف 0 مخصص للفئات غير المعروفة

        mapping = {
            category: index + 1
            for index, category in enumerate(categories)
        }

        category_maps[col] = mapping

        # تحويل النصوص إلى أرقام صحيحة

        X_train_cat[col] = (
            train_values
            .map(mapping)
            .fillna(0)
            .astype(np.int64)
            .to_numpy()
        )

        X_val_cat[col] = (
            val_values
            .map(mapping)
            .fillna(0)
            .astype(np.int64)
            .to_numpy()
        )

        X_test_cat[col] = (
            test_values
            .map(mapping)
            .fillna(0)
            .astype(np.int64)
            .to_numpy()
        )

        # تحديد حجم Embedding لكل عمود

        number_of_categories = len(mapping) + 1

        embedding_dim = min(
            50,
            max(
                2,
                int(np.ceil(np.sqrt(number_of_categories)))
            )
        )

        embedding_dimensions[col] = embedding_dim

        print("Number of categories:", len(mapping))
        print("Embedding dimension:", embedding_dim)


else:

    # ########################################################
    # OPTION B : ONE-HOT
    # ########################################################

    train_cat_text = (
        X_train[categorical_columns]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    val_cat_text = (
        X_val[categorical_columns]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    test_cat_text = (
        X_test[categorical_columns]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

    # # fit على بيانات التدريب فقط، والفئات غير المعروفة تصبح كلها أصفاراً
    #
    onehot_encoder = OneHotEncoder(
        handle_unknown="ignore"
    )

    X_train_onehot = onehot_encoder.fit_transform(
        train_cat_text
    ).toarray().astype(np.float32)

    X_val_onehot = onehot_encoder.transform(
        val_cat_text
    ).toarray().astype(np.float32)

    X_test_onehot = onehot_encoder.transform(
        test_cat_text
    ).toarray().astype(np.float32)

    # # دمج الميزات الرقمية مع أعمدة one-hot في مصفوفة واحدة
    #
    X_train_num = np.hstack([X_train_num, X_train_onehot])
    X_val_num = np.hstack([X_val_num, X_val_onehot])
    X_test_num = np.hstack([X_test_num, X_test_onehot])
    #
    # # لا توجد Embeddings في هذا الخيار: النموذج يستقبل مصفوفة واحدة فقط
    #
    category_maps = {}
    embedding_dimensions = {}

    X_train_cat = {}
    X_val_cat = {}
    X_test_cat = {}
    #
    #
    print("\nOne-hot columns added:", X_train_onehot.shape[1])
    print("Final numeric + one-hot shape:", X_train_num.shape)


print("\nEncoding mode:", encoding_mode)



#print("\nEncoding mode:", encoding_mode)


# ------------------------------------------------------------
# PLOT: ONE-HOT WIDTH VS EMBEDDING WIDTH
# ------------------------------------------------------------

cardinality_table = pd.DataFrame({
    "categories": {
        col: X_train[col].astype(str).nunique()
        for col in categorical_columns
    }
})

cardinality_table["one-hot columns"] = cardinality_table["categories"]

cardinality_table["embedding dimensions"] = [
    min(50, max(2, int(np.ceil(np.sqrt(n + 1)))))
    for n in cardinality_table["categories"]
]

print("\nCategorical columns width:")
print(cardinality_table)

print(
    "\nTotal one-hot columns:",
    int(cardinality_table["one-hot columns"].sum()),
    "| Total embedding dimensions:",
    int(cardinality_table["embedding dimensions"].sum())
)

cardinality_table[
    ["one-hot columns", "embedding dimensions"]
].plot(kind="bar", figsize=(11, 5), logy=True, color=["#C44E52", "#4C72B0"])

plt.title("Columns needed per categorical feature: one-hot vs embedding (log scale)")
plt.ylabel("Number of input columns")
plt.xticks(rotation=30)
show_plot("onehot_vs_embedding_width")


# ============================================================
# 16. TRANSFORM TARGET USING LOG1P
# ============================================================

# نستخدم log1p هنا و expm1 عند الرجوع للسعر الأصلي (كانت np.log مع expm1 سابقاً)

y_train_log = np.log1p(
    y_train.to_numpy(dtype=np.float32)
)

y_val_log = np.log1p(
    y_val.to_numpy(dtype=np.float32)
)

y_test_log = np.log1p(
    y_test.to_numpy(dtype=np.float32)
)

# رسم: توزيع السعر في التدريب والتحقق والاختبار (يجب أن تتشابه)

plt.figure(figsize=(10, 5))

sns.kdeplot(y_train_log, label="Train", fill=True, alpha=0.3)
sns.kdeplot(y_val_log, label="Validation", fill=True, alpha=0.3)
sns.kdeplot(y_test_log, label="Test", fill=True, alpha=0.3)

plt.xlabel("log(1 + price)")
plt.title("Target distribution in train / validation / test")
plt.legend()
show_plot("target_distribution_splits")


# ============================================================
# 17. PYTORCH DATASET
# ============================================================

class CarPriceDataset(Dataset):

    def __init__(
        self,
        numeric_data,
        categorical_data,
        labels=None
    ):

        self.numeric_data = torch.tensor(
            numeric_data,
            dtype=torch.float32
        )

        self.categorical_data = {
            col: torch.tensor(
                values,
                dtype=torch.long
            )
            for col, values in categorical_data.items()
        }

        if labels is not None:

            self.labels = torch.tensor(
                np.asarray(
                    labels,
                    dtype=np.float32
                ),
                dtype=torch.float32
            )

        else:

            self.labels = None

    def __len__(self):

        return len(self.numeric_data)

    def __getitem__(self, idx):

        x_dict = {
            "numeric": self.numeric_data[idx]
        }

        for col in self.categorical_data:

            x_dict[col] = (
                self.categorical_data[col][idx]
            )

        if self.labels is not None:

            return x_dict, self.labels[idx]

        return x_dict


# ============================================================
# 18. CREATE DATASETS
# ============================================================

train_dataset = CarPriceDataset(
    numeric_data=X_train_num,
    categorical_data=X_train_cat,
    labels=y_train_log
)

val_dataset = CarPriceDataset(
    numeric_data=X_val_num,
    categorical_data=X_val_cat,
    labels=y_val_log
)

test_dataset = CarPriceDataset(
    numeric_data=X_test_num,
    categorical_data=X_test_cat,
    labels=y_test_log
)


# ============================================================
# 19. CREATE DATALOADERS
# ============================================================

BATCH_SIZE = 256

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))


# ============================================================
# 20. CAR PRICE MODEL (EMBEDDING OR ONE-HOT INPUT)
# ============================================================

class CarPriceModel(nn.Module):

    def __init__(
        self,
        category_maps,
        embedding_dimensions,
        num_numeric_features
    ):

        super().__init__()

        self.embeddings = nn.ModuleDict({

            col: nn.Embedding(
                num_embeddings=len(mapping) + 1,
                embedding_dim=embedding_dimensions[col],
                padding_idx=0
            )

            for col, mapping in category_maps.items()

        })

        total_embedding_dim = sum(
            embedding_dimensions[col]
            for col in category_maps
        )

        input_size = (
            num_numeric_features +
            total_embedding_dim
        )

        if input_size == 0:
            raise ValueError(
                "No usable features were found."
            )

        self.network = nn.Sequential(

            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)

        )

    def forward(self, x_dict):

        features = []

        # الميزات الرقمية

        features.append(
            x_dict["numeric"]
        )

        # الميزات الفئوية

        for col, embedding_layer in self.embeddings.items():

            category_ids = x_dict[col]

            embedded = embedding_layer(
                category_ids
            )

            features.append(embedded)

        # دمج جميع الميزات

        x = torch.cat(
            features,
            dim=1
        )

        # التنبؤ بلوغاريتم السعر

        prediction = self.network(x)

        return prediction.squeeze(1)


# ============================================================
# 21. INITIALIZE MODEL
# ============================================================

model = CarPriceModel(
    category_maps=category_maps,
    embedding_dimensions=embedding_dimensions,
    num_numeric_features=X_train_num.shape[1]
).to(device)

print("\nModel architecture:")
print(model)

n_parameters = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)

print("\nTrainable parameters:", f"{n_parameters:,}")


# ============================================================
# 22. LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


# ============================================================
# 23. TRAINING
# ============================================================

NUM_EPOCHS = 100
PATIENCE = 12

best_val_loss = float("inf")
best_state = None

epochs_without_improvement = 0

train_losses = []
val_losses = []

nn_train_start = time.time()

for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    total_train_loss = 0.0
    total_train_samples = 0

    for x_dict, targets in train_loader:

        x_dict = {
            key: value.to(device)
            for key, value in x_dict.items()
        }

        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(x_dict)

        loss = criterion(
            predictions,
            targets
        )

        loss.backward()

        optimizer.step()

        batch_size = len(targets)

        total_train_loss += (
            loss.item() * batch_size
        )

        total_train_samples += batch_size

    train_loss = (
        total_train_loss /
        total_train_samples
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    total_val_loss = 0.0
    total_val_samples = 0

    with torch.no_grad():

        for x_dict, targets in val_loader:

            x_dict = {
                key: value.to(device)
                for key, value in x_dict.items()
            }

            targets = targets.to(device)

            predictions = model(x_dict)

            loss = criterion(
                predictions,
                targets
            )

            batch_size = len(targets)

            total_val_loss += (
                loss.item() * batch_size
            )

            total_val_samples += batch_size

    val_loss = (
        total_val_loss /
        total_val_samples
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if (epoch + 1) % 5 == 0:

        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.5f} "
            f"Validation Loss: {val_loss:.5f}"
        )

    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping at epoch {epoch + 1}"
        )

        break


# استعادة أفضل نموذج حسب بيانات التحقق

if best_state is not None:

    model.load_state_dict(best_state)

nn_train_time = time.time() - nn_train_start

print("\nTraining completed.")
print(f"Training time: {nn_train_time:.1f} seconds")


# ============================================================
# 24. PLOT TRAINING AND VALIDATION LOSS
# ============================================================

best_epoch = int(np.argmin(val_losses)) + 1

epochs_axis = range(1, len(train_losses) + 1)

fig, axes = plt.subplots(1, 2, figsize=(17, 6))

for ax, log_scale in zip(axes, [False, True]):

    ax.plot(epochs_axis, train_losses, label="Training Loss")
    ax.plot(epochs_axis, val_losses, label="Validation Loss")

    ax.axvline(
        best_epoch, color="red", linestyle="--",
        label=f"Best epoch = {best_epoch}"
    )

    if log_scale:
        ax.set_yscale("log")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss on log(1 + price)")
    ax.set_title(
        f"Car Price Model Training ({encoding_mode})"
        + (" - log scale" if log_scale else "")
    )
    ax.legend()
    ax.grid(True)

show_plot("training_curves")


# ============================================================
# 25. PREDICTIONS ON VALIDATION (SELECTION) AND TEST (REPORT ONLY)
# ============================================================

# التحقق (validation) يُستخدم لاختيار أفضل نموذج.
# الاختبار (test) يُستخدم مرة واحدة فقط لتقرير أداء النموذج المختار.

def predict_nn_loader(loader):

    model.eval()

    outputs = []

    with torch.no_grad():

        for x_dict, _targets in loader:

            x_dict = {
                key: value.to(device)
                for key, value in x_dict.items()
            }

            outputs.extend(
                model(x_dict).cpu().numpy()
            )

    # تحويل التنبؤات من log1p إلى السعر الأصلي

    return np.expm1(
        np.asarray(outputs, dtype=np.float64)
    )


y_val_pred = predict_nn_loader(val_loader)

y_val_true = y_val.to_numpy(
    dtype=np.float64
)

y_pred = predict_nn_loader(test_loader)

y_true = y_test.to_numpy(
    dtype=np.float64
)


# ============================================================
# 26. CALCULATE METRICS
# ============================================================

mae = mean_absolute_error(
    y_true,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_true,
        y_pred
    )
)

r2 = r2_score(
    y_true,
    y_pred
)

print("\n======================================")
print("NEURAL NET - TEST RESULTS (report only, not used for selection)")
print("======================================")

print(f"MAE:  {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2:   {r2:.4f}")


# ============================================================
# 27. STORE NEURAL NETWORK RESULTS AND DIAGNOSTIC PLOTS
# ============================================================

model_scores = {}          # نتائج الاختبار (للتقرير فقط)
all_predictions = {}       # تنبؤات الاختبار

val_scores = {}            # نتائج التحقق (تُستخدم لاختيار النموذج)
all_val_predictions = {}   # تنبؤات التحقق


def register_result(name, actual_values, predicted_values, train_time=None):

    actual_values = np.asarray(actual_values, dtype=np.float64)
    predicted_values = np.asarray(predicted_values, dtype=np.float64)

    model_scores[name] = {
        "MAE": mean_absolute_error(actual_values, predicted_values),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "R2": r2_score(actual_values, predicted_values),
        "MAPE %": float(
            np.mean(np.abs(actual_values - predicted_values) / actual_values) * 100
        ),
        "Train time (s)": train_time
    }

    all_predictions[name] = predicted_values


def register_val_result(name, actual_values, predicted_values):

    actual_values = np.asarray(actual_values, dtype=np.float64)
    predicted_values = np.asarray(predicted_values, dtype=np.float64)

    val_scores[name] = {
        "MAE": mean_absolute_error(actual_values, predicted_values),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "R2": r2_score(actual_values, predicted_values),
        "MAPE %": float(
            np.mean(np.abs(actual_values - predicted_values) / actual_values) * 100
        ),
    }

    all_val_predictions[name] = predicted_values


def plot_actual_vs_predicted(ax, actual_values, predicted_values, title):

    upper_limit = float(np.percentile(actual_values, 99.5))

    ax.scatter(actual_values, predicted_values, s=6, alpha=0.2)

    ax.plot(
        [0, upper_limit], [0, upper_limit],
        "r--", linewidth=1, label="Perfect prediction"
    )

    ax.set_xlim(0, upper_limit)
    ax.set_ylim(0, upper_limit)
    ax.set_xlabel("Actual price")
    ax.set_ylabel("Predicted price")
    ax.set_title(title)
    ax.legend()


nn_name = f"Neural Net ({encoding_mode})"

register_result(nn_name, y_true, y_pred, nn_train_time)
register_val_result(nn_name, y_val_true, y_val_pred)

nn_results = pd.DataFrame({
    "Actual Price": y_true,
    "Predicted Price": y_pred,
    "Absolute Error": np.abs(y_true - y_pred)
})

print("\nFirst 20 predictions:")
print(nn_results.head(20).to_string(index=False))

# رسم: تشخيص أداء الشبكة العصبية

fig, axes = plt.subplots(1, 3, figsize=(22, 6.5))

plot_actual_vs_predicted(axes[0], y_true, y_pred, f"{nn_name}: actual vs predicted")

sns.histplot(y_pred - y_true, bins=80, ax=axes[1], color="#C44E52")
axes[1].axvline(0, color="black", linewidth=1)
axes[1].set_title("Residuals (predicted - actual)")

sns.histplot(
    np.clip(np.abs(y_pred - y_true) / y_true * 100, 0, 60),
    bins=60, ax=axes[2], color="#4C72B0"
)
axes[2].set_title("Absolute percentage error (clipped at 60%)")

show_plot("neural_net_diagnostics")


# ============================================================
# 28. CLASSICAL MACHINE LEARNING MODELS
# ============================================================

# كل النماذج التالية تستخدم one-hot داخل Pipeline الخاص بها،
# لأن نماذج sklearn لا تدعم Embedding. الفرق بين Embedding و One-Hot
# الذي تتحكم فيه من القسم السابق يخص الشبكة العصبية فقط.


def make_preprocess(dense=False):

    steps = []

    if numeric_columns:

        steps.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_columns,
        ))

    if categorical_columns:

        steps.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_columns,
        ))

    return ColumnTransformer(
        transformers=steps,
        sparse_threshold=0.0 if dense else 0.3
    )


def build_model(regressor, log_target=True, dense=False):

    pipeline = Pipeline([
        ("prep", make_preprocess(dense=dense)),
        ("model", regressor),
    ])

    if log_target:

        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False
        )

    return pipeline


classical_models = {

    "Linear Regression":
        build_model(LinearRegression(), log_target=False),

    "Linear Regression (log target)":
        build_model(LinearRegression()),

    "Ridge (log target)":
        build_model(Ridge(alpha=1.0)),

    "Lasso (log target)":
        build_model(Lasso(alpha=0.0005, max_iter=5000)),

    "Decision Tree":
        build_model(DecisionTreeRegressor(
            max_depth=14, min_samples_leaf=5, random_state=SEED
        )),

    "Random Forest":
        build_model(RandomForestRegressor(
            n_estimators=120, max_features=0.5, min_samples_leaf=2,
            n_jobs=-1, random_state=SEED
        )),

    "Extra Trees":
        build_model(ExtraTreesRegressor(
            n_estimators=120, max_features=0.5, min_samples_leaf=2,
            n_jobs=-1, random_state=SEED
        )),

    "HistGradientBoosting":
        build_model(HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, random_state=SEED
        ), dense=True),
}

if XGBRegressor is not None:

    classical_models["XGBoost"] = build_model(XGBRegressor(
        n_estimators=600, learning_rate=0.05, max_depth=8,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, random_state=SEED
    ))

else:

    print("XGBoost not installed -> skipped (pip install xgboost)")

if LGBMRegressor is not None:

    classical_models["LightGBM"] = build_model(LGBMRegressor(
        n_estimators=600, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, verbose=-1
    ))

else:

    print("LightGBM not installed -> skipped (pip install lightgbm)")


fitted_models = {}

for name, model_obj in classical_models.items():

    print(f"\nTraining: {name}")

    start_time = time.time()

    try:

        model_obj.fit(X_train, y_train)

    except Exception as error:

        print(f"  !! Skipped {name}: {error}")

        continue

    elapsed = time.time() - start_time

    # التحقق: يستخدم لاختيار النموذج
    val_predictions = model_obj.predict(X_val)

    register_val_result(name, y_val_true, val_predictions)

    # الاختبار: للتقرير فقط
    predictions = model_obj.predict(X_test)

    register_result(name, y_true, predictions, elapsed)

    fitted_models[name] = model_obj

    print(
        f"  Val MAE = {val_scores[name]['MAE']:,.0f} | "
        f"Val R2 = {val_scores[name]['R2']:.4f} | "
        f"time = {elapsed:.1f}s"
    )


# ============================================================
# 29. MODEL COMPARISON
# ============================================================

val_scores_df = pd.DataFrame(val_scores).T.astype(float)
test_scores_df = pd.DataFrame(model_scores).T.astype(float)

# جدول واحد: أعمدة Val (للاختيار) + أعمدة الاختبار (للتقرير)

scores_df = test_scores_df.copy()

scores_df.insert(0, "Val MAE", val_scores_df["MAE"])
scores_df.insert(1, "Val RMSE", val_scores_df["RMSE"])
scores_df.insert(2, "Val R2", val_scores_df["R2"])

scores_df = scores_df.sort_values("Val MAE")

# اختيار أفضل نموذج حسب بيانات التحقق فقط
best_name = val_scores_df["MAE"].idxmin()

print("\n======================================")
print("MODEL COMPARISON (sorted by VALIDATION MAE)")
print("Val columns = used for selection | other columns = test (report only)")
print("======================================")
print(scores_df.round(3).to_string())

print("\n======================================")
print("BEST MODEL (selected by validation MAE):", best_name)
print("======================================")
print(f"Validation MAE: {val_scores[best_name]['MAE']:,.2f} | "
      f"Validation R2: {val_scores[best_name]['R2']:.4f}")
print("FINAL TEST RESULT of the selected model (reported once):")
print(f"Test MAE : {model_scores[best_name]['MAE']:,.2f}")
print(f"Test RMSE: {model_scores[best_name]['RMSE']:,.2f}")
print(f"Test R2  : {model_scores[best_name]['R2']:.4f}")

scores_df.to_csv(
    os.path.join(OUTPUT_DIR, f"model_comparison_{encoding_mode}.csv")
)

# رسم: المقارنة بين النماذج (الشبكة العصبية بلون مختلف)

fig, axes = plt.subplots(1, 3, figsize=(24, 7))

for ax, metric, ascending in zip(
    axes, ["Val MAE", "Val RMSE", "Val R2"], [True, True, False]
):

    data = scores_df[metric].sort_values(ascending=ascending)

    bar_colors = [
        "#C44E52" if name.startswith("Neural Net") else "#4C72B0"
        for name in data.index
    ]

    ax.barh(data.index, data.values, color=bar_colors)
    ax.invert_yaxis()

    for i, value in enumerate(data.values):
        ax.text(value, i, f" {value:,.3f}" if metric.endswith("R2") else f" {value:,.0f}",
                va="center", fontsize=9)

    ax.set_title(
        metric + (" (higher is better)" if metric.endswith("R2") else " (lower is better)")
    )

show_plot("model_comparison_metrics")


# رسم: الدقة مقابل زمن التدريب

timed = scores_df.dropna(subset=["Train time (s)"])

plt.figure(figsize=(11, 7))
plt.scatter(timed["Train time (s)"], timed["Val MAE"], s=90, color="#8172B3")

for name, row in timed.iterrows():
    plt.annotate(name, (row["Train time (s)"], row["Val MAE"]), fontsize=9,
                 xytext=(5, 5), textcoords="offset points")

plt.xscale("log")
plt.xlabel("Training time in seconds (log scale)")
plt.ylabel("Validation MAE (lower is better)")
plt.title("Accuracy (validation) vs training time")
show_plot("accuracy_vs_training_time")


# ============================================================
# 30. ACTUAL VS PREDICTED FOR ALL MODELS
# ============================================================

model_names = list(all_predictions.keys())

n_plot_cols = 3
n_plot_rows = int(np.ceil(len(model_names) / n_plot_cols))

fig, axes = plt.subplots(
    n_plot_rows, n_plot_cols,
    figsize=(7 * n_plot_cols, 6.2 * n_plot_rows)
)

axes = np.atleast_1d(axes).ravel()

for ax, name in zip(axes, model_names):

    plot_actual_vs_predicted(
        ax, y_true, all_predictions[name],
        f"{name}\nR2 = {model_scores[name]['R2']:.3f}"
    )

for ax in axes[len(model_names):]:
    ax.axis("off")

show_plot("actual_vs_predicted_all_models")


# رسم: توزيع الأخطاء لكل نموذج

errors_df = pd.DataFrame({
    name: all_predictions[name] - y_true
    for name in model_names
})

plt.figure(figsize=(13, 7))
sns.boxplot(data=errors_df, orient="h", showfliers=False, color="#8172B3")
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction error = predicted - actual (GBP)")
plt.title("Error distribution of every model")
show_plot("error_distribution_all_models")


# ============================================================
# 31. ERROR ANALYSIS OF THE SELECTED MODEL (VALIDATION DATA)
# ============================================================

# best_name تم اختياره من بيانات التحقق في القسم 29
# التحليل هنا على بيانات التحقق حتى يبقى الاختبار نظيفاً

best_pred = all_val_predictions[best_name]

print("\nBest model by validation MAE:", best_name)

if {"brand", "age"}.issubset(X_val.columns):

    analysis_df = pd.DataFrame({
        "brand": X_val["brand"].to_numpy(),
        "age": X_val["age"].to_numpy(),
        "actual": y_val_true,
        "predicted": best_pred
    })

    analysis_df["abs_error"] = (analysis_df["actual"] - analysis_df["predicted"]).abs()
    analysis_df["pct_error"] = analysis_df["abs_error"] / analysis_df["actual"] * 100

    analysis_df["price_range"] = pd.qcut(
        analysis_df["actual"].rank(method="first"),
        q=5,
        labels=["cheapest 20%", "20-40%", "40-60%", "60-80%", "most expensive 20%"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(23, 6.5))

    analysis_df.groupby("brand")["abs_error"].mean().sort_values().plot(
        kind="barh", ax=axes[0], color="#4C72B0"
    )
    axes[0].set_title(f"{best_name}: validation MAE by brand (GBP)")

    age_error = (
        analysis_df[analysis_df["age"] <= 20]
        .groupby("age")["pct_error"].median()
    )
    axes[1].plot(age_error.index, age_error.values, marker="o", color="#C44E52")
    axes[1].set_xlabel("Car age")
    axes[1].set_ylabel("Median % error")
    axes[1].set_title("Median percentage error by car age")

    range_error = analysis_df.groupby(
        "price_range", observed=True
    )["pct_error"].median()
    axes[2].bar(range_error.index.astype(str), range_error.values, color="#55A868")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].set_ylabel("Median % error")
    axes[2].set_title("Median percentage error by price range")

    show_plot("error_analysis_best_model")


# ============================================================
# 32. FEATURE IMPORTANCE (PERMUTATION)
# ============================================================

classical_scores = scores_df.loc[
    [name for name in scores_df.index if name in fitted_models]
]

best_classical_name = classical_scores["Val MAE"].idxmin()

print("\nPermutation importance for:", best_classical_name)

sample_positions = np.random.default_rng(SEED).choice(
    len(X_val),
    size=min(3000, len(X_val)),
    replace=False
)

permutation_result = permutation_importance(
    fitted_models[best_classical_name],
    X_val.iloc[sample_positions],
    y_val.iloc[sample_positions],
    n_repeats=5,
    scoring="neg_mean_absolute_error",
    random_state=SEED,
    n_jobs=1
)

importance_df = pd.DataFrame({
    "feature": X_val.columns,
    "importance": permutation_result.importances_mean,
    "std": permutation_result.importances_std
}).sort_values("importance")

print(importance_df.sort_values("importance", ascending=False).to_string(index=False))

plt.figure(figsize=(11, 8))
plt.barh(
    importance_df["feature"], importance_df["importance"],
    xerr=importance_df["std"], color="#55A868"
)
plt.xlabel("Increase in MAE (GBP) when the column is shuffled")
plt.title(f"Permutation importance (validation data) - {best_classical_name}")
show_plot("permutation_importance")


# ============================================================
# 33. LEARNED EMBEDDINGS VISUALIZATION
# ============================================================

embedding_columns = [
    col for col in
    ["brand", "model", "transmission", "fuelType", "age_group", "engine_class"]
    if col in category_maps
]

if encoding_mode == "embedding" and embedding_columns:

    n_plot_cols = 3
    n_plot_rows = int(np.ceil(len(embedding_columns) / n_plot_cols))

    fig, axes = plt.subplots(
        n_plot_rows, n_plot_cols,
        figsize=(8 * n_plot_cols, 7 * n_plot_rows)
    )

    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, embedding_columns):

        mapping = category_maps[col]

        category_names = list(mapping.keys())
        category_ids = [mapping[name] for name in category_names]

        weights = (
            model.embeddings[col]
            .weight.detach().cpu().numpy()[category_ids]
        )

        if weights.shape[1] > 2:
            coords = PCA(n_components=2, random_state=SEED).fit_transform(weights)
        else:
            coords = weights[:, :2]

        median_price = (
            y_train.groupby(X_train[col].astype(str)).median()
            .reindex(category_names).to_numpy()
        )

        counts = (
            X_train[col].astype(str).value_counts()
            .reindex(category_names).to_numpy()
        )

        scatter = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=median_price, cmap="viridis", s=70
        )

        plt.colorbar(scatter, ax=ax, label="Median price in training data")

        for i in np.argsort(-counts)[:25]:
            ax.annotate(
                category_names[i], (coords[i, 0], coords[i, 1]),
                fontsize=8, xytext=(6, 4), textcoords="offset points"
            )

        ax.set_title(f"Learned embedding of '{col}' (2D)")

    for ax in axes[len(embedding_columns):]:
        ax.axis("off")

    show_plot("learned_embeddings")

else:

    print("\nEmbedding plots skipped (one-hot mode is active).")


# ============================================================
# 34. EMBEDDING VS ONE-HOT COMPARISON
# ============================================================

history_df = pd.DataFrame({
    "epoch": np.arange(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "val_loss": val_losses
})

history_df.to_csv(
    os.path.join(OUTPUT_DIR, f"nn_history_val_{encoding_mode}.csv"),
    index=False
)

pd.DataFrame(
    [{
        "mode": encoding_mode,
        "Val MAE": val_scores[nn_name]["MAE"],
        "Val R2": val_scores[nn_name]["R2"],
        **model_scores[nn_name]
    }]
).to_csv(
    os.path.join(OUTPUT_DIR, f"nn_metrics_val_{encoding_mode}.csv"),
    index=False
)

compare_modes = ["embedding", "one-hot"]

both_modes_ready = all(
    os.path.exists(os.path.join(OUTPUT_DIR, f"nn_history_val_{mode}.csv"))
    and os.path.exists(os.path.join(OUTPUT_DIR, f"nn_metrics_val_{mode}.csv"))
    for mode in compare_modes
)

if both_modes_ready:

    histories = {
        mode: pd.read_csv(os.path.join(OUTPUT_DIR, f"nn_history_val_{mode}.csv"))
        for mode in compare_modes
    }

    metrics_df = pd.concat([
        pd.read_csv(os.path.join(OUTPUT_DIR, f"nn_metrics_val_{mode}.csv"))
        for mode in compare_modes
    ]).set_index("mode")

    print("\n======================================")
    print("EMBEDDING vs ONE-HOT (Neural Network)")
    print("======================================")
    print(metrics_df[["Val MAE", "Val R2", "MAE", "RMSE", "R2", "MAPE %", "Train time (s)"]].round(4))

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    for mode, color in zip(compare_modes, ["#4C72B0", "#C44E52"]):

        axes[0].plot(
            histories[mode]["epoch"], histories[mode]["val_loss"],
            label=f"{mode} (validation)", color=color
        )

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation loss")
    axes[0].set_title("Validation loss: embedding vs one-hot")
    axes[0].legend()

    metrics_df["Val MAE"].plot(kind="bar", ax=axes[1], color=["#4C72B0", "#C44E52"])
    axes[1].set_title("MAE on validation data (lower is better)")
    axes[1].tick_params(axis="x", rotation=0)

    metrics_df["Val R2"].plot(kind="bar", ax=axes[2], color=["#4C72B0", "#C44E52"])
    axes[2].set_title("R2 on validation data (higher is better)")
    axes[2].tick_params(axis="x", rotation=0)

    show_plot("embedding_vs_onehot")

else:

    print(
        f"\nSaved results for '{encoding_mode}'. To see the difference, "
        "switch OPTION A / OPTION B in the encoding section and run again."
    )


# ============================================================
# 35. PREDICT A CUSTOM CAR
# ============================================================

# غيّر مواصفات السيارة هنا وشاهد تقدير كل نموذج

CUSTOM_CAR = {
    "brand": "bmw",
    "model": "3 Series",
    "year": 2016,
    "transmission": "Automatic",
    "mileage": 40000,
    "fuelType": "Diesel",
    "tax": 145,
    "mpg": 55.0,
    "engineSize": 2.0
}


def predict_with_nn(frame):

    # نفس خطوات التحويل المستخدمة في التدريب (تعتمد على encoding_mode)

    frame = frame[X_train.columns]

    numeric_part = num_scaler.transform(
        num_imputer.transform(
            frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
        )
    ).astype(np.float32)

    categorical_part = {}

    if encoding_mode == "embedding":

        for col in categorical_columns:

            categorical_part[col] = (
                frame[col].astype(str)
                .map(category_maps[col])
                .fillna(0)
                .astype(np.int64)
                .to_numpy()
            )

    else:

        onehot_part = onehot_encoder.transform(
            frame[categorical_columns]
            .astype("string").fillna("__MISSING__").astype(str)
        ).toarray().astype(np.float32)

        numeric_part = np.hstack([numeric_part, onehot_part])

    loader = DataLoader(
        CarPriceDataset(numeric_part, categorical_part),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    outputs = []

    model.eval()

    with torch.no_grad():

        for x_dict in loader:

            x_dict = {
                key: value.to(device)
                for key, value in x_dict.items()
            }

            outputs.extend(model(x_dict).cpu().numpy())

    return np.expm1(np.asarray(outputs, dtype=np.float64))


my_car = add_features(pd.DataFrame([CUSTOM_CAR]))[X_train.columns]

custom_predictions = {
    name: float(model_obj.predict(my_car)[0])
    for name, model_obj in fitted_models.items()
}

custom_predictions[nn_name] = float(predict_with_nn(my_car)[0])

custom_series = pd.Series(custom_predictions).sort_values()

print("\nCustom car:", CUSTOM_CAR)
print("\nPredicted price by each model:")
print(custom_series.round(0).to_string())

plt.figure(figsize=(11, 7))
plt.barh(
    custom_series.index, custom_series.values,
    color=[
        "#C44E52" if name.startswith("Neural Net") else "#4C72B0"
        for name in custom_series.index
    ]
)
plt.axvline(
    custom_series.median(), color="black", linestyle="--",
    label=f"Median = {custom_series.median():,.0f}"
)
plt.xlabel("Predicted price (GBP)")
plt.title("What does each model think this car is worth?")
plt.legend()
show_plot("custom_car_predictions")


# ============================================================
# 36. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({"Actual Price": y_true})

for name, values in all_predictions.items():
    predictions_df[name] = values

predictions_path = os.path.join(
    OUTPUT_DIR,
    f"car_price_predictions_{encoding_mode}.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print("\nPredictions saved successfully:")
print(predictions_path)


# ============================================================
# 37. SAVE MODEL AND PREPROCESSING OBJECTS
# ============================================================

checkpoint = {

    "model_state_dict": model.state_dict(),

    "numeric_columns": numeric_columns,

    "categorical_columns": categorical_columns,

    "category_maps": category_maps,

    "embedding_dimensions": embedding_dimensions,

    "num_imputer": num_imputer,

    "num_scaler": num_scaler,

    "target_column": target_column,

    "empty_columns": empty_columns,

    "constant_columns": constant_columns,

    "onehot_encoder": onehot_encoder,

    "encoding_mode": encoding_mode,

    "seed": SEED

}

model_path = os.path.join(
    OUTPUT_DIR,
    f"car_price_{encoding_mode}_model.pth"
)

# عند التحميل لاحقاً: torch.load(model_path, weights_only=False)

torch.save(
    checkpoint,
    model_path
)

print("\nModel saved to:")
print(model_path)

print("\nALL STEPS COMPLETED SUCCESSFULLY.")

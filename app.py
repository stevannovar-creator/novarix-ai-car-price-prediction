# ============================================================
# CAR VALUE APP  (Streamlit + Plotly)  —  النسخة الاحترافية
# التدفق: 1 الماركة ← 2 الموديل ← 3 المواصفات ← 4 صورة السيارة
#         ← 5 السعر المتوقع أسفل الصورة ← 6 معلومات السيارة ونتيجة النموذج
#
# التشغيل:
#   pip install streamlit plotly torch scikit-learn pandas numpy
#   streamlit run app.py
#
# خريطة الملف (ابحث عن رقم القسم للوصول السريع):
#   1) الإعدادات والثوابت
#   2) التصميم (CSS)
#   3) نموذج التنبؤ  ← مطابق لكود التدريب، لا تغيّره
#   4) البيانات (الماركات والموديلات)
#   5) صور السيارات (محلية ← ويكيبيديا)
#   6) مكوّنات HTML (مرحلة التجهيز، الصورة، البطاقة، الخطوات…)
#   7) الرسوم البيانية
#   8) أقسام الواجهة
#   9) نقطة التشغيل main()
# ============================================================
import base64
import datetime
import glob
import html
import json
import math
import os
import re
import unicodedata
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn


# ============================================================
# 1) الإعدادات والثوابت
# ============================================================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))   # مجلد ملفات CSV
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")                            # مجلد ملف .pth
IMAGES_DIR = os.path.join(DATA_DIR, "car_images")   # (اختياري) صور محلية: bmw_3_series_2009.jpg أو bmw_3_series.jpg
CHECKPOINT_NAME = "car_price_embedding_model.pth"

MODEL_REFERENCE_YEAR = 2020   # سنة جمع بيانات التدريب (مرجع للنموذج فقط، لا تُستخدم لحساب العمر)
LUXURY_BRANDS = ["mercedes", "bmw", "audi"]
BRAND_NAMES = {"merc": "mercedes", "hyundi": "hyundai", "vw": "volkswagen"}
WIKI_BRAND = {"mercedes": "Mercedes-Benz", "skoda": "Škoda", "bmw": "BMW", "vauxhall": "Vauxhall",
              "mg": "MG", "mini": "MINI", "seat": "SEAT", "citroen": "Citroën"}
SKIP_FILES = {"cclass", "focus", "unclean cclass", "unclean focus"}
MEDIANS = {"tax": 145.0, "mpg": 55.0, "engineSize": 1.6}

# قائمة احتياطية عند غياب ملفات CSV (القيمة = السعر الأساسي بآلاف الجنيهات)
FALLBACK_MODELS = {
    "audi": {"A1": 17, "A3": 24, "A4": 28, "A5": 33, "A6": 38, "Q3": 30, "Q5": 40},
    "bmw": {"1 Series": 22, "3 Series": 31, "5 Series": 40, "X1": 31, "X3": 40},
    "mercedes": {"A Class": 25, "C Class": 33, "E Class": 42, "GLA": 31},
    "ford": {"Fiesta": 14, "Focus": 19, "Kuga": 25},
    "hyundai": {"i10": 11, "i30": 18, "Tucson": 24},
    "skoda": {"Fabia": 13, "Octavia": 20, "Superb": 28},
    "toyota": {"Aygo": 10, "Yaris": 14, "Corolla": 20, "RAV4": 28},
    "vauxhall": {"Corsa": 13, "Astra": 18, "Mokka X": 19},
    "volkswagen": {"Polo": 15, "Golf": 21, "Passat": 28, "Tiguan": 29},
}

# أنواع السيارات: لتصفية قائمة الموديلات فقط (النموذج لم يُدرَّب عليها فلا تؤثر في السعر)
BODY_TYPES = {
    "Hatchback": "A1, A2, A3, RS3, S3, 1 Series, i3, A Class, B Class, Fiesta, Focus, Ka, Ka+, i10, i20, i30, "
                 "Ioniq, Amica, Getz, Accent, Fabia, Citigo, Scala, Rapid, Aygo, Yaris, Auris, Corolla, IQ, Prius, "
                 "Adam, Agila, Ampera, Astra, Corsa, Viva, Polo, Golf, Up",
    "Saloon": "A3, A4, A6, A8, RS4, S4, S8, 3 Series, 5 Series, 7 Series, M3, M5, C Class, E Class, S Class, "
              "CL Class, CLA Class, Mondeo, Octavia, Superb, Corolla, Avensis, Camry, Insignia, Passat, Arteon, "
              "Jetta, CC",
    "Estate": "A4, A6, RS4, RS6, 3 Series, 5 Series, C Class, E Class, Focus, Mondeo, i30, Octavia, Superb, "
              "Fabia, Avensis, Corolla, Astra, Insignia, Golf, Passat",
    "SUV": "Q2, Q3, Q5, Q7, Q8, SQ5, SQ7, X1, X2, X3, X4, X5, X6, X7, GLA Class, GLB Class, GLC Class, "
           "GLE Class, GLS Class, G Class, GL Class, M Class, X-CLASS, EcoSport, Kuga, Edge, Puma, Kona, Tucson, "
           "Santa Fe, IX20, IX35, Terracan, Kamiq, Karoq, Kodiaq, Yeti, Yeti Outdoor, C-HR, RAV4, Land Cruiser, "
           "Urban Cruiser, Hilux, Antara, Crossland X, Grandland X, Mokka, Mokka X, T-Cross, T-Roc, Tiguan, "
           "Tiguan Allspace, Touareg",
    "Coupe / Convertible": "A5, A7, RS5, RS7, S5, TT, R8, 2 Series, 4 Series, 6 Series, 8 Series, Z3, Z4, M2, M4, "
                           "M6, i8, CLK, CLS Class, SL CLASS, SLK, Mustang, GT86, Supra, Cascada, GTC, Tigra, "
                           "Eos, Scirocco, Beetle",
    "MPV / Van": "2 Series, B Class, R Class, V Class, B-MAX, C-MAX, Grand C-MAX, S-MAX, Galaxy, Fusion, "
                 "Tourneo Connect, Tourneo Custom, Transit Tourneo, I800, Roomster, Verso, Verso-S, PROACE VERSO, "
                 "Meriva, Zafira, Zafira Tourer, Combo Life, Vivaro, Touran, Sharan, Caddy, Caddy Life, "
                 "Caddy Maxi, Caddy Maxi Life, California, Caravelle, Shuttle",
}
# ماركات إضافية ليست ضمن بيانات التدريب: تظهر للتصفح، وسعرها تقريبي جداً
EXTRA_MODELS = {
    "fiat": {
        "Hatchback": "500, Panda, Punto, Tipo, Bravo",
        "Coupe / Convertible": "500C, 124 Spider",
        "SUV": "500X",
        "MPV / Van": "500L, Doblo, Qubo",
        "Saloon": "Linea",
        "Estate": "Tipo Estate",
    },
    "kia": {
        "Hatchback": "Picanto, Rio, Ceed",
        "SUV": "Sportage, Sorento, Stonic, Niro",
        "MPV / Van": "Venga, Carens",
        "Saloon": "Optima",
        "Coupe / Convertible": "Stinger",
    },
    "nissan": {
        "Hatchback": "Micra, Note, Leaf, Pulsar",
        "SUV": "Juke, Qashqai, X-Trail",
        "Coupe / Convertible": "370Z, GT-R",
    },
    "honda": {
        "Hatchback": "Jazz, Civic",
        "Saloon": "Accord",
        "SUV": "CR-V, HR-V",
    },
    "peugeot": {
        "Hatchback": "108, 208, 308",
        "SUV": "2008, 3008, 5008",
        "Saloon": "508",
        "MPV / Van": "Partner, Rifter",
    },
    "renault": {
        "Hatchback": "Twingo, Clio, Megane, Zoe",
        "SUV": "Captur, Kadjar, Koleos",
        "MPV / Van": "Scenic, Kangoo",
    },
    "citroen": {
        "Hatchback": "C1, C3, C4",
        "SUV": "C3 Aircross, C5 Aircross",
        "MPV / Van": "Berlingo, C4 Picasso",
        "Saloon": "C5",
    },
    "mazda": {
        "Hatchback": "Mazda2, Mazda3",
        "Saloon": "Mazda6",
        "SUV": "CX-3, CX-5, CX-30",
        "Coupe / Convertible": "MX-5",
    },
    "volvo": {
        "Hatchback": "V40",
        "Saloon": "S60, S90",
        "Estate": "V60, V90",
        "SUV": "XC40, XC60, XC90",
    },
    "land rover": {
        "SUV": "Defender, Discovery, Discovery Sport, Freelander, Range Rover, Range Rover Sport, Range Rover Evoque, Range Rover Velar",
    },
    "jaguar": {
        "Saloon": "XE, XF, XJ",
        "SUV": "E-Pace, F-Pace, I-Pace",
        "Coupe / Convertible": "F-Type",
    },
    "mini": {
        "Hatchback": "Hatch, Clubman",
        "SUV": "Countryman",
        "Coupe / Convertible": "Convertible, Coupe",
    },
    "seat": {
        "Hatchback": "Mii, Ibiza, Leon",
        "SUV": "Arona, Ateca, Tarraco",
        "MPV / Van": "Alhambra",
        "Saloon": "Toledo",
    },
    "suzuki": {
        "Hatchback": "Alto, Celerio, Swift, Baleno, Ignis",
        "SUV": "Vitara, S-Cross, Jimny",
    },
    "mitsubishi": {
        "Hatchback": "Mirage",
        "SUV": "ASX, Outlander, Eclipse Cross, Shogun, L200",
    },
    "dacia": {
        "Hatchback": "Sandero",
        "SUV": "Duster",
        "Estate": "Logan MCV",
    },
    "lexus": {
        "Hatchback": "CT",
        "Saloon": "IS, ES, LS",
        "SUV": "UX, NX, RX",
        "Coupe / Convertible": "RC, LC",
    },
    "porsche": {
        "Coupe / Convertible": "911, Boxster, Cayman",
        "Saloon": "Panamera, Taycan",
        "SUV": "Macan, Cayenne",
    },
    "tesla": {
        "Saloon": "Model 3, Model S",
        "SUV": "Model X, Model Y",
    },
    "jeep": {
        "SUV": "Renegade, Compass, Cherokee, Grand Cherokee, Wrangler",
    },
    "chevrolet": {
        "Hatchback": "Spark, Aveo",
        "Saloon": "Cruze",
        "SUV": "Captiva, Trax",
        "Coupe / Convertible": "Camaro, Corvette",
        "MPV / Van": "Orlando",
    },
    "subaru": {
        "Hatchback": "Impreza",
        "SUV": "XV, Forester",
        "Estate": "Outback, Levorg",
        "Coupe / Convertible": "BRZ",
    },
    "alfa romeo": {
        "Hatchback": "MiTo, Giulietta",
        "Saloon": "Giulia",
        "SUV": "Stelvio",
    },
    "mg": {
        "Hatchback": "MG3",
        "SUV": "ZS, HS",
        "Estate": "MG5",
    },
}
OTHER_TYPE = "Other"
OLDEST_YEAR = 1998

# أي الحقول المُدخلة تعتمد عليها كل ميزة (تُستخدم في بطاقات الإحصاء أسفل الصفحة)
NUMERIC_FEATURE_INPUTS = {
    "mileage": ["mileage"], "tax": ["tax"], "mpg": ["mpg"], "engineSize": ["engineSize"], "age": ["year"],
    "mileage_per_year": ["mileage", "year"], "log_mileage": ["mileage"], "age_squared": ["year"],
    "mpg_per_engine": ["mpg", "engineSize"], "tax_per_engine": ["tax", "engineSize"],
    "is_luxury_brand": ["brand"], "high_mileage_flag": ["mileage", "year"],
}
CATEGORICAL_FEATURE_INPUTS = {
    "brand": ["brand"], "model": ["model"], "transmission": ["transmission"], "fuelType": ["fuelType"],
    "age_group": ["year"], "engine_class": ["engineSize"],
}

# البحث عن الصور عبر الإنترنت
WIKI_API = "https://en.wikipedia.org/w/api.php"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"   # صور مصنّفة غالباً بسنة السيارة
SKIP_PHOTO_WORDS = ("interior", "dashboard", "engine", "rear", "badge", "logo", "cockpit", "boot", "seat ")
HTTP_HEADERS = {"User-Agent": "CarValueApp/1.0 (streamlit)"}
SEARCH_TIMEOUT_S = 6
DOWNLOAD_TIMEOUT_S = 8
MAX_IMAGE_BYTES = 4_000_000


# ---------- الزمن: السنة الحالية وعمر السيارة ----------
def current_year():
    """السنة الحالية من ساعة النظام (تُقرأ عند كل استدعاء، فلا حاجة لتعديلها يدوياً)."""
    return datetime.date.today().year


def car_age(year):
    """عمر السيارة بالسنوات نسبةً إلى السنة الحالية. يقبل رقماً أو عمود pandas، ولا يقل عن صفر."""
    return np.maximum(current_year() - year, 0)


def years_since_training():
    """الفارق الزمني بين سنة بيانات النموذج والسنة الحالية."""
    return max(current_year() - MODEL_REFERENCE_YEAR, 0)


# ============================================================
# 2) التصميم (CSS) — أسود وأحمر
# ============================================================
APP_CSS = """
<style>
/* ---------- تكبير عناصر Streamlit (الخط الأساسي) ---------- */
html{font-size:20px!important}
.pricebox small.warn{color:#ff7a45}
/* ---------- الصفحة العامة ---------- */
.stApp{background:radial-gradient(900px 400px at 85% 0%,#4a0a14 0%,#07070b 60%);color:#f5f5f8}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1500px;padding-top:2rem}
h1.hero{font-size:clamp(39px,4.6vw,62px);font-weight:800;line-height:1.1;margin:4px 0 6px}
.sub{color:#9b9bab;max-width:620px;margin-bottom:14px}

/* ---------- شريط الخطوات ---------- */
.steps{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 22px}
.steps .s{padding:7px 14px;border:1px solid #2a1219;border-radius:99px;background:#0d0d14;color:#6f6f80;font-size:17px}
.steps .s.done{border-color:#ff2a3d;color:#fff;background:#2a0a11}
.steps .s.done:before{content:"✓ ";color:#ff2a3d}

/* ---------- بطاقة السيارة ---------- */
.vis{border:1px solid #4a1018;border-radius:20px;padding:12px;background:#0a0a10;text-align:center;
     overflow:hidden;box-shadow:0 24px 60px -34px #ff2a3d66}
.vis .nm{font-weight:700;font-size:23px;margin:12px 0 4px}
.vis i{font-style:normal;font-size:14px;padding:3px 9px;margin:3px;border-radius:99px;background:#1b1b26;
       color:#cfcfdc;display:inline-block}
.vis .src{color:#6f6f80;font-size:13px;margin-top:6px;min-height:12px}
.pricebox{margin-top:12px;padding:14px 8px 10px;border-top:1px solid #2a1219}
.pricebox span{color:#9b9bab;font-size:16px}
.price{font-size:clamp(52px,6vw,78px);font-weight:800;color:#ff2a3d;text-shadow:0 0 24px #ff2a3d66;line-height:1.05}
.pricebox small{color:#9b9bab;display:block;margin-top:4px}

/* ---------- مساحة عرض الصورة (Stage) ---------- */
.stage{box-sizing:border-box;position:relative;width:100%;aspect-ratio:16/10;border-radius:14px;overflow:hidden;isolation:isolate;
       background:linear-gradient(135deg,#0c0c13 0%,#17070b 100%);border:1px solid #1d0d12}

/* حالة الانتظار قبل اختيار سيارة / عدم توفر صورة */
.stage.idle,.stage.missing{display:flex;flex-direction:column;align-items:center;justify-content:center;
       gap:6px;padding:18px;background:radial-gradient(70% 70% at 50% 40%,#2a0a11 0%,#0c0c13 75%)}
.stage .stage-icon{width:44px;height:44px;color:#ff2a3d;opacity:.85;margin-bottom:6px;
       filter:drop-shadow(0 0 14px #ff2a3d66)}
.stage .stage-title{font-weight:700;font-size:20px;color:#f5f5f8}
.stage .stage-hint{font-size:16px;color:#8b8b9c;max-width:320px;line-height:1.5}
.stage .stage-hint code{background:#1b1b26;border-radius:6px;padding:1px 6px;color:#ffb3ba;font-size:14px}

/* مرحلة التجهيز: توهّج متحرك + لمعان + شريط تقدم */
.stage.gen .blob{position:absolute;border-radius:50%;filter:blur(40px);will-change:transform}
.stage.gen .b1{width:48%;height:62%;left:-8%;top:-12%;background:#ff2a3d;opacity:.55;
       animation:drift1 7s ease-in-out infinite alternate}
.stage.gen .b2{width:42%;height:58%;right:-10%;bottom:-14%;background:#7a0f1d;opacity:.8;
       animation:drift2 9s ease-in-out infinite alternate}
.stage.gen .b3{width:30%;height:40%;left:36%;top:30%;background:#ff7a45;opacity:.28;
       animation:drift3 6s ease-in-out infinite alternate}
.stage.gen .vignette{position:absolute;inset:0;background:radial-gradient(120% 120% at 50% 45%,transparent 35%,#05050aaa 100%)}
.stage .sheen{position:absolute;inset:0;pointer-events:none;transform:translateX(-100%);
       background:linear-gradient(105deg,transparent 35%,rgba(255,255,255,.12) 50%,transparent 65%);
       animation:sweep 2.3s ease-in-out infinite}
.stage.gen .bar{position:absolute;left:0;bottom:0;height:3px;width:42%;
       background:linear-gradient(90deg,transparent,#ff2a3d,transparent);animation:slide 1.7s ease-in-out infinite}
.stage.gen .status{position:absolute;left:0;right:0;bottom:16px;display:flex;justify-content:center}
.stage.gen .pill{display:inline-flex;align-items:center;gap:10px;padding:7px 16px;border-radius:99px;
       background:rgba(10,10,16,.62);border:1px solid #ff2a3d44;backdrop-filter:blur(8px);
       -webkit-backdrop-filter:blur(8px);font-size:16px;color:#f1f1f6}
.stage.gen .dot{width:8px;height:8px;border-radius:50%;background:#ff2a3d;box-shadow:0 0 10px #ff2a3d;
       animation:pulse 1.2s ease-in-out infinite}
.stage.gen .msgs{position:relative;display:inline-block;height:22px;min-width:270px;text-align:left}
.stage.gen .m{position:absolute;left:0;top:0;white-space:nowrap;opacity:0;animation:msg 7.5s infinite}
.stage.gen .m:nth-child(2){animation-delay:2.5s}
.stage.gen .m:nth-child(3){animation-delay:5s}

/* الصورة الحقيقية: تظهر من التمويه إلى الوضوح مع لمعة عبور واحدة */
.stage.ready img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center;
       display:block;animation:reveal 1.1s cubic-bezier(.2,.7,.2,1) both}
.stage.ready .sheen{background:linear-gradient(105deg,transparent 35%,rgba(255,255,255,.22) 50%,transparent 65%);
       animation:sweep 1.2s ease-out .2s 1 both}

@keyframes drift1{to{transform:translate(38%,28%) scale(1.15)}}
@keyframes drift2{to{transform:translate(-42%,-24%) scale(1.2)}}
@keyframes drift3{to{transform:translate(-30%,22%) scale(.8)}}
@keyframes sweep{to{transform:translateX(100%)}}
@keyframes slide{0%{transform:translateX(-100%)}100%{transform:translateX(240%)}}
@keyframes pulse{0%,100%{opacity:.4;transform:scale(.85)}50%{opacity:1;transform:scale(1.1)}}
@keyframes msg{0%{opacity:0;transform:translateY(6px)}6%,30%{opacity:1;transform:none}
               36%,100%{opacity:0;transform:translateY(-6px)}}
@keyframes reveal{from{opacity:0;filter:blur(22px) saturate(1.5);transform:scale(1.08)}
                  to{opacity:1;filter:blur(0) saturate(1);transform:scale(1)}}
@media (prefers-reduced-motion:reduce){
  .stage *,.stage.ready img{animation-duration:.01ms!important;animation-iteration-count:1!important}
}

/* ---------- المواصفات والإحصاءات والملاحظات ---------- */
.spec{border:1px solid #2a1219;border-radius:12px;padding:10px 12px;background:#12121b;margin-bottom:10px}
.spec span{color:#9b9bab;font-size:16px;display:block}.spec b{font-size:21px}
.spec em{font-style:normal;font-size:13px;color:#ff7a45;margin-left:6px}
.stat{border:1px solid #4a1018;border-radius:12px;padding:12px;background:#12121b}
.stat b{font-size:31px;color:#ff2a3d}.stat span{color:#9b9bab;font-size:16px;display:block}
.note{border-left:3px solid #ff2a3d;padding:6px 12px;margin:8px 0;background:#12121b;border-radius:0 8px 8px 0;font-size:18px}
</style>
"""


def inject_styles():
    st.markdown(APP_CSS, unsafe_allow_html=True)


# ============================================================
# 3) نموذج التنبؤ — هندسة الميزات + الشبكة العصبية
#    (أسماء الأعمدة وترتيبها والتقسيمات مطابقة لكود التدريب — لا تغيّرها.
#     العمر وحده يُحسب من السنة الحالية)
# ============================================================
def add_features(frame):
    frame = frame.copy()
    frame["age"] = car_age(frame["year"])
    frame["mileage_per_year"] = frame["mileage"] / (frame["age"] + 1)
    frame["log_mileage"] = np.log1p(frame["mileage"])
    frame["age_squared"] = frame["age"] ** 2
    frame["mpg_per_engine"] = frame["mpg"] / frame["engineSize"]
    frame["tax_per_engine"] = frame["tax"] / frame["engineSize"]
    frame["is_luxury_brand"] = frame["brand"].isin(LUXURY_BRANDS).astype(int)
    frame["high_mileage_flag"] = (frame["mileage_per_year"] > 10000).astype(int)
    frame["age_group"] = pd.cut(frame["age"], bins=[-1, 2, 5, 9, 1000],
                                labels=["0-2 years", "3-5 years", "6-9 years", "10+ years"]).astype(str)
    frame["engine_class"] = pd.cut(frame["engineSize"], bins=[0, 1.2, 2.0, 3.0, 100],
                                   labels=["small", "medium", "large", "very_large"]).astype(str)
    return frame.drop(columns=["year"])


class CarPriceModel(nn.Module):
    def __init__(self, category_maps, embedding_dimensions, num_numeric_features):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(len(m) + 1, embedding_dimensions[col], padding_idx=0)
            for col, m in category_maps.items()})
        input_size = num_numeric_features + sum(embedding_dimensions[c] for c in category_maps)
        self.network = nn.Sequential(
            nn.Linear(input_size, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        feats = [x["numeric"]] + [emb(x[c]) for c, emb in self.embeddings.items()]
        return self.network(torch.cat(feats, dim=1)).squeeze(1)


def load_artifacts():
    """تعيد (checkpoint, network) أو (None, None) إن لم يوجد ملف النموذج."""
    path = os.path.join(OUTPUT_DIR, CHECKPOINT_NAME)
    if not os.path.isfile(path):
        return None, None          # لا تُخزَّن هذه النتيجة في الكاش
    return _load_checkpoint(path, os.path.getmtime(path))


@st.cache_resource
def _load_checkpoint(path, modified):
    """تحميل ملف .pth مرة واحدة، ويُعاد التحميل إذا تغيّر الملف."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    maps = ck["category_maps"]
    dims = ck.get("embedding_dimensions") or {
        c: min(50, max(2, int(math.ceil(math.sqrt(len(m) + 1))))) for c, m in maps.items()}
    n_num = len(ck["numeric_columns"])
    if ck["encoding_mode"] == "one-hot":
        n_num += sum(len(c) for c in ck["onehot_encoder"].categories_)
    if ck["encoding_mode"] == "one-hot":
        ck["onehot_encoder"].handle_unknown = "ignore"   # قيمة جديدة = أصفار، ولا يتغير ترميز المعروف
    net = CarPriceModel(maps, dims, n_num)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    return ck, net


def known_categories():
    ck, _ = load_artifacts()
    if ck is None:
        return {}
    if ck["encoding_mode"] == "one-hot":
        return {c: set(cats) for c, cats in zip(ck["categorical_columns"], ck["onehot_encoder"].categories_)}
    return {c: set(m) for c, m in ck["category_maps"].items()}


def fallback_price(row):
    """معادلة تقريبية تُستخدم فقط عند غياب ملف النموذج."""
    base = FALLBACK_MODELS.get(row["brand"], {}).get(row["model"], 20) * 1000
    age = car_age(row["year"])
    v = base * (0.12 + 0.88 * math.exp(-0.17 * age))
    v *= min(1.15, max(0.7, 1 - 0.0000035 * (row["mileage"] - 8000 * age)))
    v *= 1 + 0.12 * (row["engineSize"] - 1.6)
    v *= {"Petrol": .97, "Diesel": 1.0, "Hybrid": 1.12}.get(row["fuelType"], 1)
    v *= {"Automatic": 1.05, "Semi-Auto": 1.03}.get(row["transmission"], 1)
    return max(800.0, v)


def predict(df):
    ck, net = load_artifacts()
    if net is None:
        return np.array([fallback_price(r) for r in df.to_dict("records")])
    f = add_features(df)
    num = ck["num_scaler"].transform(
        ck["num_imputer"].transform(f[ck["numeric_columns"]].replace([np.inf, -np.inf], np.nan))
    ).astype(np.float32)
    cat = {}
    if ck["encoding_mode"] == "embedding":
        for c in ck["categorical_columns"]:
            cat[c] = torch.tensor(f[c].astype(str).map(ck["category_maps"][c]).fillna(0).astype(np.int64).to_numpy())
    else:
        oh = ck["onehot_encoder"].transform(
            f[ck["categorical_columns"]].astype("string").fillna("__MISSING__").astype(str)
        ).toarray().astype(np.float32)
        num = np.hstack([num, oh])
    with torch.no_grad():
        out = net({"numeric": torch.tensor(num), **cat}).numpy()
    return np.expm1(out.astype(np.float64))


# ============================================================
# 4) البيانات — الماركات والموديلات
# ============================================================
@st.cache_data
def models_by_brand():
    result = {}
    for f in glob.glob(os.path.join(DATA_DIR, "*.csv")):
        name = os.path.splitext(os.path.basename(f))[0].lower()
        if name in SKIP_FILES:
            continue
        brand = BRAND_NAMES.get(name, name)
        try:
            col = pd.read_csv(f, usecols=lambda c: c.strip() == "model")
            result[brand] = sorted(col.iloc[:, 0].str.strip().dropna().unique())
        except Exception:
            pass
    return result or {b: list(m) for b, m in FALLBACK_MODELS.items()}


def split_names(names):
    return [n.strip() for n in names.split(",")]


def all_brands():
    """ماركات ملفاتك أولاً، ثم تُضاف الماركات الناقصة."""
    brands = dict(models_by_brand())
    for brand, types in EXTRA_MODELS.items():
        brands.setdefault(brand, sorted({n for names in types.values() for n in split_names(names)}))
    return brands


def brand_is_trained(brand):
    """هل تعلّم النموذج أسعار هذه الماركة؟"""
    if load_artifacts()[0] is None:
        return brand not in EXTRA_MODELS
    return brand in known_categories().get("brand", {brand})


def body_types(model, brand=None):
    """أنواع هياكل الموديل (قد يكون له أكثر من نوع)."""
    name = model.strip().lower()
    table = EXTRA_MODELS.get(brand, BODY_TYPES)
    found = [t for t, names in table.items() if name in [n.lower() for n in split_names(names)]]
    return found or [OTHER_TYPE]


# ============================================================
# 5) صور السيارات حسب سنة الصنع:
#    محلية للسنة ← Commons لنفس السنة ← سنة مجاورة ← صورة عامة (مع تنبيه)
#    الصور تُنزَّل في الخادم وتُدمج (base64) كي يكون الانتقال من
#    مرحلة التجهيز إلى الصورة الحقيقية فورياً وسلساً بلا وميض.
# ============================================================
def image_key(brand, model, year=None):
    """اسم الملف المحلي المتوقع بدون الامتداد، مثل: bmw_3_series_2009 أو bmw_3_series"""
    key = f"{brand}_{model}".lower().replace(" ", "_")
    return f"{key}_{year}" if year else key


def _local_image(brand, model, year=None):
    key = image_key(brand, model, year)
    for ext in ("jpg", "jpeg", "png", "webp"):
        path = os.path.join(IMAGES_DIR, f"{key}.{ext}")
        if os.path.exists(path):
            mime = "jpeg" if ext == "jpg" else ext
            with open(path, "rb") as fh:
                return f"data:image/{mime};base64," + base64.b64encode(fh.read()).decode()
    return None


def _plain(text):
    """حروف صغيرة بلا علامات أو رموز، لمقارنة أسماء الملفات (Škoda → skoda)."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _model_pattern(model):
    """نمط اسم الموديل داخل عنوان الصورة (مثلاً 3 Series تظهر عادةً بصيغة 320d)."""
    name = _plain(model)
    series = re.fullmatch(r"(\d) series", name)
    if series:
        n = series.group(1)
        return rf"\b({n} series|{n}\d\d[a-z]*)\b", [f"{n} Series", f"{n}20"]
    mercedes = re.fullmatch(r"([a-z]) class", name)
    if mercedes:
        c = mercedes.group(1)
        return rf"\b({c} class|{c} ?\d\d\d[a-z]*)\b", [f"{c.upper()} Class", f"{c.upper()}220"]
    return rf"\b{name.replace(' ', ' ?')}\b", [model]


def _commons_thumbnail(brand, model, year):
    """صورة يبدأ اسمها بسنة الصنع المطلوبة، مثل '2009 Ford Focus.jpg'، أو None."""
    maker = WIKI_BRAND.get(brand, brand.title())
    pattern, terms = _model_pattern(model)
    brand_words = [_plain(maker).split()[0]] + (["vw"] if brand == "volkswagen" else [])
    for term in terms:
        url = COMMONS_API + "?" + urllib.parse.urlencode({
            "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{year} {maker} {term}",
            "gsrnamespace": 6, "gsrlimit": 30, "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 900})
        for page in _search_pages(url):
            title = _plain(page.get("title", "").removeprefix("File:").rsplit(".", 1)[0])
            info = (page.get("imageinfo") or [{}])[0]
            # السنة في أول الاسم فقط: التواريخ داخل الاسم هي غالباً تاريخ التصوير لا سنة السيارة
            if (title.startswith(f"{year} ")
                    and any(w in title.split() for w in brand_words)
                    and re.search(pattern, title[5:])
                    and not any(w in title for w in SKIP_PHOTO_WORDS)
                    and info.get("mime") in ("image/jpeg", "image/png", "image/webp")
                    and info.get("thumburl")):
                return info["thumburl"]
    return None


def _search_pages(url):
    """نتائج بحث MediaWiki مرتبة حسب الصلة. ترفع ConnectionError عند فشل الشبكة."""
    try:
        request = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(request, timeout=SEARCH_TIMEOUT_S) as response:
            pages = json.load(response).get("query", {}).get("pages", {})
    except Exception as exc:
        raise ConnectionError("Image search unavailable") from exc
    return sorted(pages.values(), key=lambda p: p.get("index", 99))


def _wikipedia_thumbnail(brand, model):
    """رابط أول صورة مصغّرة مناسبة، أو None إن لم توجد. ترفع ConnectionError عند فشل الشبكة."""
    query = f"{WIKI_BRAND.get(brand, brand.title())} {model} car"
    url = WIKI_API + "?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 4,
        "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 900})
    for page in _search_pages(url):
        if "thumbnail" in page:
            return page["thumbnail"]["source"]
    return None


def _download_as_data_uri(url):
    """تنزيل الصورة وتحويلها إلى data URI. عند الفشل يُعاد الرابط المباشر كحل بديل."""
    try:
        request = urllib.request.Request(url, headers=HTTP_HEADERS)
        with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
            mime = response.headers.get_content_type()
            data = response.read(MAX_IMAGE_BYTES + 1)
        if not mime.startswith("image/") or len(data) > MAX_IMAGE_BYTES:
            return url
        return f"data:{mime};base64," + base64.b64encode(data).decode()
    except Exception:
        return url


@st.cache_data(show_spinner=False, ttl=86400)
def _lookup_car_image(brand, model, year=None):
    """(المصدر، الاعتماد). (None, None) = لا توجد صورة. أخطاء الشبكة لا تُخزَّن في الكاش."""
    if year:
        local = _local_image(brand, model, year)
        if local:
            return local, f"Local image ({year})"
        for y in (year, year - 1, year + 1):
            if y > current_year():
                continue
            thumbnail = _commons_thumbnail(brand, model, y)
            if thumbnail:
                note = f"{y}" if y == year else f"{y}, closest to {year}"
                return _download_as_data_uri(thumbnail), f"Image: Wikimedia Commons ({note})"
    warning = f" · general model photo, may not match {year}" if year else ""
    local = _local_image(brand, model)
    if local:
        return local, "Local image" + warning
    thumbnail = _wikipedia_thumbnail(brand, model)
    if thumbnail:
        return _download_as_data_uri(thumbnail), "Image: Wikipedia" + warning
    return None, None


def resolve_car_image(brand, model, year=None):
    """تعيد (src, credit, status) حيث status ∈ {found, missing, offline}."""
    try:
        src, credit = _lookup_car_image(brand, model, year)
    except ConnectionError:
        local = _local_image(brand, model)
        if local:
            return local, "Local image (general)", "found"
        return None, None, "offline"
    return (src, credit, "found") if src else (None, None, "missing")


# ============================================================
# 6) مكوّنات HTML
#    ملاحظة: يُبنى كل HTML في سطر واحد بلا فراغات بادئة، لأن
#    Markdown يعتبر السطر المُزاح كتلة كود.
# ============================================================
ICON_IMAGE = ('<svg class="stage-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" '
              'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="3"/>'
              '<circle cx="9" cy="10" r="1.6"/><path d="M3 17l5-4 4 3 3-2 6 4"/></svg>')


def stage_idle():
    """قبل اختيار الماركة والموديل."""
    return ('<div class="stage idle">' + ICON_IMAGE +
            '<div class="stage-title">Your car photo appears here</div>'
            '<div class="stage-hint">Choose a manufacturer and a model to begin.</div></div>')


def stage_generating():
    """مرحلة التجهيز: تستمر أثناء البحث عن الصورة وتحميلها."""
    return ('<div class="stage gen" role="status" aria-live="polite">'
            '<span class="blob b1"></span><span class="blob b2"></span><span class="blob b3"></span>'
            '<span class="vignette"></span><span class="sheen"></span>'
            '<div class="status"><span class="pill"><span class="dot"></span><span class="msgs">'
            '<span class="m">Searching for the car photo…</span>'
            '<span class="m">Preparing the canvas…</span>'
            '<span class="m">Adding the finishing touches…</span>'
            '</span></span></div><span class="bar"></span></div>')


def stage_ready(src, alt):
    """الصورة الحقيقية مع حركة الظهور (تمويه ← وضوح + لمعة)."""
    return ('<div class="stage ready">'
            f'<img src="{html.escape(src, quote=True)}" alt="{html.escape(alt, quote=True)}" '
            'referrerpolicy="no-referrer"/><span class="sheen"></span></div>')


def stage_missing(brand, model, year=None, offline=False):
    """رسالة أنيقة عند عدم توفر صورة حقيقية (بدون أي رسم بديل)."""
    if offline:
        title = "Couldn’t reach the image service"
        hint = "Check your connection, then change any field to try again."
    else:
        title = "No real photo found for this model"
        hint = (f"Add your own as <code>{html.escape(image_key(brand, model, year))}.jpg</code> "
                "in the car_images folder and it will appear here.")
    return ('<div class="stage missing">' + ICON_IMAGE +
            f'<div class="stage-title">{title}</div><div class="stage-hint">{hint}</div></div>')


def price_block(estimate, missing, trained=True):
    if estimate:
        price = estimate[1]
        if not trained:
            return (f'<span>Rough guess only</span><div class="price">£{price:,.0f}</div>'
                    '<small class="warn">The model was not trained on this manufacturer, '
                    'so do not rely on this price.</small>')
        return (f'<span>Estimated listed price</span><div class="price">£{price:,.0f}</div>'
                f'<small>Likely range £{price * .91:,.0f} – £{price * 1.09:,.0f}</small>')
    return ('<span>Estimated listed price</span><div class="price">£—</div>'
            f'<small>Waiting for: {", ".join(missing)}</small>')


def vehicle_card(stage, brand, model, tags, credit, price_html):
    name = f'{html.escape((brand or "Select a car").upper())} {html.escape(model or "")}'
    chips = "".join(f"<i>{html.escape(str(t))}</i>" for t in tags if t)
    return (f'<div class="vis">{stage}<div class="nm">{name}</div>{chips}'
            f'<div class="src">{html.escape(credit or "")}</div>'
            f'<div class="pricebox">{price_html}</div></div>')


def progress_html(flags):
    names = ["Manufacturer", "Model", "Specifications", "Car image", "Expected price", "Details & result"]
    return '<div class="steps">' + "".join(
        f'<div class="s {"done" if done else ""}">{name}</div>' for name, done in zip(names, flags)) + "</div>"


def default_badge(value):
    """وسم 'default' للقيم التي لم يُدخلها المستخدم."""
    return "" if value is not None and value != "" else "<em>default</em>"


# ============================================================
# 7) الرسوم البيانية
# ============================================================
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def style(fig, h=440):
    fig.update_layout(template="plotly_dark", height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(color="#cfcfdc", size=18),
                      xaxis=dict(gridcolor="#1f1f2b"), yaxis=dict(gridcolor="#1f1f2b", tickprefix="£"))
    return fig


def gauge_chart(price):
    top = max(30000, price * 1.5)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=price, number=dict(prefix="£", valueformat=",.0f", font=dict(color="#ff2a3d")),
        gauge=dict(axis=dict(range=[0, top]), bar=dict(color="#ff2a3d"), bgcolor="#12121b", borderwidth=0,
                   steps=[dict(range=[price * .91, price * 1.09], color="#5a0a14")])))
    return style(fig, 340).update_layout(yaxis=dict(visible=False))


def depreciation_chart(base, price):
    now, age = current_year(), int(car_age(base["year"]))
    ages = list(range(0, max(16, age) + 1))
    mpy = base["mileage"] / max(age, 1)
    values = predict(pd.DataFrame([{**base, "year": now - a, "mileage": mpy * a} for a in ages]))
    fig = go.Figure(go.Scatter(x=ages, y=values, mode="lines", line=dict(color="#ff2a3d", width=4, shape="spline"),
                               fill="tozeroy", fillcolor="rgba(255,42,61,.18)",
                               hovertemplate="Age %{x}y: £%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[age], y=[price], mode="markers+text", text=["Your car"],
                             textposition="top right", showlegend=False,
                             marker=dict(size=14, color="#fff", line=dict(color="#ff2a3d", width=3))))
    fig.update_layout(title="Value over the years", showlegend=False)
    return style(fig).update_xaxes(title="Car age (years)")


def mileage_chart(base, price):
    miles = np.linspace(0, 150000, 31)
    values = predict(pd.DataFrame([{**base, "mileage": m} for m in miles]))
    fig = go.Figure(go.Scatter(x=miles, y=values, mode="lines", line=dict(color="#ff7a45", width=4, shape="spline"),
                               hovertemplate="%{x:,.0f} mi: £%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[base["mileage"]], y=[price], mode="markers", showlegend=False,
                             marker=dict(size=14, color="#fff", line=dict(color="#ff7a45", width=3))))
    fig.update_layout(title="What if the mileage changes?", showlegend=False)
    return style(fig).update_xaxes(title="Mileage (miles)")


# ============================================================
# 8) أقسام الواجهة
# ============================================================
def render_header():
    st.markdown('<h1 class="hero">Discover your car’s true value</h1>'
                '<p class="sub">Choose the manufacturer and model, add the specifications, and get an AI-powered '
                'price estimate with the full reasoning behind it.</p>', unsafe_allow_html=True)


def render_inputs(brands):
    """الخطوات 1–3: تعيد قاموساً بالقيم المُدخلة (None = لم تُحدَّد)."""
    st.subheader("Vehicle details")
    brand = st.selectbox("1 · Manufacturer", sorted(brands), index=None, placeholder="Choose a manufacturer",
                         format_func=lambda b: WIKI_BRAND.get(b, b.title()))
    models = brands.get(brand, []) if brand else []
    available = [t for t in [*BODY_TYPES, OTHER_TYPE] if any(t in body_types(m, brand) for m in models)]
    car_type = st.selectbox("Car type (optional)", available, index=None, key=f"type_{brand}",
                            placeholder="All types", disabled=not brand)
    if car_type:
        models = [m for m in models if car_type in body_types(m, brand)]
    model = st.selectbox("2 · Model", models, index=None, key=f"model_{brand}_{car_type}",
                         placeholder="Choose a model" if brand else "Choose a manufacturer first",
                         disabled=not brand)
    st.markdown("**3 · Year and specifications**")
    c1, c2 = st.columns(2)
    year = c1.selectbox("Manufacturing year", list(range(current_year(), OLDEST_YEAR - 1, -1)), index=None,
                        placeholder="Choose a year")
    mileage = c2.number_input("Mileage (miles)", 0, 400000, value=None, step=1000, placeholder="e.g. 30,000")
    trans = c1.selectbox("Transmission", ["Manual", "Automatic", "Semi-Auto"], index=None, placeholder="Not specified")
    fuel = c2.selectbox("Fuel type", ["Petrol", "Diesel", "Hybrid"], index=None, placeholder="Not specified")
    with st.expander("Advanced specifications (optional)"):
        a1, a2, a3 = st.columns(3)
        tax = a1.number_input("Road tax (£)", 0, 600, value=None, placeholder="Median 145")
        mpg = a2.number_input("Fuel economy (mpg)", 5.0, 120.0, value=None, placeholder="Median 55")
        engine = a3.number_input("Engine (litres)", 0.6, 6.0, value=None, step=0.1, placeholder="Median 1.6")
    return dict(brand=brand, model=model, year=year, mileage=mileage, trans=trans, fuel=fuel,
                tax=tax, mpg=mpg, engine=engine)


def compute_estimate(inp):
    """حساب السعر تلقائياً بمجرد اكتمال الحقول الأساسية. تعيد (row, price) أو None."""
    if not (inp["brand"] and inp["model"] and inp["year"] and inp["mileage"] is not None):
        return None
    row = {"brand": inp["brand"], "model": inp["model"], "year": int(inp["year"]),
           "mileage": float(inp["mileage"]),
           "transmission": inp["trans"] or "Manual", "fuelType": inp["fuel"] or "Petrol",
           "tax": float(inp["tax"] if inp["tax"] is not None else MEDIANS["tax"]),
           "mpg": float(inp["mpg"] if inp["mpg"] else MEDIANS["mpg"]),
           "engineSize": float(inp["engine"] if inp["engine"] else MEDIANS["engineSize"])}
    return row, float(predict(pd.DataFrame([row]))[0])


def render_vehicle_panel(inp, estimate):
    """الخطوتان 4–5: الصورة (مع مرحلة التجهيز) ثم السعر المتوقع."""
    st.subheader("Your car")
    brand, model = inp["brand"], inp["model"]
    tags = [str(int(inp["year"])) if inp["year"] else None,
            f"{int(inp['mileage']):,} mi" if inp["mileage"] is not None else None,
            inp["fuel"], inp["trans"], f"{inp['engine']} L" if inp["engine"] else None]
    missing = [n for n, v in (("manufacturer", brand), ("model", model), ("year", inp["year"]),
                              ("mileage", inp["mileage"])) if v in (None, "")]
    price_html = price_block(estimate, missing, not brand or brand_is_trained(brand))
    year = int(inp["year"]) if inp["year"] else None
    slot = st.empty()          # مساحة واحدة تتبدّل: تجهيز ← صورة حقيقية (أو رسالة)

    if not (brand and model):
        slot.markdown(vehicle_card(stage_idle(), brand, model, tags, None, price_html), unsafe_allow_html=True)
        return

    # 1) مرحلة التجهيز تظهر فوراً وتبقى طوال البحث والتحميل
    slot.markdown(vehicle_card(stage_generating(), brand, model, tags, None, price_html), unsafe_allow_html=True)

    # 2) البحث عن الصورة وتحميلها (يستغرق وقتاً فقط في أول مرة؛ بعدها من الكاش)
    src, credit, status = resolve_car_image(brand, model, year)

    # 3) الانتقال إلى الصورة الحقيقية أو الرسالة الأنيقة
    if status == "found":
        stage = stage_ready(src, f"{year or ''} {brand} {model}".strip())
    else:
        stage = stage_missing(brand, model, year, offline=(status == "offline"))
    slot.markdown(vehicle_card(stage, brand, model, tags, credit, price_html), unsafe_allow_html=True)


def render_progress(slot, inp, estimate):
    flags = [bool(inp["brand"]), bool(inp["model"]), bool(inp["year"] and inp["mileage"] is not None),
             bool(inp["brand"] and inp["model"]), estimate is not None, estimate is not None]
    slot.markdown(progress_html(flags), unsafe_allow_html=True)


def render_vehicle_info(inp, row, feats):
    st.subheader("Vehicle information")
    specs = [("Manufacturer", inp["brand"].title(), ""), ("Model", inp["model"], ""),
             ("Year", int(inp["year"]), ""), ("Age", f"{int(feats['age'])} years", ""),
             ("Mileage", f"{int(inp['mileage']):,} mi", ""),
             ("Mileage per year", f"{feats['mileage_per_year']:,.0f} mi", ""),
             ("Transmission", row["transmission"], default_badge(inp["trans"])),
             ("Fuel type", row["fuelType"], default_badge(inp["fuel"])),
             ("Engine", f"{row['engineSize']} L ({feats['engine_class'].replace('_', ' ')})",
              default_badge(inp["engine"])),
             ("Road tax", f"£{row['tax']:,.0f}", default_badge(inp["tax"])),
             ("Fuel economy", f"{row['mpg']:.0f} mpg", default_badge(inp["mpg"])),
             ("Segment", "Luxury" if feats["is_luxury_brand"] else "Mainstream", "")]
    cols = st.columns(2)
    for i, (label, value, tag) in enumerate(specs):
        cols[i % 2].markdown(f'<div class="spec"><span>{label}</span><b>{value}</b>{tag}</div>',
                             unsafe_allow_html=True)


def render_model_result(price, feats):
    """يعرض العداد وملاحظات النموذج، وتعيد عدد الفئات غير المعروفة للنموذج."""
    st.subheader("Model result")
    show(gauge_chart(price))
    ck, net = load_artifacts()
    unknown = 0
    if ck is not None:
        known = known_categories()
        unknown = sum(str(feats[c]) not in known.get(c, {str(feats[c])}) for c in ck["categorical_columns"])
    notes = [f"Engine: {'neural network (trained checkpoint)' if net is not None else 'built-in estimate formula'}.",
             ("High mileage for its age (over 10,000 mi/year), which pulls the price down."
              if feats["high_mileage_flag"] else "Mileage per year is within the normal range for its age."),
             (f"{unknown} category value(s) were not seen during training, so confidence is lower."
              if unknown else "All categories were recognised by the model."),
             f"Age is calculated as of {current_year()}. The model learned from {MODEL_REFERENCE_YEAR} market data "
             f"({years_since_training()} years ago), so the price does not reflect market changes since then.",
             "The estimate depends on the training data and the accuracy of the information supplied."]
    st.markdown("".join(f'<div class="note">{n}</div>' for n in notes), unsafe_allow_html=True)
    return unknown


def render_stats(inp, unknown):
    given = {"brand": inp["brand"], "model": inp["model"], "year": inp["year"], "mileage": inp["mileage"],
             "transmission": inp["trans"], "fuelType": inp["fuel"], "tax": inp["tax"], "mpg": inp["mpg"],
             "engineSize": inp["engine"]}
    supplied = lambda keys: all(given[k] not in (None, "") for k in keys)
    n_num = sum(supplied(v) for v in NUMERIC_FEATURE_INPUTS.values())
    n_cat = sum(supplied(v) for v in CATEGORICAL_FEATURE_INPUTS.values())
    s1, s2, s3 = st.columns(3)
    s1.markdown(f'<div class="stat"><span>Numerical fields entered</span><b>{n_num}</b> / '
                f'{len(NUMERIC_FEATURE_INPUTS)}</div>', unsafe_allow_html=True)
    s2.markdown(f'<div class="stat"><span>Categorical fields supplied</span><b>{n_cat}</b> / '
                f'{len(CATEGORICAL_FEATURE_INPUTS)}</div>', unsafe_allow_html=True)
    s3.markdown(f'<div class="stat"><span>Unrecognised categories</span><b>{unknown}</b></div>',
                unsafe_allow_html=True)


def render_charts(row, price, feats):
    st.write("")
    t1, t2 = st.tabs(["Value over the years", "Mileage sensitivity"])
    with t1:
        show(depreciation_chart(row, price))
    with t2:
        show(mileage_chart(row, price))
    with st.expander("Model input features"):
        st.dataframe(feats.astype(str).to_frame("value"))


# ============================================================
# 9) نقطة التشغيل
# ============================================================
def main():
    st.set_page_config(page_title="Car Value – AI Price Estimator", page_icon="🚗", layout="wide")
    inject_styles()
    render_header()
    tracker = st.empty()                      # يُملأ بعد قراءة المدخلات
    _, net = load_artifacts()
    if net is None:
        st.info("No trained checkpoint found in the outputs folder, so a rough built-in formula is used. "
                "Run your training script to the end to get real predictions.")

    # ---- الخطوات 1–3 (يسار)  |  الخطوتان 4–5 (يمين) ----
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        inputs = render_inputs(all_brands())
    estimate = compute_estimate(inputs)
    with right:
        render_vehicle_panel(inputs, estimate)
    render_progress(tracker, inputs, estimate)

    # ---- الخطوة 6: معلومات السيارة ونتيجة النموذج ----
    st.divider()
    if not estimate:
        st.caption("Complete the manufacturer, model, year and mileage to see the vehicle information and model result.")
        st.stop()
        raise SystemExit   # يُنفَّذ فقط عند التشغيل الخاطئ بـ python app.py (st.stop لا تعمل هناك)

    row, price = estimate
    feats = add_features(pd.DataFrame([row])).iloc[0]
    info, result = st.columns([1, 1.1], gap="large")
    with info:
        render_vehicle_info(inputs, row, feats)
    with result:
        unknown = render_model_result(price, feats)
    render_stats(inputs, unknown)
    render_charts(row, price, feats)


main()

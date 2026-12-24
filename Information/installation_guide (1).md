<div dir="rtl">

# 🛠️ دليل التثبيت

## 1. المتطلبات

- Python 3.14 (الإصدار المعتمد في هذا المشروع: 3.14.6). عند النشر على Streamlit Community Cloud اختر 3.14 من **Advanced settings**.
- محرر مثل Visual Studio Code.
- Git.

تحقق من التثبيت:

</div>

```bash
python --version
git --version
```

<div dir="rtl">

## 2. تنزيل المشروع

</div>

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

<div dir="rtl">

## 3. إنشاء بيئة افتراضية

على Windows (PowerShell):

</div>

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

<div dir="rtl">

على macOS أو Linux:

</div>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

<div dir="rtl">

## 4. تثبيت المكتبات

</div>

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

<div dir="rtl">

| المكتبة | اسم الاستيراد | الاستخدام |
|---|---|---|
| numpy | `numpy` | العمليات العددية والمصفوفات |
| pandas | `pandas` | قراءة البيانات ومعالجتها |
| matplotlib | `matplotlib` | الرسوم البيانية |
| seaborn | `seaborn` | الرسوم الإحصائية |
| plotly | `plotly` | الرسوم التفاعلية |
| scikit-learn | `sklearn` | النماذج والمعالجة والتقييم |
| torch | `torch` | الشبكة العصبية |
| joblib | `joblib` | حفظ النماذج وتحميلها |
| xgboost | `xgboost` | نموذج XGBoost |
| lightgbm | `lightgbm` | نموذج LightGBM |
| streamlit | `streamlit` | تطبيق الويب |
| kagglehub | `kagglehub` | تنزيل البيانات |

> ملف المتطلبات يثبّت PyTorch من مستودع نسخ المعالج (CPU). إذا أردت استخدام بطاقة NVIDIA فاحذف سطر `--extra-index-url` واتبع الأمر المناسب من موقع [PyTorch](https://pytorch.org/get-started/locally/).

## 5. تنزيل البيانات

من [صفحة Kaggle](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) اختر **Download** ثم فك الضغط، أو استخدم:

</div>

```python
import kagglehub

path = kagglehub.dataset_download("adityadesai13/used-car-dataset-ford-and-mercedes")
print("Path to dataset files:", path)
```

<div dir="rtl">

انسخ ملفات CSV إلى مجلد البيانات.

## 6. ضبط المسارات

الكود في الكتاب يستخدم المسار `C:\car_project\car`.

- في `main.py` عدّل المتغير `path` إلى مجلد بياناتك.
- في `app.py` يمكنك ضبط متغير البيئة `CAR_DATA_DIR`:

</div>

```powershell
$env:CAR_DATA_DIR = "C:\car_project\car"
```

<div dir="rtl">

## 7. التشغيل

> **مهم:** التطبيق يبحث عن `car_price_one-hot_model.pth`، بينما القيمة الظاهرة في كود التدريب هي `ENCODING_MODE = "embedding"`. غيّرها إلى `"one-hot"` قبل التدريب.

</div>

```bash
python main.py
python -m streamlit run app.py
```

<div dir="rtl">

## 8. حل المشكلات

| المشكلة | الحل |
|---|---|
| `ModuleNotFoundError` | فعّل البيئة الافتراضية ثم أعد تثبيت المتطلبات |
| `FileNotFoundError` | تحقق من مسار البيانات |
| `streamlit is not recognized` | استخدم `python -m streamlit run app.py` |
| `No trained model found` | تحقق من وجود ملف النموذج في `outputs/` |
| `size mismatch` | استخدم ملف النموذج المطابق لنمط الترميز أو أعد التدريب |
| تحذير عند `joblib.load` | استخدم إصدار scikit-learn نفسه المستخدم في التدريب |

</div>

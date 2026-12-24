<div dir="rtl">

# 🚗 التنبؤ بأسعار السيارات المستعملة

مشروع تعليمي لبناء نموذج يقدّر **سعر العرض** للسيارات المستعملة في المملكة المتحدة باستخدام Python وPyTorch وscikit-learn، ثم تقديمه في تطبيق ويب بواسطة Streamlit. المشروع مبني على كتاب «المرجع الشامل لبناء نموذج ذكاء اصطناعي للتنبؤ بأسعار السيارات المستعملة».

## ✨ المميزات

- تنظيف البيانات وتقسيمها إلى تدريب وتحقق واختبار (80 / 10 / 10).
- هندسة عشر ميزات جديدة.
- شبكة عصبية بنمطي Embedding وOne-Hot.
- مقارنتها بنماذج خطية ونماذج قائمة على الأشجار.
- تطبيق تفاعلي برسوم Plotly.

## 📂 هيكل المشروع

</div>

```text
.
├── README.md
├── requirements.txt
├── main.py                 # كود التدريب (يُنسخ من الكتاب)
├── app.py                  # تطبيق Streamlit (يُنسخ من الكتاب)
├── outputs/                # النماذج والنتائج (تنتج عن التدريب)
└── docs/
    ├── installation_guide.md
    ├── project_guide.md
    └── glossary.md
```

<div dir="rtl">

## 🚀 البدء السريع

</div>

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
python -m pip install -r requirements.txt
python main.py
python -m streamlit run app.py
```

<div dir="rtl">

قبل التشغيل اقرأ [دليل التثبيت](docs/installation_guide.md)، ففيه إعداد البيانات والمسارات.

## 📊 البيانات

[100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) من Kaggle. راجع ترخيصها قبل إعادة توزيعها.

## 🏆 النتائج (على بيانات التحقق)

| النموذج | MAE (£) | RMSE (£) | R² |
|---|---|---|---|
| Extra Trees | 1,085 | 1,786 | 0.966 |
| Random Forest | 1,120 | 1,840 | 0.964 |
| XGBoost | 1,148 | 1,823 | 0.965 |
| HistGradientBoosting | 1,199 | 1,893 | 0.962 |
| Neural Net (one-hot) | 1,204 | 1,874 | 0.963 |

> هذه أرقام تحقق (Validation) كما وردت في الكتاب، وليست نتائج الاختبار النهائي. وقد تختلف عند إعادة التشغيل.

## 📚 التوثيق

- [دليل التثبيت](docs/installation_guide.md)
- [دليل مراحل المشروع](docs/project_guide.md)
- [قاموس المصطلحات](docs/glossary.md)

## ⚠️ القيود

- البيانات جُمعت عام 2020، ولا تعكس أسعار السوق الحالية.
- السعر المتوقع هو سعر إعلان، وليس سعر بيع فعلياً.
- لا تدخل الحالة الفنية والحوادث والصيانة في التقدير.

</div>

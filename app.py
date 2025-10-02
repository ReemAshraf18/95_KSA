import streamlit as st
import pandas as pd
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from PIL import Image

st.set_page_config(page_title="كيمياء العزم", layout="wide", page_icon="logo.jpeg")

import streamlit as st
import pandas as pd
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import base64

st.set_page_config(page_title="كيمياء العزم", layout="wide", page_icon="logo.jpeg")

# 🖼️ تحويل الصورة Base64
def get_base64_of_image(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

img_base64 = get_base64_of_image("logo.jpeg")

# 🎨 CSS للتصميم الاحترافي
st.markdown(f"""
<style>
/* إخفاء عناصر streamlit الافتراضية */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header {{visibility: hidden;}}
.stDeployButton {{display:none;}}

/* الألوان */
:root {{
  --main-bg: #F5F5F5;
  --green: #006400;
  --light-green: #90EE90;
  --white: #FFFFFF;
  --black: #000000;
  --border-radius: 15px;
}}

/* الخلفية الرئيسية */
.stApp::before {{
  content: "";
  position: fixed;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  background: url("data:image/jpeg;base64,{img_base64}") no-repeat center center fixed;
  background-size: 400px 400px;
  opacity: 0.05; /* شفافية اللوجو */
  z-index: -1;
}}
.stApp {{
  background-color: #F5F5F5;
}}

/* Navbar */
.custom-navbar {{
  background-color: #006400;
  padding: 25px 40px;
  display: flex;
  
  justify-content: space-between;
  align-items: center;
  margin-bottom: 30px;
}}

.navbar-content {{
  flex: 1;
  text-align: center;
  color: #FFFFFF;
}}

.navbar-title {{
  font-size: 2.5em;
  font-weight: bold;
  margin: 0;
  padding: 0;
}}

.navbar-school {{
  font-size: 1.2em;
  margin-top: 5px;
}}

.navbar-logo img {{
  max-width: 60px;   /* ✅ الحجم أصغر */
  height: auto;      /* ✅ يحافظ على الأبعاد الأصلية */
  border-radius: 8px;
  background: #FFFFFF;
  content:url("data:image/jpeg;base64,{img_base64}");
}}

/* قسم إدخال النص */
.input-section {{
  background: #FFFFFF;
  padding: 40px;
  border-radius: 15px;
  box-shadow: 0 4px 15px rgba(0,0,0,0.1);
  margin: 30px auto;
  max-width: 1200px;
}}

.section-title {{
  color: #006400;
  font-size: 2em;
  font-weight: bold;
  text-align: center;
  margin-bottom: 30px;
  border-bottom: 3px solid #006400;
  padding-bottom: 10px;
}}

/* زر التحليل */
.stButton button {{
  background: linear-gradient(135deg, #006400 0%, #0a780a 100%);
  color: #FFFFFF;
  font-size: 1.3em;
  font-weight: bold;
  padding: 15px 50px;
  border-radius: 50px;
  border: none;
  width: 100%;
  box-shadow: 0 4px 15px rgba(0,100,0,0.3);
  transition: all 0.3s ease;
}}

.stButton button:hover {{
  transform: translateY(-3px);
  box-shadow: 0 6px 20px rgba(0,100,0,0.4);
}}

/* بطاقات النتائج */
.result-container {{
  background: #FFFFFF;
  padding: 40px;
  border-radius: 15px;
  box-shadow: 0 4px 15px rgba(0,0,0,0.1);
  margin: 30px auto;
  max-width: 1200px;
}}

.result-title {{
  color: #006400;
  font-size: 2em;
  font-weight: bold;
  text-align: center;
  margin-bottom: 30px;
  border-bottom: 3px solid #006400;
  padding-bottom: 10px;
}}

.result-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 40px; 
  margin-bottom: 30px;
}}

.result-card {{
  background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
  padding: 25px;
  margin: 10px;
  border-radius: 15px;
  text-align: center;
  box-shadow: 0 2px 8px rgba(0,0,0,0.1);
  position: relative;
}}

.result-card-icon {{
  position: absolute;
  top: 15px;
  right: 15px;
  font-size: 2em;
  color: #006400;
}}

.result-card-label {{
  color: #555;
  font-size: 0.9em;
  margin-bottom: 5px;
}}

.result-card-value {{
  color: #006400;
  font-size: 1.8em;
  font-weight: bold;
}}

.explanation-box {{
  background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
  padding: 30px;
  border-radius: 15px;
  border-right: 5px solid #006400;
  box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}}

.explanation-title {{
  color: #006400;
  font-size: 1.2em;
  font-weight: bold;
  margin-bottom: 15px;
  display: flex;
  align-items: center;
  gap: 10px;
}}

.explanation-text {{
  color: #333;
  font-size: 1.1em;
  line-height: 1.8;
}}

/* الجدول الدوري */
.periodic-section {{
  background: #FFFFFF;
  padding: 40px;
  border-radius: 15px;
  box-shadow: 0 4px 15px rgba(0,0,0,0.1);
  margin: 30px auto;
  max-width: 1400px;
}}

.periodic-table {{
  display: grid;
  grid-template-columns: repeat(10, 1fr);
  gap: 8px;
  padding: 20px;
  direction: ltr;
}}

.element-btn {{
  background: #e0e0e0;
  color: #888;
  padding: 15px;
  border-radius: 10px;
  text-align: center;
  font-weight: bold;
  font-size: 1.1em;
  cursor: pointer;
  transition: all 0.3s ease;
  border: 2px solid #ccc;
  opacity: 0.5;
}}

.element-btn.active {{
  background: linear-gradient(135deg, #006400 0%, #0a780a 100%);
  color: #FFFFFF;
  opacity: 1;
  border-color: #006400;
  box-shadow: 0 0 20px rgba(0,100,0,0.5);
  transform: scale(1.1);
}}

/* Footer */
.custom-footer {{
  background-color: #006400;
  color: #FFFFFF;
  padding: 30px 40px;
  text-align: center;
  margin-top: 50px;
}}

.footer-teachers {{
  font-size: 1.1em;
  margin-bottom: 10px;
}}

.footer-principal {{
  font-size: 1.2em;
  font-weight: bold;
  margin-top: 10px;
}}

.footer-school {{
  font-size: 1em;
  margin-top: 15px;
  opacity: 0.9;
}}

/* تنسيق النص */
.stTextArea textarea {{
  border: 2px solid #006400;
  border-radius: 10px;
  font-size: 1.1em;
  padding: 15px;
}}
</style>
""", unsafe_allow_html=True)

# Navbar مع اللوجو
st.markdown("""
<div class="custom-navbar">
  <div class="navbar-logo">
    <img alt="Logo">
  </div>
  <div class="navbar-content">
    <div class="navbar-title">كيمياء العزم</div>
    <div class="navbar-school">المدرسة الثانوية الخامسة والثلاثون بجدة</div>
  </div>
  <div style="width: 100px;"></div>
</div>
""", unsafe_allow_html=True)


# تحميل البيانات
EXCEL = "كيميا-العزم.xlsx"
ICONS_DIR = "icons"
MODEL_DIR = "model"

@st.cache_data
def load_excel():
    x = pd.read_excel(EXCEL, sheet_name=None)
    return x

data = load_excel()
attrs_df = data.get("Attributes_Elements")

# تحميل الموديل
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    with open(os.path.join(MODEL_DIR,"label_map.json"), "r", encoding="utf-8") as f:
        label_map = json.load(f)
    return tokenizer, model, label_map

tokenizer, model, label_map = load_model()

# الكلمات المفتاحية
boost_keywords = {
    "العزم": ["عزم", "إصرار", "لن نتراجع", "ثابت", "قوة إرادة"],
    "الحزم": ["حزم", "صارم", "لن نتهاون", "قرار قوي", "مواجهة"],
    "الحكمة": ["حكمة", "تأنٍ", "دراية", "رؤية متأنية", "خبرة"],
    "الرؤية المستقبلية": ["رؤية", "مستقبل", "خطط", "أهداف بعيدة", "استشراف"],
    "المرونة": ["مرونة", "تكيف", "مواكبة", "استجابة", "انفتاح"],
    "الاستقرار": ["استقرار", "ثبات", "أمان", "أمن", "رسوخ"],
    "القيادة الملهمة": ["قيادة", "إلهام", "تحفيز", "قدوة", "توجيه"],
    "الصلابة": ["صلابة", "قوة", "صمود", "متانة", "مقاومة"],
    "الشفافية": ["شفافية", "وضوح", "مصارحة", "نزاهة", "ثقة"],
    "العدالة": ["عدل", "إنصاف", "مساواة", "حق"],
    "المسؤولية": ["مسؤولية", "أمانة", "واجب", "خدمة", "التزام"],
    "الإبداع": ["إبداع", "ابتكار", "تطوير", "أفكار جديدة"],
    "الإصرار": ["إصرار", "مثابرة", "لن نتراجع", "التزام"],
    "الثبات": ["ثبات", "رسوخ", "لا نهتز", "ثوابت"],
    "التوازن": ["توازن", "اعتدال", "انسجام", "وسطية"],
    "الصبر": ["صبر", "تحمل", "مثابرة", "طول نفس"],
    "الطموح": ["طموح", "قمة", "إنجاز", "أهداف عالية"],
    "الحماية": ["حماية", "أمن", "دفاع", "صون"],
    "القوة": ["قوة", "متانة", "بأس", "قدرة"],
    "الكرامة": ["كرامة", "عزة", "شموخ", "رفعة"],
}

# فانكشن التنبؤ
def predict(text):
    inputs = tokenizer(text, truncation=True, padding=True, return_tensors="pt", max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    results = [(label_map[str(i)], float(probs[i])) for i in range(len(probs))]

    text_norm = text.replace("أ","ا").replace("إ","ا").replace("آ","ا")
    boosted_results = []
    for label, score in results:
        boosted_score = score
        if label in boost_keywords:
            for kw in boost_keywords[label]:
                if kw.replace("أ","ا").replace("إ","ا").replace("آ","ا") in text_norm:
                    boosted_score += 0.3
        boosted_results.append((label, boosted_score))

    boosted_results = sorted(boosted_results, key=lambda x: -x[1])
    return boosted_results[:1]

# Initialize session state
if 'selected_element' not in st.session_state:
    st.session_state.selected_element = None
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False

# قسم إدخال النص
# st.markdown('<div class="input-section">', unsafe_allow_html=True)
st.markdown('<div class="section-title">أدخل النص للتحليل</div>', unsafe_allow_html=True)
text = st.text_area("", height=150, placeholder="لا نجاح بلا إصرار", label_visibility="collapsed")

if st.button("🔍 تحليل النص"):
    if text.strip():
        preds = predict(text)
        st.session_state.analysis_done = True
        
        for attr, score in preds:
            row = attrs_df[attrs_df['الصفة القيادية'].astype(str).str.strip() == attr]
            if not row.empty:
                elem = row.iloc[0]
                st.session_state.selected_element = elem.get("الرمز", "")
                
                # عرض النتائج
                st.markdown('</div>', unsafe_allow_html=True)
                # st.markdown('<div class="result-container">', unsafe_allow_html=True)
                st.markdown('<div class="result-title">نتيجة التحليل</div>', unsafe_allow_html=True)
                
                # البطاقات في صفين
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-card-icon">🧬</div>
                        <div class="result-card-label">الصفة القيادية</div>
                        <div class="result-card-value">{attr}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-card-icon">⚗️</div>
                        <div class="result-card-label">العنصر الكيميائي</div>
                        <div class="result-card-value">{elem.get('العنصر الكيميائي','')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                col3, col4 = st.columns(2)
                
                with col3:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-card-icon">⚛️</div>
                        <div class="result-card-label">الرمز الكيميائي</div>
                        <div class="result-card-value">{elem.get('الرمز','')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-card-icon">💡</div>
                        <div class="result-card-label">الخاصية الكيميائية</div>
                        <div class="result-card-value" style="font-size: 1.2em;">{elem.get('الخاصية الكيميائية','')}</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # صندوق التفسير
                st.markdown(f"""
                <div class="explanation-box">
                    <div class="explanation-title">
                        <span style="font-size: 1.5em;">🔬</span>
                        التفسير الرمزي
                    </div>
                    <div class="explanation-text">{elem.get('التفسير الرمزي','')}</div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ من فضلك أدخل نصاً للتحليل")

if not st.session_state.analysis_done:
    st.markdown('</div>', unsafe_allow_html=True)

# الجدول الدوري
# st.markdown('<div class="periodic-section">', unsafe_allow_html=True)
st.markdown('<div class="section-title">الجدول الدوري للصفات القيادية</div>', unsafe_allow_html=True)

if attrs_df is not None:
    periodic_html = '<div class="periodic-table">'
    for _, row in attrs_df.iterrows():
        sym = row.get("الرمز", "")
        active_class = "active" if sym == st.session_state.selected_element else ""
        periodic_html += f'<div class="element-btn {active_class}">{sym}</div>'
    periodic_html += '</div>'
    st.markdown(periodic_html, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("""
<div class="custom-footer">
  <div class="footer-teachers">إعداد معلمات الكيمياء</div>
  <div class="footer-teachers">أسماء • أمينة • سعاد • سهى • نوال</div>
  <div class="footer-principal">مديرة المدرسة: هاجر الحربي</div>
  <div class="footer-school">المدرسة الثانوية الخامسة والثلاثون بجدة</div>
</div>
""", unsafe_allow_html=True)
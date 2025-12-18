import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, 
    recall_score, f1_score, classification_report
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Kelulusan Siswa",
    page_icon="🎓",
    layout="wide"
)

# Judul aplikasi
st.title("🎓 Klasifikasi Kelulusan Siswa")
st.markdown("**Aplikasi Machine Learning untuk Memprediksi Kelulusan Siswa**")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("student_data.csv")
    return df

# Preprocessing data
@st.cache_data
def preprocess_data(df):
    df_processed = df.copy()
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
    
    # Buat target: Lulus jika G3 >= 10, Tidak Lulus jika G3 < 10
    df_processed['status_lulus'] = (df_processed['G3'] >= 10).astype(int)
    
    return df_processed, label_encoders

# Load dan proses data
df = load_data()
df_processed, label_encoders = preprocess_data(df)

# Sidebar untuk pengaturan
st.sidebar.header("⚙️ Pengaturan Model")

# Pilihan mode prediksi
mode_prediksi = st.sidebar.selectbox(
    "📌 Mode Prediksi:",
    ["🆕 Early Prediction (Tanpa G1 & G2)", "📊 Mid/End Semester (Dengan G1 & G2)"],
    help="Pilih berdasarkan data yang tersedia"
)

# Pilihan algoritma
algoritma = st.sidebar.selectbox(
    "Pilih Algoritma Machine Learning:",
    ["Logistic Regression", "Decision Tree", "Random Forest", "Naive Bayes"]
)

st.sidebar.markdown("---")

# Info mode prediksi
if "Early" in mode_prediksi:
    st.sidebar.info("🆕 **Mode Early Prediction**\n\nPrediksi untuk siswa baru yang belum memiliki nilai G1 dan G2. Menggunakan faktor demografis dan perilaku.")
else:
    st.sidebar.success("📊 **Mode Mid/End Semester**\n\nPrediksi dengan nilai G1 dan G2 yang sudah diketahui. Akurasi lebih tinggi!")

st.sidebar.markdown("---")
st.sidebar.markdown("**📊 Pembagian Data:**")
st.sidebar.markdown("- Training Set: **80%**")
st.sidebar.markdown("- Testing Set: **20%**")

# Tampilkan info dataset
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Siswa", len(df))
with col2:
    lulus = (df['G3'] >= 10).sum()
    st.metric("Siswa Lulus", f"{lulus} ({lulus/len(df)*100:.1f}%)")
with col3:
    tidak_lulus = (df['G3'] < 10).sum()
    st.metric("Siswa Tidak Lulus", f"{tidak_lulus} ({tidak_lulus/len(df)*100:.1f}%)")

st.markdown("---")

# Tampilkan preview data
with st.expander("📋 Lihat Data Mentah"):
    st.dataframe(df.head(20))
    st.markdown(f"**Keterangan:** Siswa dianggap **LULUS** jika nilai akhir (G3) ≥ 10, dan **TIDAK LULUS** jika G3 < 10")

# Persiapan fitur dan target
# Pilih fitur berdasarkan mode prediksi

# Fitur dasar (tanpa G1 & G2) - untuk Early Prediction
base_features = [
    'studytime',    # Waktu belajar mingguan - sangat berpengaruh
    'failures',     # Jumlah kegagalan sebelumnya - indikator kuat
    'absences',     # Ketidakhadiran - berpengaruh negatif
    'higher',       # Motivasi pendidikan tinggi - sangat relevan
    'schoolsup',    # Dukungan akademik dari sekolah
    'famsup',       # Dukungan akademik dari keluarga
    'paid',         # Les berbayar tambahan
    'Medu',         # Pendidikan ibu - background pendidikan
    'Fedu',         # Pendidikan ayah - background pendidikan
    'goout',        # Frekuensi keluar dengan teman (bisa negatif)
    'Dalc',         # Konsumsi alkohol hari kerja (negatif)
    'Walc',         # Konsumsi alkohol weekend (negatif)
    'freetime',     # Waktu luang setelah sekolah
    'internet',     # Akses internet di rumah
    'age',          # Umur siswa
    'health',       # Kondisi kesehatan
]

# Fitur dengan G1 & G2 - untuk Mid/End Semester
full_features = ['G1', 'G2'] + base_features

# Pilih fitur berdasarkan mode
if "Early" in mode_prediksi:
    selected_features = base_features
    mode_label = "Early Prediction"
else:
    selected_features = full_features
    mode_label = "Mid/End Semester"

# Tampilkan fitur yang digunakan
with st.expander(f"🎯 Fitur yang Digunakan ({mode_label})"):
    if "Early" not in mode_prediksi:
        st.markdown("**🎯 Fitur Nilai (Prediktor Utama):**")
        st.markdown("- `G1`: Nilai periode pertama (0-20)")
        st.markdown("- `G2`: Nilai periode kedua (0-20)")
        st.markdown("---")
    
    st.markdown("**✅ Fitur Akademik Positif:**")
    st.markdown("- `studytime`: Waktu belajar mingguan (1-4 skala)")
    st.markdown("- `higher`: Ingin melanjutkan pendidikan tinggi")
    st.markdown("- `schoolsup`: Dukungan ekstra dari sekolah")
    st.markdown("- `famsup`: Dukungan pendidikan dari keluarga")
    st.markdown("- `paid`: Mengikuti les berbayar")
    st.markdown("- `Medu/Fedu`: Tingkat pendidikan orang tua")
    st.markdown("- `internet`: Akses internet di rumah")
    
    st.markdown("**⚠️ Fitur yang Berpotensi Negatif:**")
    st.markdown("- `failures`: Jumlah kegagalan sebelumnya")
    st.markdown("- `absences`: Jumlah ketidakhadiran")
    st.markdown("- `goout`: Frekuensi keluar dengan teman")
    st.markdown("- `Dalc/Walc`: Konsumsi alkohol")
    st.markdown("- `freetime`: Waktu luang (jika berlebihan)")
    
    st.markdown("**📋 Fitur Tambahan:**")
    st.markdown("- `age`: Umur siswa")
    st.markdown("- `health`: Kondisi kesehatan")

feature_cols = selected_features
X = df_processed[feature_cols]
y = df_processed['status_lulus']

# Split data 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normalisasi fitur untuk performa model yang lebih baik
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Pilih model berdasarkan algoritma dengan hyperparameter optimal
if algoritma == "Logistic Regression":
    model = LogisticRegression(max_iter=1000, random_state=42, C=0.5, solver='lbfgs')
    model_name = "Logistic Regression"
elif algoritma == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42, max_depth=4, min_samples_split=10, min_samples_leaf=5)
    model_name = "Decision Tree"
elif algoritma == "Random Forest":
    model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=6, min_samples_split=5, min_samples_leaf=3)
    model_name = "Random Forest"
else:
    model = GaussianNB(var_smoothing=1e-8)
    model_name = "Naive Bayes"

# Training model dengan data yang sudah di-scale
model.fit(X_train_scaled, y_train)

# Prediksi
y_pred = model.predict(X_test_scaled)

# Hitung metrik evaluasi
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Tampilkan hasil
st.header(f"📊 Hasil Klasifikasi dengan {model_name}")

# Tampilkan mode prediksi yang digunakan
if "Early" in mode_prediksi:
    st.info(f"🆕 **Mode: Early Prediction** - Prediksi tanpa nilai G1 & G2 (menggunakan {len(selected_features)} fitur)")
else:
    st.success(f"📊 **Mode: Mid/End Semester** - Prediksi dengan nilai G1 & G2 (menggunakan {len(selected_features)} fitur)")

# Metrik evaluasi
st.subheader("📈 Metrik Evaluasi")

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric("Accuracy", f"{accuracy*100:.2f}%")
    st.caption("Persentase prediksi yang benar")
    
with metric_col2:
    st.metric("Precision", f"{precision*100:.2f}%")
    st.caption("Ketepatan prediksi LULUS")
    
with metric_col3:
    st.metric("Recall", f"{recall*100:.2f}%")
    st.caption("Kemampuan menemukan siswa LULUS")
    
with metric_col4:
    st.metric("F1-Score", f"{f1*100:.2f}%")
    st.caption("Keseimbangan Precision & Recall")

st.markdown("---")

# Visualisasi
st.subheader("📊 Visualisasi")

viz_col1, viz_col2 = st.columns(2)

with viz_col1:
    # Confusion Matrix
    st.markdown("**Confusion Matrix**")
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Tidak Lulus', 'Lulus'],
                yticklabels=['Tidak Lulus', 'Lulus'],
                annot_kws={'size': 16})
    ax1.set_xlabel('Prediksi', fontsize=12)
    ax1.set_ylabel('Aktual', fontsize=12)
    ax1.set_title('Confusion Matrix', fontsize=14)
    st.pyplot(fig1)
    
    # Penjelasan confusion matrix
    tn, fp, fn, tp = cm.ravel()
    st.markdown(f"""
    **Penjelasan:**
    - ✅ **True Positive (TP):** {tp} siswa diprediksi LULUS dan memang LULUS
    - ✅ **True Negative (TN):** {tn} siswa diprediksi TIDAK LULUS dan memang TIDAK LULUS
    - ❌ **False Positive (FP):** {fp} siswa diprediksi LULUS tapi sebenarnya TIDAK LULUS
    - ❌ **False Negative (FN):** {fn} siswa diprediksi TIDAK LULUS tapi sebenarnya LULUS
    """)

with viz_col2:
    # Bar chart metrik
    st.markdown("**Perbandingan Metrik**")
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [accuracy*100, precision*100, recall*100, f1*100]
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e74c3c']
    
    bars = ax2.bar(metrics, values, color=colors, edgecolor='black')
    ax2.set_ylim(0, 100)
    ax2.set_ylabel('Persentase (%)', fontsize=12)
    ax2.set_title('Perbandingan Metrik Evaluasi', fontsize=14)
    
    # Tambahkan label nilai di atas bar
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax2.axhline(y=80, color='red', linestyle='--', alpha=0.5, label='Target 80%')
    ax2.legend()
    st.pyplot(fig2)

st.markdown("---")

# Distribusi prediksi
st.subheader("📉 Distribusi Hasil Prediksi")

dist_col1, dist_col2 = st.columns(2)

with dist_col1:
    st.markdown("**Data Aktual (Test Set)**")
    fig3, ax3 = plt.subplots(figsize=(5, 5))
    actual_counts = pd.Series(y_test).value_counts()
    labels = ['Lulus' if i == 1 else 'Tidak Lulus' for i in actual_counts.index]
    colors_pie = ['#2ecc71', '#e74c3c']
    ax3.pie(actual_counts, labels=labels, autopct='%1.1f%%', colors=colors_pie,
            explode=(0.05, 0.05), shadow=True, startangle=90)
    ax3.set_title('Distribusi Aktual', fontsize=14)
    st.pyplot(fig3)

with dist_col2:
    st.markdown("**Hasil Prediksi**")
    fig4, ax4 = plt.subplots(figsize=(5, 5))
    pred_counts = pd.Series(y_pred).value_counts()
    labels = ['Lulus' if i == 1 else 'Tidak Lulus' for i in pred_counts.index]
    ax4.pie(pred_counts, labels=labels, autopct='%1.1f%%', colors=colors_pie,
            explode=(0.05, 0.05), shadow=True, startangle=90)
    ax4.set_title('Distribusi Prediksi', fontsize=14)
    st.pyplot(fig4)

st.markdown("---")

# Feature Importance (jika tersedia)
if hasattr(model, 'feature_importances_'):
    st.subheader("🔍 Faktor Penting dalam Prediksi")
    
    importance_df = pd.DataFrame({
        'Fitur': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True).tail(10)
    
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    bars = ax5.barh(importance_df['Fitur'], importance_df['Importance'], color='steelblue')
    ax5.set_xlabel('Tingkat Kepentingan', fontsize=12)
    ax5.set_title('10 Faktor Paling Berpengaruh terhadap Kelulusan', fontsize=14)
    st.pyplot(fig5)
    
    st.markdown("""
    **Penjelasan:** Grafik di atas menunjukkan faktor-faktor yang paling berpengaruh 
    dalam memprediksi kelulusan siswa. Semakin panjang bar, semakin penting faktor tersebut.
    """)

elif algoritma == "Logistic Regression":
    st.subheader("🔍 Koefisien Model")
    
    coef_df = pd.DataFrame({
        'Fitur': feature_cols,
        'Koefisien': model.coef_[0]
    }).sort_values('Koefisien', key=abs, ascending=True).tail(10)
    
    fig5, ax5 = plt.subplots(figsize=(10, 6))
    colors_coef = ['green' if x > 0 else 'red' for x in coef_df['Koefisien']]
    ax5.barh(coef_df['Fitur'], coef_df['Koefisien'], color=colors_coef)
    ax5.set_xlabel('Koefisien', fontsize=12)
    ax5.set_title('10 Faktor Paling Berpengaruh (Logistic Regression)', fontsize=14)
    ax5.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    st.pyplot(fig5)
    
    st.markdown("""
    **Penjelasan:** 
    - 🟢 **Hijau (Positif):** Meningkatkan kemungkinan LULUS
    - 🔴 **Merah (Negatif):** Menurunkan kemungkinan LULUS
    """)

st.markdown("---")

# Kesimpulan
st.subheader("📝 Kesimpulan")

if accuracy >= 0.8:
    emoji = "🎉"
    keterangan = "sangat baik"
elif accuracy >= 0.7:
    emoji = "👍"
    keterangan = "baik"
elif accuracy >= 0.6:
    emoji = "😊"
    keterangan = "cukup baik"
else:
    emoji = "🤔"
    keterangan = "perlu ditingkatkan"

st.success(f"""
{emoji} **Model {model_name}** memiliki performa **{keterangan}** dengan:
- **Akurasi {accuracy*100:.2f}%** - Dari 100 prediksi, sekitar {int(accuracy*100)} prediksi benar
- **Precision {precision*100:.2f}%** - Dari siswa yang diprediksi lulus, {precision*100:.1f}% memang benar lulus
- **Recall {recall*100:.2f}%** - Model berhasil menemukan {recall*100:.1f}% dari semua siswa yang lulus
""")

# Info tambahan
st.markdown("---")
st.markdown("""
### ℹ️ Informasi Tambahan

**Kriteria Kelulusan:**
- **LULUS:** Nilai akhir (G3) ≥ 10
- **TIDAK LULUS:** Nilai akhir (G3) < 10

**Pembagian Data:**
- Data Training: 80% ({} siswa)
- Data Testing: 20% ({} siswa)

**Algoritma yang Tersedia:**
1. **Logistic Regression** - Cocok untuk klasifikasi biner sederhana
2. **Decision Tree** - Mudah diinterpretasi, membuat keputusan berdasarkan aturan
3. **Random Forest** - Kombinasi banyak decision tree untuk hasil lebih stabil
4. **Naive Bayes** - Cepat dan efisien, berdasarkan probabilitas
""".format(len(X_train), len(X_test)))

# Footer
st.markdown("---")
st.markdown("*Dibuat dengan ❤️ menggunakan Streamlit dan Scikit-learn*")

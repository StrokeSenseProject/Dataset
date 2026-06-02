import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Stroke Prediction EDA",
    layout="wide",
    page_icon="🧠"
)

# LOAD DATA
@st.cache_data
def load_data():

    # Lokasi folder tempat app.py berada
    BASE_DIR = Path(__file__).resolve().parent

    # Folder data
    DATA_DIR = BASE_DIR / "data"

    # Debug (hapus setelah berhasil)
    st.write("Current Working Directory:", Path.cwd())
    st.write("App Directory:", BASE_DIR)
    st.write("Data Directory Exists:", DATA_DIR.exists())

    df = pd.read_csv(DATA_DIR / "df_raw.csv")
    df_analysis = pd.read_csv(DATA_DIR / "df_analysis.csv")
    df_feateng = pd.read_csv(DATA_DIR / "df_feateng.csv")

    return df, df_analysis, df_feateng


# Load Data
df, df_analysis, df_feateng = load_data()

# 2. Judul Dashboard & Sidebar Interaktif
st.title("StrokeSense")
st.markdown("Dashboard Exploratory Data Analysis: Prediksi Stroke")

st.sidebar.header("Filter Interaktif")
# Filter Rentang Usia
min_age = int(df['age'].min())
max_age = int(df['age'].max())
selected_age = st.sidebar.slider("Pilih Rentang Usia Pasien:", min_value=min_age, max_value=max_age, value=(min_age, max_age))

# Terapkan filter ke dataframe utama
df_filtered = df[(df['age'] >= selected_age[0]) & (df['age'] <= selected_age[1])]

# 3. Struktur Tab untuk Navigasi Konten
tab1, tab2, tab3, tab4 = st.tabs(["Distribusi Target & Biner", "Karakteristik Numerik", "Korelasi & Gaya Hidup", "Kesimpulan Analisis"])

# --- TAB 1: Distribusi Target & Fitur Biner ---
with tab1:
    st.header("Proporsi Kejadian Stroke & Komorbiditas")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Target (Stroke)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='stroke', data=df_filtered, ax=ax)
        plt.title('Distribution of Stroke (Target Variable)')
        st.pyplot(fig)
        st.info("**Insight:** Terlihat ketidakseimbangan kelas (*class imbalance*) yang signifikan. Pasien tanpa stroke (0) jauh mendominasi.")

    with col2:
        st.subheader("Prevalensi Kondisi Penyerta")
        fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        sns.countplot(data=df_filtered, x='hypertension', ax=ax1)
        ax1.set_title('Count of hypertension')
        sns.countplot(data=df_filtered, x='heart_disease', ax=ax2)
        ax2.set_title('Count of heart_disease')
        plt.tight_layout()
        st.pyplot(fig2)
        st.info("**Insight:** Mayoritas populasi tidak memiliki riwayat hipertensi maupun penyakit jantung.")

# --- TAB 2: Karakteristik Numerik & Outlier ---
with tab2:
    st.header("Distribusi Fitur Numerik dan Deteksi Outlier")
    
    # Histogram dari df
    st.subheader("Distribusi Usia, Glukosa, dan BMI")
    continuous_features = ['age', 'avg_glucose_level', 'bmi']
    fig3, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, col in enumerate(continuous_features):
        sns.histplot(data=df_filtered, x=col, kde=True, bins=30, ax=axes[i])
        axes[i].set_title(f'Distribution of {col}')
    plt.tight_layout()
    st.pyplot(fig3)
    st.warning("**Insight:** Distribusi right-skewed dan keberadaan outlier ekstrem pada fitur glukosa serta BMI menjadikan nilai median sebagai pilihan yang paling ideal dan stabil untuk proses imputasi missing values.")
    
    # Boxplot dari df_analysis
    st.subheader("Deteksi Outlier (Data Feature Engineering)")
    fig4, axes2 = plt.subplots(1, 3, figsize=(16, 5))
    for i, col in enumerate(continuous_features):
        # Mengecek nama kolom (jika di df_analysis namanya berubah menjadi num__age)
        target_col = col if col in df_analysis.columns else f"num__{col}"
        if target_col in df_analysis.columns:
            sns.boxplot(x=df_analysis[target_col], color='lightgreen', ax=axes2[i])
            axes2[i].set_title(f'Deteksi Outlier: {target_col}')
    plt.tight_layout()
    st.pyplot(fig4)
    st.warning("**Insight:** Fitur glukosa dan BMI menunjukkan distribusi *right-skewed* dengan banyak *outlier* bernilai ekstrem di sebelah kanan. Penggunaan nilai median disarankan untuk proses imputasi.")

# --- TAB 3: Korelasi & Gaya Hidup ---
with tab3:
    st.header("Hubungan Antar Variabel")
    
    # Barplot Stroke vs Smoking
    st.subheader("Distribusi Stroke Berdasarkan Status Merokok")
    fig5, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df_filtered, x='smoking_status', hue='stroke', ax=ax)
    plt.title('Stroke Distribution Based on Smoking Status')
    st.pyplot(fig5)
    st.info("**Insight:** Kasus stroke tetap ada di kelompok perokok maupun mantan perokok, namun jumlah kategori 'Unknown' cukup tinggi sehingga memerlukan penanganan missing value.")

    # Heatmap dari df_analysis
    st.subheader("Heatmap Korelasi Fitur")
    fig6, ax = plt.subplots(figsize=(12, 8))
    # Menambahkan numeric_only agar tidak error jika ada kolom kategorikal
    corr_matrix = df_analysis.corr(numeric_only=True)
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu', ax=ax, fmt=".2f")
    st.pyplot(fig6)
    st.success("**Insight:** Heatmap menunjukkan nilai korelasi antar variabel yang telah melalui *label encoding*. Korelasi tertinggi terhadap target (stroke) secara linear perlu diperhatikan untuk pemilihan fitur.")

# --- TAB 4: KESIMPULAN AKHIR ---
with tab4:
        st.header("Kesimpulan Utama dari Exploratory Data Analysis")
        
        st.markdown("Berdasarkan proses eksplorasi data (*EDA*) dan pembersihan data (*Data Wrangling*) yang telah dilakukan, berikut adalah 4 kesimpulan utama yang menjawab rumusan masalah:")

        st.success("""
        **1. Ketidakseimbangan Kasus Stroke (Class Imbalance)** Populasi dalam dataset sangat didominasi oleh pasien yang tidak mengalami stroke. Tingginya ketidakseimbangan kelas ini (*class imbalance*) mengharuskan tim *Engineering* untuk menerapkan teknik *resampling* (seperti SMOTE) agar model tidak bias dalam memprediksi.
        """)

        st.success("""
        **2. Karakteristik Biometrik dan Outlier** Distribusi usia pasien cukup merata. Namun, fitur kadar glukosa dan Indeks Massa Tubuh (BMI) memiliki distribusi miring ke kanan (*right-skewed*) dengan nilai *outlier* yang ekstrem. Oleh karena itu, imputasi nilai kosong pada BMI menggunakan nilai **median** telah ditetapkan sebagai langkah pembersihan data yang paling aman.
        """)

        st.success("""
        **3. Prevalensi Komorbiditas yang Rendah** Mayoritas pasien dalam dataset ini tergolong tidak memiliki riwayat hipertensi maupun penyakit jantung. Kelompok minoritas yang memiliki komorbiditas ini dapat menjadi segmen khusus untuk dianalisis lebih dalam terkait risiko strokenya di tahap pemodelan.
        """)

        st.success("""
        **4. Profil Gaya Hidup (Merokok)** Meskipun mayoritas pasien adalah kelompok *'never smoked'* (tidak pernah merokok), kasus stroke tetap ditemukan pada kelompok perokok aktif maupun mantan perokok. Selain itu, proporsi kategori *'Unknown'* yang cukup tinggi menunjukkan pentingnya pengumpulan data riwayat gaya hidup yang lebih komprehensif ke depannya.
        """)
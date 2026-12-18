# ChurnLab — Telco Customer Churn Intelligence

Aplikasi analitik dan prediksi churn berbasis Streamlit, dikembangkan dari notebook project Telco Customer Churn.

## Fitur
- Overview dataset dan ringkasan churn
- Dataset explorer (preview, schema, statistik)
- EDA: class imbalance, missing values, skewness, korelasi, outlier, multimodalitas
- Preprocessing, one-hot encoding, standardisasi, dan PCA dengan target variansi interaktif
- Model Lab: Random Forest Classifier dan Logistic Regression dengan batch Gradient Descent
- Evaluasi Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, dan loss curve
- Prediksi satu pelanggan dan prediksi massal CSV
- Insight dan rekomendasi

## Menjalankan secara lokal
Disarankan Python 3.10 atau lebih baru.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Kemudian buka URL lokal yang ditampilkan Streamlit. Dataset `Telco-Customer-Churn.csv` sudah dibundel dan akan dimuat otomatis.

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub baru.
2. Upload `app.py`, `requirements.txt`, `Telco-Customer-Churn.csv`, `README.md`, dan folder `.streamlit/` ke root repository.
3. Buka https://share.streamlit.io/ dan login dengan GitHub.
4. Pilih **Create app**, pilih repository, branch, dan file utama `app.py`.
5. Klik **Deploy**. Setelah build selesai, aplikasi akan mendapat URL publik.
6. Dataset utama sudah tersedia otomatis untuk semua pengunjung. Tidak ada kontrol untuk mengganti dataset utama di sidebar.

## Dataset utama
Dataset `Telco-Customer-Churn.csv` disimpan bersama source code aplikasi. Semua pengunjung menggunakan dataset yang sama. Fitur prediksi massal tetap menerima CSV berisi baris pelanggan baru untuk diprediksi; file tersebut tidak mengganti dataset utama atau mengubah data pengunjung lain.

## Format dataset
- File CSV
- Kolom target bernama `Churn`, dengan label `Yes` dan `No`
- Kolom `customerID` opsional; jika tersedia, tidak digunakan sebagai fitur prediktor
- Kolom fitur lainnya mengikuti dataset training. Untuk batch prediction, nama kolom fitur harus sama.

## Catatan metodologi
- Pembagian train/test: 80/20, `random_state=42`, stratified.
- Imputasi, scaling, dan one-hot encoding di-fit pada data training saja.
- PCA tidak menggunakan kolom `customerID` maupun target `Churn`; label hanya digunakan untuk pewarnaan plot PC1-PC2.
- Hasil prediksi adalah estimasi probabilitas, bukan kepastian pelanggan akan berhenti berlangganan.

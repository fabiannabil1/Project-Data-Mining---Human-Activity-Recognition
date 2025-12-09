# Human Activity Recognition (HAR) dengan Random Forest

Laporan singkat hasil notebook `HAR_RandomForest.ipynb` yang memanfaatkan dataset **UCI HAR Dataset** untuk klasifikasi aktivitas manusia menggunakan **RandomForestClassifier**.

## Alur Tahapan
- **Import library** — NumPy, pandas untuk data; matplotlib/seaborn untuk visualisasi; scikit-learn untuk preprocessing, modeling, dan evaluasi.
- **Load dataset & penamaan kolom**
  - Membaca `features.txt` untuk daftar nama fitur.
  - Membaca `activity_labels.txt` untuk peta `activity_id -> activity_name`.
  - Menyelesaikan duplikasi nama fitur dengan menambahkan suffix angka agar unik (pandas tidak menerima nama kolom duplikat).
  - Fungsi `load_split(split)` memuat `X_{split}.txt`, `y_{split}.txt`, dan `subject_{split}.txt`, lalu menggabungkan `subject`, `activity`, dan fitur menjadi satu DataFrame.
  - Menggabungkan train dan test (`train_df`, `test_df`) untuk eksplorasi; tetap gunakan split asli untuk training/testing model.
- **EDA ringkas**
  - Menampilkan beberapa baris awal.
  - Distribusi label aktivitas (countplot).
  - Cek missing values (hasil: tidak ada).
  - Statistik dasar untuk fitur mean/std akselerasi sumbu X/Y/Z.
  - Korelasi sederhana pada beberapa fitur awal (heatmap).
- **Preprocessing**
  - Encoding label aktivitas dengan `LabelEncoder`.
  - Standarisasi fitur dengan `StandardScaler` (fit di train, transform di test).
- **Training model**
  - `RandomForestClassifier` dengan `n_estimators=300`, `random_state=42`, `n_jobs=-1`; parameter lain default yang umum (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`).
- **Evaluasi**
  - Akurasi pada data test.
  - `classification_report` (precision/recall/F1 per kelas).
  - Confusion matrix (heatmap).
  - Feature importance: top 20 fitur paling berpengaruh ditampilkan dengan barplot.
- **Kesimpulan**
  - Random Forest mencapai akurasi tinggi pada data uji HAR.
  - Fitur domain waktu/frekuensi tertentu dominan; tuning lanjutan (jumlah pohon, kedalaman, `max_features`) atau model lain (Gradient Boosting/CNN) bisa dieksplor.

## Catatan Implementasi Kode
- **Penanganan nama fitur duplikat**: sebelum membaca `X_train/X_test`, setiap nama di `features.txt` dicek; jika sudah muncul, ditambah suffix `__n` agar unik, misal `tBodyAcc-mean()-X__1`. Ini mencegah error pandas “Duplicate names are not allowed.”
- **Logika `load_split`**:
  ```python
  def load_split(split: str):
      X = pd.read_csv(base_path / split / f"X_{split}.txt", sep=r"\s+", header=None, names=feature_names_unique)
      y = pd.read_csv(base_path / split / f"y_{split}.txt", sep=r"\s+", header=None, names=["activity_id"])
      subject = pd.read_csv(base_path / split / f"subject_{split}.txt", sep=r"\s+", header=None, names=["subject"])
      y["activity"] = y["activity_id"].map(label_map)
      return pd.concat([subject, y["activity"], X], axis=1), X, y["activity"]
  ```
  Fungsi ini mengembalikan: DataFrame gabungan (subject + label + fitur), matriks fitur mentah, dan label aktivitas dalam bentuk teks.

## Cara Menjalankan
1) Pastikan dependensi terpasang: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `nbformat` (untuk regenerasi notebook opsional).  
2) Buka `HAR_RandomForest.ipynb` di Jupyter, jalankan semua sel berurutan.  
3) Lihat metrik evaluasi dan plot (confusion matrix, feature importance) di akhir notebook.

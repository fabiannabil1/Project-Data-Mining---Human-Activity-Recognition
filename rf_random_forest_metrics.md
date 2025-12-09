## Parameter Utama Random Forest (sklearn RandomForestClassifier)
- `n_estimators`: jumlah pohon. Semakin banyak, model biasanya lebih stabil, tetapi training lebih lama.
- `max_depth`: batas kedalaman pohon. Batasi untuk menahan overfitting; `None` artinya sampai daun murni.
- `min_samples_split`: minimum sampel untuk memecah node. Lebih besar = pohon lebih hati-hati.
- `min_samples_leaf`: minimum sampel di daun. Nilai >1 mencegah daun terlalu kecil (kurangi overfitting).
- `max_features`: banyaknya fitur yang dicoba per split. Lebih kecil memberi variasi antar pohon; default `sqrt` untuk klasifikasi.
- `bootstrap`: sampling dengan pengembalian saat membuat tiap pohon. True membuat pohon lebih beragam.
- `class_weight`: penyeimbang kelas (mis. `balanced`) untuk data tidak seimbang.
- `random_state`: seed supaya hasil bisa diulang.
- `n_jobs`: jumlah core CPU; `-1` untuk pakai semua.

Contoh pengaturan singkat:
- Model cepat tapi cukup stabil: `RandomForestClassifier(n_estimators=200, max_depth=20, max_features='sqrt', random_state=42, n_jobs=-1)`.
- Kurangi overfitting pada data kecil: tambah `min_samples_leaf=3`, `min_samples_split=4`, dan batasi `max_depth`.
- Data tidak seimbang: tambahkan `class_weight='balanced'` agar kelas minoritas lebih diperhatikan.

## Istilah Metrik Klasifikasi
- **Accuracy**: bagian prediksi yang benar dibanding semua sampel.
- **Precision (per kelas)**: dari semua prediksi “kelas ini”, berapa yang benar.
- **Recall (per kelas)**: dari semua sampel yang benar-benar “kelas ini”, berapa yang tertebak benar.
- **F1-score (per kelas)**: gabungan precision dan recall (rata-rata harmonik); tinggi jika keduanya seimbang.
- **Macro avg**: rata-rata metrik semua kelas, tiap kelas dihitung sama penting.
- **Weighted avg**: rata-rata metrik dengan bobot sesuai jumlah sampel tiap kelas.
- **Support**: jumlah sampel asli di tiap kelas.
- **Confusion matrix**: tabel benar/salah prediksi per kelas (baris = label asli, kolom = prediksi).

## Tanda-Tanda Overfitting
- Akurasi train jauh lebih tinggi daripada akurasi test/validasi.
- F1/Precision/Recall train tinggi, tapi turun tajam di test.
- Confusion matrix test menunjukkan banyak salah klasifikasi walau train sempurna.
- Learning curve: performa train tinggi dan tetap naik, tetapi validasi mendatar atau menurun.
- Model terasa terlalu kompleks: pohon sangat dalam, daun dengan sangat sedikit sampel.

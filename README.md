# Deteksi Sekuens Promoter *E. coli*: KNN vs Random Forest

Proyek ini membandingkan dua algoritma klasifikasi, **K-Nearest Neighbors (KNN)** dan **Random Forest (RF)**, untuk mendeteksi sekuens promoter pada *E. coli*.

## Dataset

- **Sumber:** UCI Molecular Biology (Promoter Gene Sequences), https://archive.ics.uci.edu/dataset/67 (CC BY 4.0, DOI 10.24432/C5S01D)
- **Isi:** 106 sekuens DNA (53 promoter, 53 non-promoter), masing-masing 57 nukleotida (posisi -50 sampai +7)
- Data diunduh otomatis dari URL UCI saat notebook dijalankan, jadi tidak perlu disimpan di repositori.

## Alur pekerjaan

| Langkah | Isi |
|---|---|
| 0 | Persiapan (impor pustaka, `SEED = 42`) |
| 1 | Memuat data |
| 2 | Eksplorasi singkat |
| 3 | Encoding one-hot (57 x 4 = 228 fitur) |
| 4 | Evaluasi dasar (Repeated Stratified 10-Fold CV, 3 pengulangan) |
| 5 | Tuning hyperparameter (nested CV) |
| 6 | Uji signifikansi (Wilcoxon dan paired t-test) |
| 7 | Confusion matrix dan kurva ROC |
| 8 | Pengaruh nilai k pada KNN |
| 9 | Feature importance Random Forest |
| 10 | Melatih dan menyimpan model final |
| 11 | Fungsi prediksi |
| 12 | Mengunduh model |

## Cara menjalankan (Google Colab)

1. Buka https://colab.research.google.com
2. Pilih **File > Upload notebook**, lalu unggah `promoter_ecoli.ipynb`.
3. Pilih **Runtime > Run all**.

Tidak perlu instal apa pun. Untuk menjalankan di komputer sendiri:

```bash
pip install -r requirements.txt
jupyter notebook promoter_ecoli.ipynb
```

## Cara menjalankan aplikasi

Aplikasi web (`app.py`, dibuat dengan Streamlit) menerima sekuens DNA 57 nukleotida lalu menampilkan prediksi KNN dan Random Forest beserta peluang promoter dan grafik posisi penting.

1. Pastikan Python 3.9 atau lebih baru sudah terpasang.
2. Unduh atau clone repositori ini, lalu buka terminal di dalam foldernya.
3. Pasang pustaka:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
5. Buka alamat yang muncul di terminal (biasanya http://localhost:8501).
6. Tempel sekuens 57 huruf A/C/G/T (atau klik tombol contoh), lalu klik **Prediksi**.

Catatan: jika folder `model/` (hasil Langkah 10 notebook) tidak ada, aplikasi melatih model sendiri dari data UCI saat pertama dijalankan, sehingga memerlukan koneksi internet dan beberapa detik.

## Ringkasan hasil (nested CV)

| Model | Akurasi | Presisi | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0,787 | 0,730 | 0,944 | 0,818 | 0,906 |
| Random Forest | 0,915 | 0,928 | 0,906 | 0,915 | 0,981 |

- Random Forest unggul di hampir semua metrik. KNN hanya unggul pada recall, tetapi presisinya rendah.
- Selisih F1 sekitar 0,10 (Wilcoxon p = 0,0039; paired t-test p = 0,0023). Hanya ada 10 pasangan skor dan lipatan CV tidak independen, jadi p-value dibaca sebagai petunjuk.
- Posisi terpenting menurut Random Forest berada di sekitar kotak -35 (p-36 sampai p-34) dan kotak -10 (p-12), sesuai motif konsensus promoter σ70.

## Pembagian tugas

| Anggota | Akun GitHub | Bagian yang dikerjakan |
|---|---|---|
| (fella aghata putri zahwa) | @fellaaghata | Langkah 0 sampai 3 (data, eksplorasi, encoding) |
| (Shabrina Nur Amalia Suci) | @shabrinanuramaliasuci23-hash | Langkah 4 (evaluasi dasar) |
| (Khairina Nashita Salim) | @nananashitaa | Langkah 5 dan 6 (tuning, uji signifikansi) |
| (Miftahul Jannah) | @miftatahjnh26-star | Langkah 7 sampai 9 (Confusion matrix, ROC, pengaruh k, feature importance) |
| (Dwi Gitaputri Nurul Ilmi Hi. Jainal ) | @dwigitaaa23-wq | Langkah 10 sampai 12, kesimpulan, README, dan slide |

Kontribusi tiap anggota dapat dilihat pada riwayat commit dan tab **Insights > Contributors**.

## Struktur repositori

```
.
├── promoter_ecoli.ipynb   # notebook analisis
├── app.py                                # aplikasi web (Streamlit)
├── requirements.txt                      # daftar pustaka
├── README.md                             # dokumentasi ini
└── .gitignore
```

Folder `model/` dan berkas `model_promoter.zip` dihasilkan saat notebook dijalankan (Langkah 10 dan 12) dan tidak disimpan di repositori.

## Catatan

- Semua pembagian data dan model acak memakai `SEED = 42` sehingga hasil dapat direproduksi.
- Skor yang dilaporkan berasal dari nested CV, bukan dari model final yang dilatih pada seluruh data.

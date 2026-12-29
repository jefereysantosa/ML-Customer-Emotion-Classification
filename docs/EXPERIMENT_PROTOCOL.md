# Protokol Eksperimen

## 1. Prinsip evaluasi

Macro-F1 adalah satu-satunya metrik seleksi model. Accuracy, balanced accuracy, precision/recall per kelas, confusion matrix, log loss, dan kalibrasi hanya menjadi diagnostik atau informasi tambahan.

Model final dipilih berdasarkan rata-rata Macro-F1 seluruh fold Random Split. Stabilitas antar-fold dan analisis kesalahan menjadi pengikat bila perbedaan kandidat kecil. Kualitas kalibrasi dan kompleksitas inferensi dipertimbangkan untuk penerapan, bukan sebagai metrik seleksi tambahan.

## 2. Urutan pipeline

1. Verifikasi sumber, lisensi, hash, skema, dan distribusi data.
2. Audit missing values, duplikasi, karakter, panjang teks, dan metadata.
3. Bentuk versi data `raw`, `deduplicated`, dan `without_ambiguous` untuk ablasi.
4. Lakukan 5-fold `StratifiedKFold` dengan `shuffle=True` dan seed 42.
5. Fit normalisasi fitur, kosakata, TF-IDF, dan pemilihan parameter hanya pada data latih fold.
6. Lakukan tuning dengan validasi di dalam data latih, bukan pada data uji fold.
7. Bandingkan dua baseline dan tiga kandidat dengan konfigurasi dari `configs/config.yaml`.
8. Simpan prediksi out-of-fold, metrik per fold, parameter, versi data, dan artefak ke MLflow.
9. Jalankan ablasi, bootstrap 95%, analisis kesalahan, dan kalibrasi.
10. Aktifkan Group Split hanya bila kondisi proposal terpenuhi dan catat alasannya.
11. Pilih satu model final, uji inferensi, kemas, lalu lakukan registrasi dan rilis manual.

## 3. Pencegahan data leakage

- `Customer Review` adalah satu-satunya masukan model utama.
- `Product Name` hanya menjadi group identifier pada evaluasi bersyarat.
- `Customer Rating` hanya digunakan oleh baseline metadata.
- `Sentiment`, `Category`, dan metadata produk lain tidak masuk ke model utama.
- Deduplikasi exact setelah normalisasi dilakukan sebelum splitting.
- Setiap `normalized_review` hanya boleh berada pada satu unit analisis.
- Vectorizer, preprocessing, feature selection, dan tuning harus berada dalam pipeline yang di-fit ulang pada setiap fold.
- Test fold tidak boleh memengaruhi pilihan parameter atau pembersihan.

## 4. Kandidat dan baseline

| Nama run | Masukan | Peran |
|---|---|---|
| `majority_class` | Label data latih | Mengukur tambahan manfaat terhadap kelas dominan |
| `rating_only_logistic` | `Customer Rating` | Menguji shortcut learning berbasis rating |
| `multinomial_naive_bayes` | TF-IDF ulasan | Kandidat generatif dan baseline probabilistik |
| `logistic_regression` | TF-IDF ulasan | Kandidat diskriminatif dengan probabilitas |
| `linear_svm` | TF-IDF ulasan | Kandidat maksimasi margin; perlu kalibrasi untuk probabilitas |

Decision Tree, Random Forest, XGBoost, ANN, BiLSTM, BERT, AutoML, model pralatih, dan layanan prediksi eksternal tidak menjadi bagian eksperimen inti.

## 5. Ablasi dan analisis kesalahan

Ablasi membandingkan:

- `raw`: data awal setelah validasi minimum;
- `deduplicated`: setelah duplikat baris dan teks berlabel konsisten direduksi;
- `without_ambiguous`: himpunan ambigu dikeluarkan dari unit analisis.

Analisis kesalahan memprioritaskan pasangan `Happy–Love` dan `Fear–Sadness`, recall kelas minoritas, serta kelompok konflik label. Hasil per fold wajib disimpan agar variasi tidak tersembunyi oleh rata-rata.

Bootstrap dilakukan pada prediksi out-of-fold dengan seed 42 untuk memperoleh interval kepercayaan 95% Macro-F1. Simpan jumlah resampling, seed, batas bawah, estimasi titik, dan batas atas.

## 6. Group Split bersyarat

Protokol awal selalu Random Split. Group Split hanya dijalankan bila Macro-F1 awal rendah atau confusion matrix menunjukkan kesalahan serius. Sebelum aktivasi, tim terlebih dahulu mengaudit preprocessing, duplikasi, dan kelas lemah, kemudian mengevaluasi ulang perbaikannya.

Aktivasi harus dicatat dalam run dan laporan dengan informasi:

- alasan dan bukti aktivasi;
- `Product Name` sebagai `group_id`;
- metode `StratifiedGroupKFold` 5-fold;
- fallback `GroupKFold` bila stratifikasi tidak memungkinkan;
- perbedaan distribusi kelas setiap fold;
- perbandingan hasil dengan Random Split dan dugaan optimistic bias.

`macro_f1_threshold` pada konfigurasi awal bernilai `null`. Tim harus menetapkan kriteria operasional sebelum melihat hasil akhir atau mendokumentasikan keputusan berbasis confusion matrix secara eksplisit.

## 7. Kalibrasi dan indikator peninjauan

Linear SVM menghasilkan skor keputusan; probabilitas diperoleh melalui kalibrasi pada data latih. Logistic Regression dan Multinomial Naive Bayes tetap diperiksa kualitas probabilitasnya.

Ambang `review_threshold` belum ditetapkan. Ambang harus dipilih dari data validasi, dicatat bersama model, dan tidak dituning pada data uji. Keluaran aplikasi terdiri atas label, skor keyakinan, dan boolean `needs_review`. Indikator ini menandai keyakinan model yang rendah, bukan kebenaran psikologis.

## 8. Konvensi MLflow

Setiap run mencatat:

- nama kandidat, versi data, varian preprocessing, dan seed;
- strategi split serta alasan aktivasi Group Split bila ada;
- parameter TF-IDF dan classifier;
- Macro-F1 per fold, rata-rata, dan simpangan antar-fold;
- recall per kelas, log loss bila tersedia, serta confusion matrix;
- prediksi out-of-fold dan interval bootstrap;
- pipeline lengkap, model, dan laporan analisis kesalahan.

Gunakan nama run `<data_version>_<preprocessing>_<model>_<split>_seed42`. Satu model final dikemas sebagai MLflow Model yang memuat preprocessing dan TF-IDF bersama classifier.

Transisi registry mengikuti `development → staging → production → archived` setelah pemeriksaan metrik, analisis kesalahan, kalibrasi, dan pengujian inferensi. Rilis dan rollback dilakukan manual.

## 9. Kriteria penerapan

Sebelum rilis, periksa:

- ekivalensi transformasi training dan inferensi;
- input kosong, teks sangat pendek, dan karakter tidak dikenal;
- unggahan CSV serta validasi kolom `Customer Review`;
- label, skor keyakinan, dan indikator `needs_review`;
- replikasi inferensi dalam container;
- profil panjang teks, karakter tidak dikenal, dan distribusi prediksi untuk monitoring;
- prosedur rollback ke versi registry sebelumnya.

Retraining hanya dilakukan dari ulasan baru berlabel yang telah dikurasi dan dievaluasi ulang memakai protokol yang sama. Hasil negatif tetap dilaporkan.

# Kontrak Data untuk Modeling

Dokumen ini menjadi penghubung antara bidang Data/Text Preprocessing dan bidang Modeling. Acuan metodologinya adalah proposal final, `docs/DATASET.md`, dan `docs/EXPERIMENT_PROTOCOL.md`.

## Artefak masukan

| Artefak | Fungsi |
|---|---|
| `data/processed/raw.csv` | Varian data awal tervalidasi untuk ablasi |
| `data/processed/deduplicated.csv` | Varian setelah exact dan normalized deduplication |
| `data/processed/without_ambiguous.csv` | Varian deduplicated tanpa grup konflik |
| `data/processed/variant_manifest.json` | Dimensi, distribusi, aturan, dan SHA-256 varian |
| `data/processed/preprocessing_report.json` | Processing report dan 17 integrity checks |
| `data/interim/ambiguous_reviews.csv` | Observasi konflik beserta posisi sumber |
| `data/interim/ambiguous_summary.json` | Ringkasan 27 grup konflik dan expected count |
| `data/interim/provenance/` | Pemetaan observasi sumber untuk setiap tahap penggabungan |

File CSV dan JSON bersifat lokal dan tidak disimpan ke Git. Modeling harus membaca manifest yang dihasilkan bersama CSV, bukan menyalin angka atau hash secara manual ke kode.

## Kontrak kolom

| Kolom | Tipe konsep | Penggunaan untuk modeling |
|---|---|---|
| `Category` | Kategorikal | EDA saja; bukan fitur model utama |
| `Product Name` | Kategorikal | `group_id` hanya untuk Group Split bersyarat |
| `Location` | Kategorikal | EDA saja; bukan fitur prediksi |
| `Price` | Numerik | Audit/EDA; bukan fitur model utama |
| `Overall Rating` | Numerik | Metadata agregat produk; bukan fitur dan berbeda dari rating individual |
| `Number Sold` | Numerik | Audit/EDA; bukan fitur model utama |
| `Total Review` | Numerik | Metadata produk; bukan fitur model utama |
| `Customer Rating` | Numerik | Hanya untuk baseline rating-only dan analisis deskriptif |
| `Customer Review` | Teks | Satu-satunya masukan utama X untuk TF-IDF dan kandidat model |
| `Sentiment` | Kategorikal | Bukan target dan bukan fitur model utama |
| `Emotion` | Kategorikal | Target y: Happy, Love, Anger, Fear, atau Sadness |
| `normalized_review` | Teks/null | Kunci audit dan deduplikasi; bukan fitur metadata tambahan |

`normalized_review` hanya tersedia pada varian hasil preprocessing. Jika modeling melakukan eksperimen normalisasi teks, transformasi fitur harus diimplementasikan dalam pipeline dan di-fit pada data latih fold.

## Kontrak varian

| Varian | Exact duplicates | Duplikat konsisten | Konflik label | Peran |
|---|---|---|---|---|
| `raw` | Masih ada | Masih ada | Masih ada | Mengukur hasil pada data awal tervalidasi |
| `deduplicated` | Dikurangi | Digabung | Dipertahankan sebagai himpunan ambigu | Mengukur dampak deduplikasi tanpa membuang konflik |
| `without_ambiguous` | Dikurangi | Digabung | Dikeluarkan | Mengukur dampak tambahan pengeluaran grup ambigu |

Ketiga varian wajib diperlakukan sebagai ablasi. Tidak ada varian yang diasumsikan unggul sebelum evaluasi. Nama varian dan versi/hash file harus dicatat pada setiap run MLflow.

## Aturan penggunaan untuk training dan evaluasi

1. Evaluasi awal menggunakan 5-fold `StratifiedKFold`, `shuffle=True`, dan seed 42.
2. Tuning menggunakan validasi di dalam data latih fold, bukan test fold.
3. Preprocessing fitur, kosakata, TF-IDF, feature selection, dan tuning di-fit hanya pada data latih.
4. `Customer Review` adalah satu-satunya input kandidat model utama.
5. `Customer Rating` hanya boleh digunakan oleh baseline rating-only.
6. `Product Name` tidak boleh menjadi fitur prediksi.
7. Group Split berbasis `Product Name` hanya diaktifkan setelah kondisi proposal terpenuhi dan alasannya dicatat.
8. Macro-F1 adalah satu-satunya metrik seleksi model.
9. Pemilihan varian atau kandidat tidak boleh disesuaikan berdasarkan test fold.
10. Satu model final dipilih setelah seluruh eksperimen dan analisis kesalahan selesai.

## Contoh pemisahan input

```python
from customer_emotion.data.audit import load_dataset

frame = load_dataset("data/processed/deduplicated.csv")
X = frame["Customer Review"]
y = frame["Emotion"]

# Hanya sediakan groups ketika Group Split bersyarat telah diaktifkan.
groups = frame["Product Name"]
```

Penggunaan `groups` pada contoh tidak mengaktifkan Group Split secara otomatis. Protokol aktivasi tetap mengikuti `configs/config.yaml` dan keputusan evaluasi tim.

## Pemeriksaan sebelum handoff diterima

- `variant_manifest.json` tersedia dan rekonsiliasinya bernilai `true`.
- Hash file yang dibaca modeling sama dengan hash pada manifest.
- `preprocessing_report.json` menunjukkan 17 integrity checks lulus.
- Varian `without_ambiguous` tidak memiliki grup konflik tersisa.
- Label hanya berasal dari lima emosi yang ditetapkan.
- Data mentah tidak berubah selama preprocessing.
- Hasil dua eksekusi pipeline bersifat deterministik.

Jika pemeriksaan gagal, modeling harus menghentikan eksperimen dan mengembalikan temuan ke bidang data beserta nama varian, hash file, dan check yang gagal.

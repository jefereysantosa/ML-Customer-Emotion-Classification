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

## Ringkasan manifest aktual

CSV sumber resmi memiliki SHA-256 `1dfdde6bb169ad57aab4211ecf45a75a4111b774ab43932f6d39c349bfd92bde`.

| Varian | Baris | Kolom | SHA-256 |
|---|---:|---:|---|
| `raw` | 5.400 | 11 | `05e330ffca70680814e73007c4ea350b7b51a2d77916629cadae6e35c7aa751d` |
| `deduplicated` | 5.318 | 12 | `d043c62467efbab654ae01cc9ec9c4f26c3e7d5b2362185c611c4a77bbc521ea` |
| `without_ambiguous` | 5.261 | 12 | `c053bcfc5ced1012eb8ae7901686c563fcc11148c4810c83c9f2f2bd84f65654` |

Ringkasan processing yang terkait dengan hash tersebut:

- Exact deduplication menghapus 7 observasi redundan dari 6 grup.
- Normalized merge menghapus 75 observasi redundan.
- Himpunan ambigu mencakup 27 grup dan 57 observasi.
- Seluruh 17 integrity checks lulus dan hasil dua eksekusi bersifat deterministik.

Jika pipeline dijalankan ulang setelah perubahan kode atau konfigurasi, modeling harus memakai manifest terbaru dan memperbarui identitas data pada run. Tabel ini adalah ringkasan hasil saat handoff, sedangkan `variant_manifest.json` tetap menjadi sumber kebenaran mesin.

### Verifikasi hash sebelum training

```python
import json
from hashlib import sha256
from pathlib import Path

variant_name = "deduplicated"
processed_dir = Path("data/processed")
manifest = json.loads((processed_dir / "variant_manifest.json").read_text())
variant_path = processed_dir / f"{variant_name}.csv"
expected_hash = manifest["variants"][variant_name]["file"]["sha256"]
actual_hash = sha256(variant_path.read_bytes()).hexdigest()
if actual_hash != expected_hash:
    raise ValueError(f"Hash {variant_name} tidak sesuai: {actual_hash} != {expected_hash}")
```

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

## Catatan operasional untuk modeling

### Identitas data pada MLflow

Gunakan `data_version` yang memuat nama varian dan awalan hash, misalnya:

```text
deduplicated_d043c62467ef
```

Setiap run mencatat sekurang-kurangnya:

- `data_variant`, `data_version`, dan `data_sha256`.
- SHA-256 CSV sumber.
- Jumlah baris dan distribusi label.
- Varian normalisasi preprocessing.
- Konfigurasi split, fold, dan random seed.
- Jumlah grup konflik yang tersisa pada varian tersebut.

Gunakan pola nama run dari `docs/EXPERIMENT_PROTOCOL.md`: `<data_version>_<preprocessing>_<model>_<split>_seed42`.

### Urutan eksperimen

1. Bentuk majority baseline dan rating-only baseline sesuai perannya.
2. Bentuk pipeline dasar dan split reprodusibel.
3. Latih Multinomial Naive Bayes, Logistic Regression, dan Linear SVM.
4. Bandingkan varian preprocessing minimal dan case-folded sesuai konfigurasi.
5. Jalankan ablasi raw, deduplicated, dan without_ambiguous.
6. Simpan prediksi out-of-fold untuk bootstrap dan analisis kesalahan.
7. Pilih satu model final setelah hasil per fold dan analisis kesalahan diperiksa.

Tidak ada kandidat atau varian yang diasumsikan superior sebelum eksperimen. Hasil negatif tetap diserahkan ke evaluasi.

### Interpretasi ablasi dan leakage

Varian deduplicated dan without_ambiguous telah menjalani deduplikasi global sebelum splitting. Untuk ablasi raw, tim harus melaporkan potensi duplikat yang melintasi fold sebagai bagian interpretasi dan optimistic bias. Data atau keputusan pembersihan tidak boleh diubah setelah melihat test fold.

Konflik label pada deduplicated bukan label yang sudah diputuskan benar. Pengeluarannya pada without_ambiguous adalah perlakuan ablasi, bukan adjudikasi kelas yang benar.

### Serah terima ke bidang evaluasi

Untuk setiap kandidat, modeling menyerahkan:

- MLflow run ID dan identitas data lengkap.
- Parameter TF-IDF dan classifier.
- Pipeline atau artefak model kandidat.
- Prediksi out-of-fold beserta fold dan posisi observasi.
- Macro-F1 setiap fold dan diagnostik yang tersedia.
- Catatan kelas lemah, konflik, atau anomali yang ditemukan.

Bidang evaluasi menggunakan keluaran tersebut untuk confusion matrix, bootstrap 95%, analisis Happy–Love dan Fear–Sadness, ablasi, kalibrasi, serta keputusan Group Split bersyarat.

## Pemeriksaan sebelum handoff diterima

- `variant_manifest.json` tersedia dan rekonsiliasinya bernilai `true`.
- Hash file yang dibaca modeling sama dengan hash pada manifest.
- `preprocessing_report.json` menunjukkan 17 integrity checks lulus.
- Varian `without_ambiguous` tidak memiliki grup konflik tersisa.
- Label hanya berasal dari lima emosi yang ditetapkan.
- Data mentah tidak berubah selama preprocessing.
- Hasil dua eksekusi pipeline bersifat deterministik.

Jika pemeriksaan gagal, modeling harus menghentikan eksperimen dan mengembalikan temuan ke bidang data beserta nama varian, hash file, dan check yang gagal.

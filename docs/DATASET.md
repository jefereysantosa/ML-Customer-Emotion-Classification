# Dataset PRDECT-ID

## Sumber dan atribusi

- **Nama:** Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) Dataset
- **Versi:** 1
- **Pencipta:** Sutoyo, R., Chowanda, A., Achmad, S., Andangsari, E. W., Isa, S. M., Soetandar, J. P., Andres, J. R., Richard, R., Hadiwijaya, M. A., Andrews, D., & Pirdaus, F. P.
- **Repositori:** [Mendeley Data](https://data.mendeley.com/datasets/574v66hf2v/1)
- **DOI dataset:** [10.17632/574v66hf2v.1](https://doi.org/10.17632/574v66hf2v.1)
- **Tanggal publikasi:** 19 Mei 2022
- **Lisensi:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Artikel terkait:** Sutoyo dkk. (2022), *PRDECT-ID: Indonesian product reviews dataset for emotions classification tasks*, Data in Brief, 44, 108554. [https://doi.org/10.1016/j.dib.2022.108554](https://doi.org/10.1016/j.dib.2022.108554)

DOI `10.17632/574v66hf2v.1` merujuk pada dataset versi 1, sedangkan DOI `10.1016/j.dib.2022.108554` merujuk pada artikel Data in Brief.

### Sitasi dataset

> Sutoyo, R., Chowanda, A., Achmad, S., Andangsari, E. W., Isa, S. M., Soetandar, J. P., Andres, J. R., Richard, R., Hadiwijaya, M. A., Andrews, D., & Pirdaus, F. P. (2022). *Product Reviews Dataset for Emotions Classification Tasks - Indonesian (PRDECT-ID) Dataset* (Versi 1) [Set data]. Mendeley Data. https://doi.org/10.17632/574v66hf2v.1

### Teks atribusi

> PRDECT-ID Dataset versi 1 oleh Sutoyo dkk. (2022), melalui Mendeley Data, https://doi.org/10.17632/574v66hf2v.1, digunakan berdasarkan lisensi Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/.

Setiap luaran yang menggunakan atau mengadaptasi dataset harus mempertahankan atribusi pencipta, tautan sumber atau DOI dataset, dan lisensi. Hasil adaptasi juga harus menjelaskan perubahan yang dilakukan. Data diperoleh dari repositori resmi, bukan scraping Tokopedia.

## Berkas dan pemeriksaan awal

Simpan CSV asli sebagai:

```text
data/raw/PRDECT-ID Dataset.csv
```

Audit awal harus mencatat nama berkas, ukuran, hash SHA-256, waktu unduh, jumlah baris, dan nama kolom. Proposal menetapkan ekspektasi 5.400 observasi dan 11 atribut; perbedaan harus dilaporkan dan diselesaikan sebelum pelatihan.

## Menjalankan audit dan preprocessing

Siapkan environment dan letakkan CSV resmi sesuai bagian sebelumnya. Semua perintah berikut dijalankan dari root proyek.

### CLI langsung

```bash
python scripts/run_audit.py --config configs/config.yaml
python scripts/prepare_data.py --config configs/config.yaml
```

`run_audit.py` memvalidasi sumber dan skema lalu membuat laporan audit. `prepare_data.py` membentuk varian data setelah expected conflict count dan 17 integrity checks lulus.

### MLflow Projects

```bash
mlflow run . -e audit --env-manager local -P config=configs/config.yaml
mlflow run . -e prepare --env-manager local -P config=configs/config.yaml
```

Tracking menggunakan `sqlite:///mlflow.db` secara default. `MLFLOW_TRACKING_URI` dapat diubah melalui environment atau `.env`. Run MLflow dan database lokal tidak disimpan ke Git.

### Notebook audit dan EDA

Buka `notebooks/01_data_audit_eda.ipynb` pada editor yang mendukung Jupyter dan jalankan seluruh sel dari awal. Notebook dapat menemukan root proyek ketika dijalankan dari root maupun folder `notebooks`. Notebook memakai fungsi dari `src/` dan menambahkan visualisasi, hasil deduplikasi, konflik, serta perbandingan distribusi varian.

### Konfigurasi lokasi keluaran

| Konfigurasi | Default |
|---|---|
| `audit.output_dir` | `artifacts/audit` |
| `preprocessing.processed_output_dir` | `data/processed` |
| `preprocessing.provenance_output_dir` | `data/interim/provenance` |
| `deduplication.ambiguous_output_path` | `data/interim/ambiguous_reviews.csv` |
| `mlflow.tracking_uri` | `sqlite:///mlflow.db` |

### Artefak audit

`run_audit.py` menghasilkan:

```text
artifacts/audit/
├── audit_report.json
├── structural_audit.csv
├── numeric_range_audit.csv
├── emotion_distribution.csv
├── metadata_distribution.csv
├── rating_emotion_summary.csv
├── rating_emotion_distribution.csv
├── review_length_summary.csv
├── token_ngram_frequency.csv
├── text_character_frequencies.csv
├── slang_candidates.csv
├── short_review_examples.csv
└── exact_duplicate_groups.csv
```

Notebook menambahkan:

```text
artifacts/audit/
├── deduplication_summary.csv
├── conflict_group_summary.csv
├── emotion_variant_distribution.csv
└── figures/
    ├── emotion_distribution.png
    ├── metadata_distribution.png
    ├── rating_emotion_boxplot.png
    ├── review_length_distributions.png
    ├── top_unigrams.png
    └── emotion_distribution_by_variant.png
```

### Varian data, provenance, dan manifest

```text
data/processed/
├── raw.csv
├── deduplicated.csv
├── without_ambiguous.csv
├── preprocessing_report.json
└── variant_manifest.json

data/interim/
├── ambiguous_reviews.csv
├── ambiguous_summary.json
└── provenance/
    ├── exact_duplicate_provenance.csv
    └── normalized_merge_provenance.csv
```

`raw.csv` adalah data awal tervalidasi untuk ablasi. `deduplicated.csv` telah melalui exact dan normalized deduplication serta memuat `normalized_review`. `without_ambiguous.csv` tidak memiliki konflik label tersisa.

`variant_manifest.json` menjadi acuan dimensi, distribusi emosi, aturan pembersihan, dan SHA-256 setiap varian. Posisi pada exact provenance mengacu ke input mentah, normalized provenance mengacu ke data setelah exact deduplication, dan posisi himpunan ambigu mengacu ke input deduplicated.

Seluruh CSV, JSON hasil, PNG, provenance, dan database MLflow adalah keluaran lokal yang di-ignore Git.

## Kontrak kolom

| Kolom | Penggunaan |
|---|---|
| `Category` | Audit dan EDA; bukan fitur model utama |
| `Product Name` | `group_id` untuk Group Split bersyarat; bukan fitur prediksi |
| `Location` | Audit metadata dan EDA |
| `Price` | Audit rentang nilai dan EDA |
| `Overall Rating` | Audit metadata; berbeda dari rating individual |
| `Number Sold` | Audit rentang nilai dan EDA |
| `Total Review` | Audit metadata dan EDA |
| `Customer Rating` | Baseline rating dan analisis hubungan dengan emosi saja |
| `Customer Review` | Masukan utama TF-IDF dan kandidat model |
| `Sentiment` | Bukan target dan bukan fitur model utama |
| `Emotion` | Target klasifikasi: Happy, Love, Anger, Fear, Sadness |

## Audit dan pembersihan

Audit mencakup tipe data, missing values, exact duplicates, rentang numerik, distribusi panjang ulasan, frekuensi token, karakter nonstandar, slang, tanda baca, kapitalisasi, dan asosiasi rating dengan label emosi.

Tiga hasil pembersihan harus dibedakan:

1. Duplikat baris penuh direduksi menjadi satu observasi.
2. Teks identik setelah case folding dan whitespace normalization dengan label konsisten digabung.
3. Teks identik dengan label berbeda dipisahkan sebagai himpunan ambigu, bukan dipaksakan menjadi satu label.

Proposal mencatat **27 kelompok konflik label** pada `PRDECT-ID Dataset.csv`. Implementasi audit harus mereproduksi angka tersebut dan menyimpan aturan, skrip, serta ringkasan agregat sebagai artefak. Jika hasil berbeda, hentikan pipeline dan periksa versi data serta normalisasi sebelum melanjutkan.

Pembersihan ditetapkan sebelum pembagian akhir. Deduplikasi global dilakukan sebelum cross-validation agar teks identik tidak melintasi fold. Pengendalian ini hanya mencakup duplikasi persis setelah normalisasi yang ditetapkan, bukan near-duplicate semantik.

## Hasil audit dan preprocessing aktual

Hasil berikut diverifikasi pada CSV resmi PRDECT-ID versi 1 dengan SHA-256 `1dfdde6bb169ad57aab4211ecf45a75a4111b774ab43932f6d39c349bfd92bde`.

### Kualitas data dan rekonsiliasi

- Dataset memiliki 5.400 observasi dan 11 atribut.
- Audit menemukan 0 null values dan 0 blank strings.
- Terdapat 6 grup exact duplicate dengan 7 observasi redundan.
- Exact deduplication menghasilkan 5.393 observasi.
- Penggabungan normalized review berlabel konsisten mereduksi 75 observasi dan menghasilkan 5.318 observasi.
- Terdapat 27 grup konflik yang mencakup 57 observasi.
- Pengeluaran grup ambigu menghasilkan 5.261 observasi without_ambiguous.
- Seluruh 17 integrity checks lulus. Dua eksekusi pada data yang sama menghasilkan keluaran deterministik.

| Tahap | Observasi | Reduksi dari tahap sebelumnya |
|---|---:|---:|
| Raw tervalidasi | 5.400 | — |
| Setelah exact deduplication | 5.393 | 7 |
| Setelah normalized deduplication | 5.318 | 75 |
| Without ambiguous | 5.261 | 57 |

Total reduksi dari raw hingga without_ambiguous adalah 139 observasi. Kolom `normalized_review` pada varian hasil preprocessing adalah kunci audit/deduplikasi, bukan target atau tambahan fitur metadata.

### Distribusi emosi per varian

| Emosi | Raw | Deduplicated | Without ambiguous |
|---|---:|---:|---:|
| Happy | 1.770 | 1.749 | 1.746 |
| Love | 809 | 797 | 793 |
| Anger | 699 | 682 | 664 |
| Fear | 920 | 907 | 890 |
| Sadness | 1.202 | 1.183 | 1.168 |
| **Total** | **5.400** | **5.318** | **5.261** |

Hash setiap varian, provenance, dan laporan lengkap tersedia pada `data/processed/variant_manifest.json` serta `data/processed/preprocessing_report.json`. Detail grup konflik tersedia pada `data/interim/ambiguous_summary.json`.

## Batas interpretasi

- Pengumpulan PRDECT-ID dilakukan secara selektif untuk memperoleh distribusi label. Distribusi emosi dataset tidak dapat digeneralisasi sebagai distribusi seluruh pelanggan Tokopedia.
- Deduplikasi hanya mencakup duplikat baris penuh dan teks identik setelah case folding serta whitespace normalization. Near-duplicate semantik tidak dianggap selesai oleh aturan ini.
- Kebijakan `keep_first` mempertahankan observasi pertama untuk konsistensi dan reproduksibilitas; kebijakan tersebut bukan bukti bahwa observasi pertama memiliki kualitas atau metadata terbaik. Seluruh asal observasi tetap tersedia pada provenance.
- Konflik label tidak dipaksakan menjadi satu label. Konflik tetap berada pada varian deduplicated dan hanya dikeluarkan pada varian without_ambiguous untuk ablasi.
- Kandidat slang dari heuristik adalah bahan review, bukan kamus atau aturan preprocessing final.
- Audit dan EDA global bersifat deskriptif. Normalisasi fitur, kosakata, TF-IDF, feature selection, dan tuning model tetap harus di-fit hanya pada data latih setiap fold.
- Hasil preprocessing bukan metrik performa model. Generalisasi model baru dapat dinilai setelah evaluasi sesuai proposal, dengan Group Split tetap bersyarat.
- Prediksi maupun EDA merepresentasikan ekspresi emosi dalam teks, bukan kondisi psikologis atau karakter penulis.

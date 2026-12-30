# Customer Emotion Classification — Group 8

Proyek Machine Learning untuk mengklasifikasikan ekspresi emosi pada ulasan produk berbahasa Indonesia dari **PRDECT-ID** menjadi `Happy`, `Love`, `Anger`, `Fear`, atau `Sadness`.

Acuan utama implementasi adalah [proposal final Group 8](docs/proposal/Proposal%20Project%20ALP%20ML%20Customer%20Emotion%20Classification%20-%20Group%208.pdf). Prediksi merepresentasikan ekspresi emosi dalam teks, bukan kondisi psikologis atau karakter penulis.

## Status pengerjaan

Workspace saat ini mencakup pipeline audit, EDA, preprocessing, dan pengujian integritas yang telah dijalankan pada PRDECT-ID resmi. Hasil pembersihan menghasilkan 5.318 observasi deduplicated dan 5.261 observasi without_ambiguous, dengan 27 grup konflik yang terdokumentasi. Rinciannya tersedia di [hasil aktual dataset](docs/DATASET.md#hasil-audit-dan-preprocessing-aktual). Pelatihan kandidat, evaluasi, pemilihan model final, dan integrasi inferensi menjadi tahap berikutnya; belum ada metrik performa atau model final.

## Tujuan penggunaan

Aplikasi menjadi *decision support* untuk triase ulasan serta prioritisasi evaluasi produk dan pelayanan UMKM, terkait SDG 8 target 8.3. Keputusan tindak lanjut tetap berada pada pengguna; luaran proyek tidak membuat klaim kausal terhadap pendapatan atau lapangan kerja.

## Keputusan dari proposal

| Aspek | Ketentuan |
|---|---|
| Dataset | PRDECT-ID versi 1, 5.400 ulasan, 11 atribut |
| Masukan utama | `Customer Review` |
| Target | `Emotion` |
| Fitur | TF-IDF unigram dan bigram |
| Kandidat | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Baseline | Majority class dan Logistic Regression dengan `Customer Rating` saja |
| Evaluasi awal | 5-fold `StratifiedKFold`, random split, seed 42 |
| Evaluasi bersyarat | `StratifiedGroupKFold` berdasarkan `Product Name`, fallback `GroupKFold` |
| Metrik seleksi | **Macro-F1 saja** |
| Diagnostik | Precision/recall per kelas, confusion matrix, log loss, kalibrasi |
| Ketidakpastian | Bootstrap 95% pada prediksi out-of-fold dan indikator perlu ditinjau |
| Penerapan | MLflow, Streamlit, Docker, monitoring drift, rilis dan rollback manual |

Detail prosedur tersedia di [EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Struktur proyek

```text
.
├── .github/workflows/       # CI pengujian, lint, build paket dan image
├── app/                     # Antarmuka web Streamlit non-CLI
├── artifacts/               # Audit, evaluasi, model, dan monitoring (lokal)
│   ├── audit/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   └── monitoring/
├── configs/                 # Seluruh konfigurasi eksperimen
├── data/                    # Data lokal; isi tidak disimpan ke Git
│   ├── raw/                 # CSV asli PRDECT-ID
│   ├── interim/             # Data antara dan himpunan ambigu
│   ├── processed/           # Data siap latih/evaluasi
│   └── external/            # Ulasan baru berlabel untuk retraining terkontrol
├── docs/                    # Proposal, dataset, protokol, dan koordinasi tim
├── notebooks/               # EDA, eksperimen, dan analisis kesalahan
├── scripts/                 # Entry point audit sampai monitoring
├── src/customer_emotion/    # Kode reusable
│   ├── data/                # Skema, audit, deduplikasi, himpunan ambigu
│   ├── preprocessing/       # Normalisasi dan strategi splitting
│   ├── features/            # Konstruksi TF-IDF
│   ├── models/              # Baseline, kandidat, kalibrasi, registry
│   ├── evaluation/          # Metrik, bootstrap, ablasi, analisis kesalahan
│   ├── inference/           # Kontrak inferensi satu ulasan dan CSV
│   ├── monitoring/          # Profil referensi dan deteksi drift
│   └── training.py          # Orkestrasi training dan MLflow Tracking
├── tests/                   # Unit, integrasi, dan data uji kecil
├── Dockerfile               # Image aplikasi dan model final
├── MLproject                # Entry point MLflow Projects
└── pyproject.toml           # Paket, dependensi, lint, dan pytest
```

## Persiapan lingkungan

Gunakan Python 3.11, 3.12, atau 3.13. Docker memakai Python 3.12.

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Untuk PowerShell, aktivasi environment menggunakan `.venv\Scripts\Activate.ps1`.

Salin `.env.example` menjadi `.env` bila perlu mengubah MLflow Tracking URI lokal. File `.env` tidak disimpan ke Git.

## Penempatan dataset

1. Unduh PRDECT-ID versi 1 dari [Mendeley Data](https://data.mendeley.com/datasets/574v66hf2v/1).
2. Simpan berkas sebagai `data/raw/PRDECT-ID Dataset.csv`.
3. Periksa atribusi, lisensi CC BY 4.0, dan 11 nama kolom berdasarkan [panduan dataset](docs/DATASET.md).
4. Jangan mengunggah CSV mentah atau data hasil pembersihan ke Git.
5. Untuk penggunaan data pada training, ikuti [kontrak data modeling](docs/MODELING_HANDOFF.md).

## Menjalankan audit dan preprocessing

Audit dan preprocessing dapat dijalankan langsung dengan CLI:

```bash
python scripts/run_audit.py --config configs/config.yaml
python scripts/prepare_data.py --config configs/config.yaml
```

Atau melalui MLflow Projects dengan environment lokal yang sudah disiapkan:

```bash
mlflow run . -e audit --env-manager local -P config=configs/config.yaml
mlflow run . -e prepare --env-manager local -P config=configs/config.yaml
```

Audit menghasilkan JSON, CSV, dan visualisasi melalui `notebooks/01_data_audit_eda.ipynb`. Preprocessing menghasilkan tiga varian data, himpunan ambigu, provenance, processing report, dan manifest hash. Daftar lengkap lokasi keluaran tersedia di [panduan dataset](docs/DATASET.md#menjalankan-audit-dan-preprocessing).

MLflow Tracking menggunakan SQLite `sqlite:///mlflow.db` secara default. Database dan seluruh data/artefak lokal di-ignore Git.

Entry point berikut disediakan untuk tahap modeling dan penerapan berikutnya:

```bash
mlflow run . -e train --env-manager local
mlflow run . -e evaluate --env-manager local
mlflow run . -e register --env-manager local -P run_id=RUN_ID
mlflow run . -e monitor --env-manager local -P input_path=data/external/new_reviews.csv
```

Setelah model final dikemas di `artifacts/models/final/`, aplikasi dijalankan dengan:

```bash
streamlit run app/streamlit_app.py
```

Container lokal:

```bash
docker build -t customer-emotion-classification .
docker run --rm -p 8501:8501 customer-emotion-classification
```

## Verifikasi kode

```bash
python -m pytest
python -m ruff check .
python -m build
```

CI juga membangun image Docker dan menjalankan smoke test terhadap endpoint kesehatan serta halaman Streamlit. Continuous deployment otomatis tidak digunakan; pemilihan model dan rilis tetap melalui pemeriksaan tim.

## Aturan kolaborasi dan Git

Pembagian kerja, urutan dependensi, dan definisi selesai tersedia di [TEAM_PLAN.md](docs/TEAM_PLAN.md).

**Agent tidak boleh menjalankan `git commit` atau `git push`.** Commit dan push pada workspace koordinator dilakukan manual oleh koordinator. Agent hanya boleh memberikan ringkasan perubahan dan usulan pesan commit.

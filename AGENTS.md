# Pedoman Proyek

## Acuan utama

Proposal final Group 8 di `docs/proposal/Proposal Project ALP ML Customer Emotion Classification - Group 8.pdf` adalah acuan utama seluruh implementasi. Perubahan metode yang menyimpang dari proposal harus disepakati tim dan didokumentasikan.

## Aturan Git

- DILARANG KERAS menjalankan `git commit`, `git push`, atau otomatisasi yang memicu keduanya.
- Commit dan push hanya dilakukan manual oleh koordinator.
- Ringkasan perubahan dan usulan pesan commit boleh diberikan kepada koordinator.
- Jangan menyimpan data mentah, kredensial, `mlruns`, atau artefak besar ke Git.

## Batas metodologi

- Masukan model utama hanya `Customer Review`; target hanya `Emotion`.
- Label: `Happy`, `Love`, `Anger`, `Fear`, `Sadness`.
- Kandidat: Multinomial Naive Bayes, Logistic Regression, dan Linear SVM dengan TF-IDF unigram-bigram.
- Baseline: majority class dan Logistic Regression berbasis `Customer Rating` saja.
- Evaluasi awal: 5-fold `StratifiedKFold` dengan seed 42.
- Group Split hanya diaktifkan secara bersyarat setelah hasil awal dan confusion matrix diaudit.
- Satu-satunya metrik seleksi model adalah Macro-F1.
- Seluruh transformasi dan tuning harus fit di dalam data latih setiap fold.
- Prediksi menyatakan ekspresi emosi dalam teks, bukan kondisi psikologis penulis.

## Konvensi implementasi

- Kode reusable berada di `src/customer_emotion/`; notebook hanya untuk eksplorasi dan komunikasi hasil.
- Konfigurasi eksperimen berada di `configs/config.yaml`; jangan menyebar magic number ke notebook atau skrip.
- Skrip orkestrasi berada di `scripts/` dan dapat dijalankan melalui MLflow Projects.
- Artefak hasil eksperimen disimpan di `artifacts/` dan MLflow, bukan di dalam paket Python.
- Tambahkan pengujian untuk setiap perilaku baru di `tests/` dan pertahankan CI tetap hijau.
- Dokumentasikan keputusan eksperimen di `docs/EXPERIMENT_PROTOCOL.md` dan pembagian kerja di `docs/TEAM_PLAN.md`.

## Verifikasi lokal

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m build
```

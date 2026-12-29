# Rencana Kerja Tim

## Pembagian workstream

Pembagian berikut adalah susunan awal untuk empat anggota Group 8. Koordinator dapat menyesuaikan owner tanpa mengubah protokol proposal.

| Owner | Workstream | Tanggung jawab utama | Area kerja |
|---|---|---|---|
| Jeferey Teddy Santosa | Koordinasi, MLOps, dan integrasi | Konfigurasi, MLflow Projects/Registry, Docker, integrasi aplikasi, rilis manual | `configs/`, `scripts/`, `src/customer_emotion/training.py`, `models/registry.py`, `Dockerfile` |
| Vallerian Davyne Djunarko | Data dan preprocessing | Verifikasi sumber, audit 11 atribut, EDA, normalisasi, deduplikasi, himpunan ambigu | `data/`, `notebooks/01_*.ipynb`, `src/customer_emotion/data/`, `preprocessing/` |
| Gregory Edgard Christian | Modeling dan eksperimen | Baseline, TF-IDF, kandidat model, tuning dalam fold, kalibrasi, pencatatan run | `features/`, `models/`, `notebooks/02_*.ipynb` |
| Maverick Effenberg | Evaluasi dan kualitas aplikasi | Macro-F1, confusion matrix, ablasi, bootstrap, analisis kesalahan, pengujian dan drift | `evaluation/`, `inference/`, `monitoring/`, `tests/`, `notebooks/03_*.ipynb`, `app/` |

Setiap perubahan lintas workstream harus membahas kontrak input/output terlebih dahulu. Pemilik workstream bertanggung jawab atas dokumentasi dan pengujian bagiannya; koordinator memeriksa integrasi.

## Urutan dan dependensi

| Minggu | Luaran | Owner utama | Kriteria selesai |
|---|---|---|---|
| 1 | Sumber dan atribusi terverifikasi | Vallerian | URL, versi, lisensi, hash, dan skema tercatat |
| 2 | Laporan audit dan EDA | Vallerian | Seluruh pemeriksaan proposal tersedia sebagai artefak |
| 3 | Data bersih dan himpunan ambigu | Vallerian | Deduplikasi reprodusibel; 27 kelompok konflik diaudit |
| 4 | Split dan baseline reprodusibel | Gregory | StratifiedKFold 5-fold dan dua baseline tercatat |
| 5 | Run Multinomial Naive Bayes | Gregory | Tuning dalam train fold dan artefak MLflow lengkap |
| 6 | Run Logistic Regression dan Linear SVM | Gregory | Parameter, metrik, model kandidat tersimpan |
| 7 | Evaluasi Random Split | Maverick | Macro-F1 per fold dan confusion matrix diperiksa |
| 8 | Evaluasi akhir dan model final | Maverick + Gregory | Ablasi, bootstrap, error analysis, kalibrasi; Group Split hanya bila syarat terpenuhi |
| 9 | MLflow Model dan prediksi tunggal | Jeferey | Pipeline lengkap dapat dimuat ulang dan diuji |
| 10 | Aplikasi terintegrasi | Jeferey + Maverick | Prediksi tunggal, CSV, confidence, dan `needs_review` berfungsi |
| 11 | CI, container, monitoring, rollback | Jeferey + Maverick | Pengujian integrasi dan replikasi container lolos |
| 12 | Laporan dan demonstrasi | Seluruh tim | Hasil, keterbatasan, atribusi, dan cara reproduksi lengkap |

## Alur kerja per tugas

1. Pilih satu tugas dan pastikan dependensinya sudah selesai.
2. Buat branch kerja sesuai arahan koordinator: `data/<topik>`, `model/<topik>`, `evaluation/<topik>`, atau `mlops/<topik>`.
3. Implementasikan kode reusable di `src/`, bukan hanya di notebook.
4. Simpan konfigurasi di `configs/config.yaml`; jangan mengubah seed atau protokol tanpa persetujuan tim.
5. Tambahkan atau perbarui pengujian di `tests/`.
6. Jalankan `pytest`, `ruff check .`, dan pengujian alur yang terdampak.
7. Simpan hasil eksperimen ke MLflow dan ringkas keputusan pada dokumentasi.
8. Serahkan perubahan untuk review dan integrasi koordinator.

## Aturan kolaborasi

- Satu branch memiliki satu fokus perubahan.
- Jangan menyimpan CSV dataset, output notebook besar, `mlruns`, atau model biner ke Git.
- Notebook dipakai untuk EDA dan penyajian; hasil penting harus dapat dibuat ulang melalui skrip.
- Jangan memilih model berdasarkan test fold atau mengubah threshold setelah melihat hasil akhir.
- Jangan mengaktifkan Group Split sebagai protokol default.
- Hasil negatif dan kelas yang lemah tetap dilaporkan.
- Semua rilis model bersifat manual setelah review.

## Aturan untuk agent pada workspace koordinator

Agent dilarang menjalankan `git commit` dan `git push`. Koordinator melakukan keduanya secara manual. Agent dapat memberikan daftar perubahan, hasil verifikasi, dan usulan pesan commit.

## Definisi selesai setiap workstream

- Kode memiliki kontrak input/output yang jelas dan mengikuti proposal.
- Pengujian relevan tersedia dan lolos.
- Konfigurasi serta seed tercatat.
- Artefak dapat direproduksi tanpa bergantung pada state notebook.
- Dokumentasi dan pemilik berikutnya diperbarui.
- Tidak ada data mentah, rahasia, atau artefak besar yang masuk Git.

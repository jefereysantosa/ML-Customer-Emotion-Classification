# Direktori Data

Isi direktori ini tidak disimpan ke Git. Struktur dan kontraknya:

| Direktori | Isi |
|---|---|
| `raw/` | `PRDECT-ID Dataset.csv` asli dan tidak diubah |
| `interim/ambiguous_reviews.csv` | Observasi dengan konflik label dan posisi sumber |
| `interim/ambiguous_summary.json` | Ringkasan grup konflik dan expected count |
| `interim/provenance/` | `exact_duplicate_provenance.csv` dan `normalized_merge_provenance.csv` |
| `processed/raw.csv` | Data awal tervalidasi untuk ablasi |
| `processed/deduplicated.csv` | Data setelah exact dan normalized deduplication |
| `processed/without_ambiguous.csv` | Data deduplicated tanpa grup konflik |
| `processed/preprocessing_report.json` | Laporan processing dan 17 integrity checks |
| `processed/variant_manifest.json` | Dimensi, distribusi, aturan, dan SHA-256 varian |
| `external/` | Ulasan baru berlabel dan terkurasi untuk retraining manual |

Jalankan `python scripts/prepare_data.py --config configs/config.yaml` dari root proyek untuk membuat ulang keluaran preprocessing. Ikuti `docs/DATASET.md` untuk sumber, lisensi, atribusi, skema, perintah lengkap, dan aturan pembersihan. Bidang modeling wajib mengikuti `docs/MODELING_HANDOFF.md` untuk kontrak kolom, varian, hash, dan aturan splitting. Jangan menaruh kredensial atau data pribadi di direktori ini.

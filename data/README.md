# Direktori Data

Isi direktori ini tidak disimpan ke Git. Struktur dan kontraknya:

| Direktori | Isi |
|---|---|
| `raw/` | `PRDECT-ID Dataset.csv` asli dan tidak diubah |
| `interim/` | Hasil audit antara, normalized review, dan `ambiguous_reviews.csv` |
| `processed/` | Unit analisis untuk varian raw, deduplicated, dan without_ambiguous |
| `external/` | Ulasan baru berlabel dan terkurasi untuk retraining manual |

Ikuti `docs/DATASET.md` untuk sumber, lisensi, atribusi, skema, dan aturan pembersihan. Jangan menaruh kredensial atau data pribadi di direktori ini.

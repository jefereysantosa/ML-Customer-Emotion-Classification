# Artefak Proyek

Artefak dibuat oleh pipeline dan tidak disimpan ke Git. Isi yang dikecualikan hanya struktur direktori melalui `.gitkeep`.

| Direktori | Artefak |
|---|---|
| `audit/` | Hash data, ringkasan skema, distribusi, missing values, dan duplikasi |
| `data/` | Manifest versi data dan hasil deduplikasi |
| `evaluation/` | Prediksi out-of-fold, metrik per fold, confusion matrix, bootstrap, ablasi, error analysis |
| `models/` | MLflow Model final untuk aplikasi dan Docker |
| `monitoring/` | Profil referensi, laporan drift, dan riwayat pemeriksaan |

Eksperimen dan versi model dikelola melalui MLflow Tracking dan Model Registry. Rilis serta rollback dilakukan manual.

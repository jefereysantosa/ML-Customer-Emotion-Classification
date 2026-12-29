# Pengujian

- `unit/`: normalisasi, skema, deduplikasi, pembentukan fold, metrik, kalibrasi, dan drift.
- `integration/`: konfigurasi proposal, konsistensi pipeline, MLflow Model, CSV, dan container.
- `fixtures/`: data sintetis berukuran kecil; jangan gunakan CSV PRDECT-ID sebagai fixture Git.

```bash
python -m pytest
python -m pytest tests/unit
python -m pytest tests/integration
```

Pengujian wajib ditambahkan bersama implementasi perilaku baru. Pengujian Group Split harus memastikan `Product Name` yang sama tidak melintasi fold dan protokol tersebut hanya berjalan setelah diaktifkan secara eksplisit.

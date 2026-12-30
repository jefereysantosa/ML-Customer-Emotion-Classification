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

## Batas interpretasi

Pengumpulan PRDECT-ID dilakukan secara selektif untuk memperoleh distribusi label. Distribusi emosi dataset tidak dapat digeneralisasi sebagai distribusi seluruh pelanggan Tokopedia. Konflik label dan perbedaan antara ekspresi emosi pada teks dengan kondisi afektif sebenarnya harus dilaporkan.

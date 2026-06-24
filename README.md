# Panduan Pengguna GA-ANN TACO

Project ini digunakan untuk klasifikasi gambar sampah menggunakan MobileNetV2, PCA, ANN, dan Genetic Algorithm.

Model yang sudah jadi ada di folder `saved_models`, jadi demo bisa langsung dijalankan tanpa training ulang.

## 1. Masuk ke Folder Project

```powershell
cd softcom-ann-ga-TACO
```

## 2. Buat Virtual Environment

```powershell
py -m venv .venv
```

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Install Library

```powershell
py -m pip install -r requirements.txt
```

## 4. Jalankan Demo

```powershell
py Demo.py
```

Setelah jalan, buka link yang muncul di terminal, biasanya:

```text
http://127.0.0.1:7860
```

Cara memakai demo:

1. Upload gambar sampah.
2. Klik `Klasifikasi Gambar`.
3. Hasil klasifikasi akan muncul di bagian status.
4. Probabilitas tiap kelas akan muncul di bagian output.

Kelas yang digunakan:

- `Glass`
- `Metal`
- `Other`
- `Paper`
- `Plastic`

Jika confidence di bawah 60%, sistem akan memberi status `UNKNOWN`.

## 5. Download Dataset Jika Ingin Training Ulang

`Demo.py` dan `train_improved.py` tidak otomatis download dataset.

Kalau folder gambar dataset belum ada, jalankan:

```powershell
cd TACO
py download.py
cd ..
```

Script tersebut akan membaca file:

```text
TACO/data/annotations.json
```

lalu mendownload gambar dataset TACO.

## 6. Training Ulang Model

Jika dataset sudah ada, jalankan:

```powershell
py train_improved.py
```

Untuk uji coba cepat:

```powershell
py train_improved.py --max-samples 150 --generations 10 --population 30
```

Hasil training akan tersimpan di folder `saved_models`.

File penting hasil training:

- `ga_ann_best_weights.joblib`
- `pca_transformer.joblib`
- `feature_scaler.joblib`
- `label_encoder.joblib`
- `improved_metrics.json`
- `classification_report.txt`
- `confusion_matrix.png`

## 7. Isi Folder yang Dikumpulkan

Jika project perlu dikumpulkan dalam bentuk ZIP, masukkan file/folder penting berikut:

- `README.md`
- `Demo.py`
- `train_improved.py`
- `Train.ipynb`
- `requirements.txt`
- `ACCURACY_NOTES.md`
- `saved_models/`
- `experiments/` jika diperlukan
- `.gitignore`

Tidak perlu dimasukkan ke ZIP:

- `.git/`
- `.venv/`
- `TACO/`
- `__pycache__/`
- `demo.stdout.log`
- `demo.stderr.log`

Folder `TACO/` tidak dimasukkan karena dataset bisa didownload ulang menggunakan `TACO/download.py`.

## 8. Catatan

- Gunakan gambar yang objek sampahnya terlihat jelas.
- Demo lebih cocok untuk satu objek utama dalam satu gambar.
- Jika gambar blur, terlalu gelap, atau background terlalu ramai, hasil prediksi bisa kurang akurat.
- Jika model tidak ditemukan, pastikan folder `saved_models` masih ada.

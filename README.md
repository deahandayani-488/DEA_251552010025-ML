# Tugas P10B — Fraud Detection dengan MLP dari Nol (Python)

## 1. NIM
251552010025

## 2. Nama
Dea Hesti Handayani (Kelas TI-25)

## 3. Konfigurasi
| Parameter | Nilai |
|---|---|
| Bahasa & Library | Python 3.13 (NumPy dari nol untuk MLP; pandas, scikit-learn, matplotlib untuk preprocessing & evaluasi) |
| Arsitektur Hidden Layer | 24 - 12 |
| Aktivasi Hidden Layer | ReLU (Inisialisasi He) |
| Aktivasi Output | Sigmoid (Inisialisasi Xavier) |
| Loss Function | Weighted Binary Cross-Entropy (pos_weight = 18.1257) |
| Learning Rate (η) | 0.03 |
| Momentum (β) | 0.8 (Pembanding: 0.0) |
| Mini-Batch Size | 64 |
| Maksimal Epoch | 100 |
| Split Data | Stratified 70% / 15% / 15% (seed = 42) |

## 4. Cara Menjalankan
Program ini dijalankan menggunakan Python 3.13 (pyenv) di terminal VS Code pada sistem operasi Linux:

1. Install seluruh dependensi dari requirements.txt:
   pip install -r requirements.txt
2. Jalankan kode program train.py:
   python train.py
3. Folder hasil/ akan dibuat otomatis dan menyimpan file metrics.json serta loss_curve.png.

## 5. Hasil
Evaluasi dilakukan pada data uji (1.500 transaksi, 78 transaksi fraud):
- Gradient Checking Numerik: LULUS (Max Relative Error = 3.46e-09)

| Eksperimen | Ambang (Val) | Precision | Recall | F1-Score | PR-AUC | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|
| Dengan Momentum (β = 0.8) | 0.9007 | 0.6047 | 0.6667 | 0.6341 | 0.6227 | [[1388, 34], [26, 52]] |
| Tanpa Momentum (β = 0.0) | 0.9198 | 0.6220 | 0.6538 | 0.6375 | 0.6394 | [[1391, 31], [27, 51]] |

### Grafik Loss Latih dan Validasi
![Grafik Loss](hasil/loss_curve.png)

## 6. Analisis
Penggunaan momentum (β = 0.8) mempercepat penurunan train loss di awal pelatihan (Epoch 1: 0.5223 dibanding 0.7307 tanpa momentum) dan menghasilkan Recall yang sedikit lebih tinggi pada data uji (0.6667, berhasil mendeteksi 52 dari 78 transaksi fraud). Namun, karena kombinasi learning rate η = 0.03, momentum tinggi, dan class weight besar (18.1257), model dengan momentum mengalami overfitting lebih cepat (validation loss akhir 1.7747 vs 1.1541). Sebaliknya, model tanpa momentum (β = 0.0) belajar lebih stabil sehingga mencatat Precision (0.6220), F1-Score (0.6375), dan PR-AUC (0.6394) yang sedikit lebih tinggi.

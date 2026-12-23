# Tugas P10B — Fraud Detection dengan MLP dari Nol (Python)

- **NIM:** 251552010025
- **Nama:** Dea Hesti Handayani
- **Kelas:** TI-25

## Konfigurasi Model
| Parameter | Nilai |
|---|---|
| Arsitektur Hidden Layer | `24 - 12` |
| Aktivasi Hidden Layer | `ReLU` (Inisialisasi He) |
| Aktivasi Output | `Sigmoid` (Inisialisasi Xavier) |
| Loss Function | Weighted Binary Cross-Entropy (`pos_weight = 18.1257`) |
| Learning Rate ($\eta$) | `0.03` |
| Momentum ($\beta$) | `0.8` (Pembanding: `0.0`) |
| Mini-Batch Size | `64` |
| Maksimal Epoch | `100` |
| Split Data | Stratified 70% / 15% / 15% (`seed = 42`) |

## Cara Menjalankan
1. Install dependensi:
   ```bash
   pip install -r requirements.txt
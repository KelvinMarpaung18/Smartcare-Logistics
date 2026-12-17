# Analisis Graf, Ketidaksamaan Segitiga, Heuristik A*, dan Perbandingan UCS vs A* (T05)

Dokumen ini mencatat verifikasi matematis graf distribusi SmartCare Logistics Kabupaten Toba (8 node: depot simulasi Pasar Balige `S0` dan 7 fasilitas tujuan `S1`–`S7`; 13 edge dua arah dari Google Maps mode mobil, 17 Desember 2026).

## 1. Daftar Edge Dua Arah & Pemeriksaan Ketidaksamaan Segitiga

Edge berbobot (km):
- `S0 ↔ S2`: `2.7` | `S0 ↔ S3`: `3.0` | `S0 ↔ S4`: `5.0` | `S2 ↔ S4`: `3.0` | `S2 ↔ S3`: `1.1`
- `S0 ↔ S5`: `7.7` | `S5 ↔ S1`: `12.0` | `S5 ↔ S6`: `13.0` | `S1 ↔ S6`: `1.9`
- `S0 ↔ S7`: `45.0` | `S1 ↔ S7`: `43.0` | `S5 ↔ S7`: `38.0` | `S0 ↔ S1`: `19.0`

**Hasil Pemeriksaan Ketidaksamaan Segitiga:**
- **Direct triangle triples `(u, v, w)`**: Tidak ada pelanggaran (`0` pelanggaran; contoh terdekat `S0-S1 = 19.0 <= 7.7 + 12.0 = 19.7`, `S5-S6 = 13.0 <= 12.0 + 1.9 = 13.9`).
- **Edge vs jalur terpendek Dijkstra/UCS (`d(u, v) <= h*(u, v)`)**: Tidak ada pelanggaran (`0` pelanggaran pada seluruh 13 edge).

## 2. Fungsi Heuristik dan Bukti Admissible (`h(n) <= h*(n)`)

Karena koordinat geografis tidak dikarang, heuristik dihitung murni dari struktur graf berbobot dengan batas bawah bobot edge:
- `C_MIN = min{w(u, v)} = 1.10 km` (edge `S2 ↔ S3`).
- `h(n, goal) = min_hops_BFS(n, goal) × C_MIN`.

**Bukti Admissible:** Untuk setiap jalur valid `n = v_0, v_1, ..., v_k = goal` dengan `k >= min_hops_BFS(n, goal)` langkah dan setiap bobot edge `w(v_{i-1}, v_i) >= C_MIN`:
`cost(path) = sum_{i=1..k} w(v_{i-1}, v_i) >= k × C_MIN >= min_hops_BFS(n, goal) × C_MIN = h(n, goal)`.
Karena berlaku untuk semua jalur (termasuk jalur optimal berbiaya `h*(n, goal)`), maka `h(n, goal) <= h*(n, goal)` untuk seluruh pasangan `(n, goal)`.

### Matriks Verifikasi `h(n, goal) / h*(n, goal)` (km)

| Goal | `S0` | `S1` | `S2` | `S3` | `S4` | `S5` | `S6` | `S7` |
|---|---|---|---|---|---|---|---|---|
| `S1` (RSUD Porsea) | 1.1 / 19.0 | 0.0 / 0.0 | 2.2 / 21.7 | 2.2 / 22.0 | 2.2 / 24.0 | 1.1 / 12.0 | 1.1 / 1.9 | 1.1 / 43.0 |
| `S2` (RSU HKBP Balige) | 1.1 / 2.7 | 2.2 / 21.7 | 0.0 / 0.0 | 1.1 / 1.1 | 1.1 / 3.0 | 2.2 / 10.4 | 3.3 / 23.4 | 2.2 / 47.7 |
| `S3` (PKM Tandang Buhit) | 1.1 / 3.0 | 2.2 / 22.0 | 1.1 / 1.1 | 0.0 / 0.0 | 2.2 / 4.1 | 2.2 / 10.7 | 3.3 / 23.7 | 2.2 / 48.0 |
| `S4` (PKM Soposurung) | 1.1 / 5.0 | 2.2 / 24.0 | 1.1 / 3.0 | 2.2 / 4.1 | 0.0 / 0.0 | 2.2 / 12.7 | 3.3 / 25.7 | 2.2 / 50.0 |
| `S5` (PKM Laguboti) | 1.1 / 7.7 | 1.1 / 12.0 | 2.2 / 10.4 | 2.2 / 10.7 | 2.2 / 12.7 | 0.0 / 0.0 | 1.1 / 13.0 | 1.1 / 38.0 |
| `S6` (PKM Porsea) | 2.2 / 20.7 | 1.1 / 1.9 | 3.3 / 23.4 | 3.3 / 23.7 | 3.3 / 25.7 | 1.1 / 13.0 | 0.0 / 0.0 | 2.2 / 44.9 |
| `S7` (PKM Parsoburan) | 1.1 / 45.0 | 1.1 / 43.0 | 2.2 / 47.7 | 2.2 / 48.0 | 2.2 / 50.0 | 1.1 / 38.0 | 2.2 / 44.9 | 0.0 / 0.0 |

Seluruh `56` sel pasangan `(n, goal)` memenuhi `h(n, goal) <= h*(n, goal)`.

## 3. Perbandingan UCS vs A* dari `S0` ke Ketujuh Tujuan

| Goal | Tujuan | Jalur Optimal | Biaya Optimal (km) | `h(S0)` | Node Dieksplorasi (UCS) | Node Dieksplorasi (A*) | Admissible |
|---|---|---|---|---|---|---|---|
| `S1` | RSUD Porsea | `S0 → S1` | `19.0` | `1.1` | `6` | `6` | Ya |
| `S2` | RSU HKBP Balige | `S0 → S2` | `2.7` | `1.1` | `2` | `2` | Ya |
| `S3` | Puskesmas Tandang Buhit | `S0 → S3` | `3.0` | `1.1` | `3` | `2` | Ya |
| `S4` | Puskesmas Soposurung | `S0 → S4` | `5.0` | `1.1` | `4` | `3` | Ya |
| `S5` | Puskesmas Laguboti | `S0 → S5` | `7.7` | `1.1` | `5` | `5` | Ya |
| `S6` | Puskesmas Porsea | `S0 → S5 → S6` | `20.7` | `2.2` | `7` | `7` | Ya |
| `S7` | Puskesmas Parsoburan | `S0 → S7` | `45.0` | `1.1` | `8` | `8` | Ya |

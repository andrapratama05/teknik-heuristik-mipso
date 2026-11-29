# CLAUDE.md — project (root folder bernama `project/`)

Rekonstruksi algoritma MIPSO untuk penjadwalan mata kuliah (University Course Timetabling) pada dataset Purdue `pu-spr07-cs` (UniTime). Tugas kelompok mata kuliah Teknik Heuristik, UPN "Veteran" Jawa Timur.

Paper acuan: Swari dkk. (2022), "Analisis Perbandingan Algoritma Genetika dan MIPSO dalam Penjadwalan Mata Kuliah", JANAPATI 11(2). Yang dibandingkan dengan paper adalah **pola** kinerja (kelayakan F = 1, tren iterasi dan waktu terhadap M, kestabilan), bukan angka absolutnya.

## Komunikasi
- Balas dalam bahasa Indonesian santai. Istilah teknis tetap dalam bahasa Inggris.
- Jelaskan alasan ("kenapa") di balik keputusan desain, bukan hanya apa yang dilakukan.
- Kalau ada asumsi tentang data atau rumus yang belum terverifikasi, katakan terus terang. Jangan menebak diam-diam.

## Lingkup
- Python + numpy + matplotlib. **Tidak ada sistem web**, tidak ada framework UI.
- Dependensi seminimal mungkin: numpy, pandas, matplotlib, pyyaml, pytest. Tanya dulu sebelum menambah library lain.

## Keputusan yang sudah final (jangan diubah tanpa bertanya)

**Rumus MIPSO** (Tuegeh dkk. 2009; Kanata dkk. 2013): constriction factor Clerc *menggantikan* inertia weight.
```
φ = c1 + c2 = 4.1 (c1 = c2 = 2.05);  χ = 2 / |2 − φ − sqrt(φ² − 4φ)| ≈ 0.7298
v ← χ · [ v + c1·r1·(pbest − x) + c2·r2·(gbest − x) ]   # r1, r2 diundi per dimensi
v ← clip(v, −K_d, K_d);  x ← clip(x + v, 0, K_d − 1);  indeks = round(x) saat decode
```
- χ dihitung dari rumus, bukan di-hardcode.
- x disimpan kontinu. Pembulatan hanya saat decode.
- Varian `ppt_w` (`χ·[w·v + …]`, w konstan) hanya sebagai pembanding, bukan default.

**Representasi**: 2 dimensi per kelas yang dioptimasi (indeks kandidat waktu, indeks kandidat ruang). Kandidat waktu diurutkan kronologis, kandidat ruang diurutkan berdasarkan kapasitas. Kandidat duplikat dibuang.

**Fitness**: F = 1 / (1 + C1 + C2)
- C1 = jumlah pasangan kelas dengan dosen sama dan waktu beririsan.
- C2 = jumlah pasangan kelas dengan ruang sama dan waktu beririsan.
- Pasangan yang dihitung: optimasi–optimasi dan optimasi–tetap. Pasangan tetap–tetap tidak dihitung.
- Waktu beririsan = ada hari yang sama **dan** rentang jam overlap **dan** (jika ada) minggu overlap.
- Okupansi kelas tetap dihitung sekali di awal.
- Bentrok mahasiswa bukan bagian fitness, hanya metrik tambahan.

**Berhenti**: F(gbest) = 1 atau iterasi = T_max.

**Eksperimen**: M ∈ {5, 10, 15, 20}, 30 seed per M. Waktu diukur dengan `time.perf_counter()` hanya pada bagian optimasi.

**Baseline pembanding** (`baseline.py`): greedy konstruktif *most constrained first* (30 seed yang sama) dan sampel jadwal acak. Keduanya memakai fungsi bentrok yang sama dengan fitness. Baseline hanya titik acuan dan tidak boleh dipakai untuk mengubah MIPSO.

## Aturan kerja
- Semua parameter ada di `config.yaml`. Tidak ada angka ajaib di kode.
- Semua run harus reproducible: seed eksplisit, pakai `numpy.random.default_rng(seed)`, jangan pakai `np.random` global.
- Setiap perubahan pada `problem.py` (overlap, decode, fitness) wajib lolos `pytest`. Fungsi fitness adalah bagian paling kritis.
- Jangan menulis angka hasil (tabel, README, komentar) yang tidak berasal dari file di `results/`.
- Data mentah di `data/raw/` tidak boleh diubah.
- Statistik dataset diambil dari hasil parsing, bukan dari PPT. Angka di PPT (521 kelas, 428 tetap, kapasitas 17–474) belum terverifikasi.

## Perintah
Pintu masuk utama adalah `main.py` di root. Script di `scripts/` hanya pembungkus tipis yang memanggil fungsi yang sama, jadi tidak ada logika ganda.
```
python main.py              # seluruh pipeline: download → inspect → run → figures
python main.py download     # atau: inspect | run | figures
pytest
```
README wajib dibuka dengan bagian "Quick start" (perintah di atas), diikuti tabel isi folder dan file.

## Notebook
- `notebooks/hasil_dan_analisis.ipynb` **hanya untuk presentasi hasil**, bukan untuk menjalankan eksperimen utama. Eksperimen selalu lewat `python main.py run`.
- Tidak ada logika algoritma di notebook. Semua fungsi dipanggil dari `src/mipso_uctp/`, dan semua angka eksperimen dibaca dari `results/*.csv`. Kalau notebook butuh perhitungan baru, tambahkan fungsinya di `src/` lalu panggil dari notebook.
- Isi: (1) demo MIPSO satu partikel pada instance mini, (2) statistik dataset, (3) grafik hasil dan perbandingan pola dengan paper.
- Teks markdown di notebook kualitatif saja. Angka tampil dari output sel, supaya tidak basi kalau eksperimen dijalankan ulang.
- Jalankan lewat `uv run jupyter ...` supaya kernel memakai venv project. jupyter dan ipykernel adalah dev dependency.

## Keterbatasan yang harus disebut di README
- Indeks kandidat tidak punya lokalitas sejati: "mendekat ke gbest" lebih mirip menyalin pilihan gbest per dimensi.
- Waktu komputasi bergantung pada mesin dan bahasa (paper memakai PHP/Laravel), jadi hanya polanya yang bisa dibandingkan.
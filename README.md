# Rekonstruksi MIPSO untuk Penjadwalan Mata Kuliah (Purdue pu-spr07-cs)

Tugas kelompok Teknik Heuristik, UPN "Veteran" Jawa Timur. Project ini merekonstruksi MIPSO dari Swari dkk. (2022, JANAPATI 11(2)) pada dataset UniTime Purdue Spring 2007 (Computer Science). Paper acuan tidak menjelaskan cara memetakan posisi partikel ke jadwal, jadi pemetaan itulah inti rekonstruksinya. Yang dibandingkan dengan paper adalah **pola** kinerjanya, bukan angka absolut.

## Anggota Kelompok 2
| No. | Nama | NPM |
| --- | --- | --- |
| 1. | Andra Pratama | 23081010112 |
| 2. | Nadhira Ignasia | 23081010156 |
| 3. | Syafira Nurul Hanifa | 23081010216 |
| 4. | M.Akbar Darmawan | 23081010289 |
| 5. | Muflichatur Rofiah | 23081010302 |

## Quick start

```bash
uv sync                      # atau: pip install -r requirements.txt && pip install -e .
python main.py               # seluruh pipeline: download → inspect → run → figures
python main.py download      # atau: inspect | run | figures
pytest
uv run jupyter lab notebooks/hasil_dan_analisis.ipynb   # presentasi hasil (opsional)
```

`python main.py` tanpa argumen menjalankan keempat tahap berurutan. Semua parameter ada di [config.yaml](config.yaml). Script di `scripts/` memanggil fungsi yang sama, jadi `python scripts/03_run_experiments.py` setara dengan `python main.py run`.

**Notebook hanya untuk presentasi hasil, bukan untuk menjalankan eksperimen utama.** `notebooks/hasil_dan_analisis.ipynb` tidak berisi logika algoritma. Semua fungsi dipanggil dari `src/mipso_uctp/`, dan semua angka eksperimen dibaca dari `results/`. Jadi jalankan `python main.py` dulu, baru buka notebook. Buka notebook lewat `uv run jupyter ...` supaya kernel memakai Python dari venv project ini. Jupyter dan ipykernel adalah dev dependency (`uv sync` memasangnya).

## Isi folder dan file

| Path | Isi |
|---|---|
| `main.py` | Pintu masuk utama (subcommand `download`, `inspect`, `run`, `figures`) |
| `config.yaml` | Semua parameter: sumber data, c1/c2/w/T_max, daftar M, jumlah seed, varian, warna grafik, angka waktu paper |
| `src/mipso_uctp/cli.py` | Definisi tahap pipeline. Dipakai `main.py` dan `scripts/` |
| `src/mipso_uctp/download.py` | Unduh dan ekstrak zip ke `data/raw/` (dilewati kalau sudah ada) |
| `src/mipso_uctp/parser.py` | XML UniTime v2.3 → kelas, kandidat waktu/ruang, dosen, mahasiswa, solusi |
| `src/mipso_uctp/dataset_stats.py` | Statistik dataset hasil parsing |
| `src/mipso_uctp/problem.py` | Overlap waktu, decode posisi, fitness C1/C2 (versi cepat + versi naive untuk test) |
| `src/mipso_uctp/baseline.py` | Baseline pembanding: greedy konstruktif dan sampel jadwal acak |
| `src/mipso_uctp/mipso.py` | Algoritma MIPSO (varian `mipso` dan `ppt_w`), plus `trace_mipso`/`explain_step` untuk demo (memakai loop dan rumus yang sama) |
| `src/mipso_uctp/demo.py` | Instance mini 3 kelas untuk demo alur MIPSO di notebook |
| `src/mipso_uctp/experiment.py` | Loop varian × M × seed, menyimpan hasil |
| `src/mipso_uctp/visualize.py` | Gambar dari `results/` |
| `scripts/01–04_*.py` | Pembungkus tipis untuk tiap tahap |
| `notebooks/hasil_dan_analisis.ipynb` | Presentasi: demo MIPSO satu partikel, statistik dataset, grafik hasil, dan perbandingan pola dengan paper |
| `tests/` | Unit test overlap, fitness (instance buatan tangan + solusi resmi UniTime), MIPSO, baseline |
| `data/raw/` | Zip dan XML hasil unduhan (tidak diubah, tidak di-commit) |
| `results/dataset_stats.txt` | Statistik dataset |
| `results/runs.csv` | Satu baris per run: variant, M, seed, success, best_F, C1, C2, iterations, time_s |
| `results/summary.csv` | Ringkasan per (varian, M): success rate, mean/std/median iterasi dan waktu |
| `results/convergence/*.npz` | Kurva best F dan C1+C2 gbest per iterasi untuk tiap run |
| `results/best_schedule.csv` | Jadwal gbest terbaik (kelas, dosen, hari, jam, ruang). Asal run-nya ada di `best_schedule_meta.json` |
| `results/env.txt` | Spesifikasi mesin |
| `results/baseline_runs.csv`, `baseline_summary.csv` | Hasil greedy per seed, plus ringkasan greedy dan 100.000 jadwal acak |
| `results/figures/` | `fig1_convergence`, `fig2_boxplots`, `fig3_success_rate`, `fig4_time_pattern` |

## Dataset (hasil parsing, lihat `results/dataset_stats.txt`)

- 346 kelas di XML: 93 milik masalah CS (`committed=false`) dan 253 `committed=true` dari departemen lain.
- 91 kelas dioptimasi (>1 kandidat), jadi **D = 182**. Sisanya 255 kelas tetap: 253 committed + 2 berkandidat tunggal.
- Kandidat waktu per kelas 7–42, tanpa duplikat. Kandidat ruang 1–5. 15 kelas yang dioptimasi tidak butuh ruang.
- 62 ruang dengan kapasitas 17–474. Ruang yang menjadi kandidat kelas dioptimasi hanya 12, kapasitas 17–61.
- 31 dosen. Hanya 2 dosen yang mengajar >1 kelas.
- **Kelas tetap hampir tidak memengaruhi fitness.** Kelas committed tidak punya dosen, dan ruangnya tidak beririsan dengan ruang kandidat. Satu-satunya pasangan optimasi–tetap yang bisa bentrok adalah lewat dosen yang sama. Hampir semua bentrok berasal dari C2.

### Tingkat kesulitan instance (bagian "Tingkat kesulitan" di `results/dataset_stats.txt`)

- **Hanya 76 dari 91 kelas yang benar-benar bersaing.** 15 kelas lainnya tidak butuh ruang (`nrRooms="0"`) dan tidak punya dosen, jadi secara matematis tidak mungkin bentrok. Dimensinya ikut dioptimasi, tapi tidak memengaruhi fitness. Di `best_schedule.csv` kelas ini tertulis `(tanpa ruang)`.
- **Hanya 594 dari 4095 pasangan kelas yang bisa bentrok.** Pasangan lain tidak berbagi dosen maupun kandidat ruang.
- **Ruangnya longgar.** Semua kandidat waktu berada dalam jendela 50 jam per minggu. Ruang terpadat (146) hanya wajib terisi 26 jam (52%), dan empat ruang besar (149, 152–154) tidak punya kelas yang wajib di sana.
- **Tidak sepele untuk pencarian acak.** Dari 100.000 jadwal acak, tidak ada satu pun yang bebas bentrok. C1 + C2 minimum 5, median 18 (`results/baseline_summary.csv`).

Kesimpulannya, instance ini relatif mudah untuk metode yang "mengerti" struktur jadwal, tapi tidak untuk pencarian buta.

## Hasil (dari `results/summary.csv`, 30 seed per M, T_max = 1000)

| Varian | M | Success rate (F = 1) | Median iterasi | Median iterasi (run sukses) | Rata-rata waktu (s) |
|---|---|---|---|---|---|
| mipso | 5 | 23% | 1000 | 415 | 0.124 |
| mipso | 10 | 53% | 289 | 224 | 0.108 |
| mipso | 15 | 60% | 419.5 | 233 | 0.128 |
| mipso | 20 | 60% | 377.5 | 223 | 0.155 |
| ppt_w | 5 | 0% | 1000 | – | 0.143 |
| ppt_w | 10 | 13% | 1000 | 91 | 0.163 |
| ppt_w | 15 | 27% | 1000 | 112.5 | 0.182 |
| ppt_w | 20 | 30% | 1000 | 80 | 0.200 |

Mesin: lihat `results/env.txt`. Run gagal berhenti di T_max dengan sisa bentrok kecil (paling banyak 3 untuk `mipso`, 5 untuk `ppt_w`).

Pola yang terlihat:
- **Kelayakan.** F = 1 *tidak selalu* tercapai. Success rate naik seiring M, lalu mendatar di M = 15–20.
- **Waktu vs M** (`fig4_time_pattern.png`). Waktu per iterasi naik hampir linear terhadap M (1,90× pada M = 20), mirip tren paper (2,43×). Waktu total kita tidak naik monoton, karena run yang lebih cepat sukses juga lebih cepat berhenti.
- **Efek "rem dobel".** `ppt_w` (χ dan w sekaligus) sukses lebih jarang di semua M dibanding `mipso`. Dari `fig1_convergence.png`, `ppt_w` cepat turun di awal tapi lebih cepat macet.

### Baseline: heuristik konstruktif vs metaheuristik (dari `results/baseline_summary.csv`)

Baseline greedy memakai strategi *most constrained first*, idenya sama dengan pewarnaan graf DSatur:
- kelas dengan kombinasi kandidat paling sedikit ditempatkan duluan,
- tiap kelas memilih (waktu, ruang) dengan bentrok paling sedikit terhadap kelas yang sudah ditempatkan,
- seri dipecah acak per seed, satu lintasan, tanpa backtracking.

Greedy memakai fungsi bentrok yang sama dengan fitness MIPSO, dan dijalankan dengan 30 seed yang sama.

| Metode | Run | F = 1 tercapai | Rata-rata waktu |
|---|---|---|---|
| Greedy konstruktif | 30 | 100% | 0.0065 s |
| MIPSO, M = 5–20 | 30 per M | 23–60% | 0.108–0.155 s |
| Jadwal acak murni | 100.000 | 0% | – |

Artinya, masalah yang selalu diselesaikan greedy dalam hitungan milidetik hanya diselesaikan MIPSO di sebagian run. Greedy bekerja langsung di struktur masalah: ia tahu kelas mana yang sulit dan kandidat mana yang bentrok. MIPSO bekerja di ruang angka kontinu yang tidak tahu apa-apa tentang jadwal (lihat keterbatasan lokalitas di bawah). Baseline ini **tidak mengubah** MIPSO yang direkonstruksi. Fungsinya hanya memberi titik acuan.

## Keputusan desain

- **Rumus MIPSO.** Constriction factor Clerc menggantikan inertia weight: `v ← χ·[v + c1·r1·(pbest − x) + c2·r2·(gbest − x)]` dengan c1 = c2 = 2,05. χ dihitung dari rumus. Velocity di-clip ke ±K_d, posisi ke [0, K_d − 1].
- **Representasi.** 2 dimensi per kelas: indeks kandidat waktu (urut kronologis) dan indeks kandidat ruang (urut kapasitas). x disimpan kontinu dan baru dibulatkan saat decode. Urutan ini dipilih supaya indeks yang berdekatan cenderung berarti pilihan yang mirip.
- **Fitness.** F = 1 / (1 + C1 + C2). C1 dan C2 dihitung **per pasangan kelas**, jadi 3 kelas di ruang dan jam yang sama = 3 pasangan. Pasangan optimasi–optimasi dan optimasi–tetap dihitung, tetap–tetap tidak. Okupansi kelas tetap dihitung sekali di awal.
- **Waktu beririsan.** Ada hari yang sama **dan** jamnya overlap **dan** bitstring `dates` beririsan. Kelas yang bersebelahan (10:00 selesai, 10:00 mulai) tidak bentrok.
- **Validasi fitness.** Selain instance buatan tangan, jadwal resmi UniTime (`pu-spr07-cs-cs.xml`) diuji dan menghasilkan C1 = C2 = 0 di fungsi fitness ini (`tests/test_fitness.py`).
- **Reproducible.** Setiap run memakai `numpy.random.default_rng(seed)` dengan seed = 1000 + i. Seed yang sama dipakai untuk semua M dan varian. Waktu diukur dengan `time.perf_counter()` hanya pada bagian optimasi.

## Asumsi yang belum terverifikasi

- Dokumentasi UniTime menulis bahwa overlap `dates` memakai "XOR". Kami memakai **AND**, karena XOR tidak menggambarkan irisan. Bitstring yang lebih pendek (satu kelas committed, 93 vs 149 karakter) diasumsikan mulai dari tanggal yang sama dan di-pad nol di kanan. Solusi UniTime yang bebas bentrok konsisten dengan asumsi ini, tapi belum membuktikannya.
- Nilai w untuk `ppt_w` = 0,7 (lihat `config.yaml`) dipilih sendiri sebagai pembanding, bukan diambil dari sumber.
- Paper acuan mungkin selalu mencapai F = 1. Hal ini belum kami cek ulang, jadi perbedaan kelayakan di atas perlu dikonfirmasi dengan isi paper.

## Keterbatasan

- **Indeks kandidat tidak punya lokalitas sejati.** Indeks 7 dan 8 memang berdekatan secara kronologis, tapi bentroknya bisa sangat berbeda. Akibatnya "mendekat ke gbest" lebih mirip menyalin pilihan gbest per dimensi. Begitu swarm konvergen ke gbest, keragamannya hilang dan run sering macet di 1–3 bentrok terakhir.
- **Waktu komputasi bergantung pada mesin dan bahasa.** Paper memakai PHP/Laravel, kami memakai Python + numpy dengan evaluasi tervektorisasi. Jadi hanya **pola** waktu terhadap M yang bisa dibandingkan, bukan angka detiknya.
- **Bentrok mahasiswa tidak dihitung.** Mahasiswa di data hanya mendaftar ke mata kuliah (offering), bukan ke seksi kelas. Pembagian ke seksi (student sectioning) tidak tersedia, jadi bentrok per mahasiswa tidak bisa dihitung dengan benar.
- **Fitness hanya memuat bentrok dosen dan ruang.** Group constraint UniTime (SAME_STUDENTS, SPREAD, DIFF_TIME, PRECEDENCE, CLASS_LIMIT), preferensi waktu, dan pola ketersediaan ruang (`<sharing>`) tidak dihitung. Jadi F = 1 di sini belum tentu jadwal yang valid menurut UniTime.

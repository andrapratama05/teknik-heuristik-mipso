"""Statistik dataset hasil parsing (untuk koreksi slide).

Output dicetak dan disimpan ke results/dataset_stats.txt.
"""

import io
from collections import Counter
from contextlib import redirect_stdout

from . import PROJECT_ROOT
from .parser import parse_xml


def _rng(xs):
    return f"{min(xs)}–{max(xs)}" if xs else "-"


def report(inst) -> None:
    opt, fix = inst.optimized, inst.fixed
    committed = [c for c in inst.classes if c.committed]
    single = [c for c in fix if not c.committed]

    print(f"== Dataset {inst.name} ==")
    print(f"slotsPerDay={inst.slots_per_day} (1 slot = {24 * 60 // inst.slots_per_day} menit), "
          f"nrDays={inst.n_days}, panjang bitstring dates={inst.dates_len}")
    print("\n-- Kelas --")
    print(f"Total kelas di XML              : {len(inst.classes)}")
    print(f"  committed=false (masalah CS)  : {len(inst.classes) - len(committed)}")
    print(f"    dioptimasi (>1 kandidat)    : {len(opt)}")
    print(f"    kandidat tunggal (tetap)    : {len(single)}  ids={[c.id for c in single]}")
    print(f"  committed=true (tetap)        : {len(committed)}")
    print(f"Total tetap                     : {len(fix)}")
    print(f"Dimensi D = 2 x {len(opt)}            : {2 * len(opt)}")

    print("\n-- Kandidat per kelas yang dioptimasi --")
    print(f"Kandidat waktu (setelah dedup)  : {_rng([c.n_time for c in opt])}")
    print(f"  kelas dengan >1 kandidat waktu: {sum(c.n_time > 1 for c in opt)}")
    print(f"Kandidat ruang                  : {_rng([c.n_room for c in opt])}")
    print(f"  kelas dengan >1 kandidat ruang: {sum(c.n_room > 1 for c in opt)}")
    print(f"  kelas tanpa kebutuhan ruang   : {sum(c.rooms[0].room_id is None for c in opt)}")
    print(f"Distribusi (K_waktu>1, K_ruang>1): "
          f"{dict(Counter((c.n_time > 1, c.n_room > 1) for c in opt))}")

    print("\n-- Ruang --")
    caps_all = [r.capacity for r in inst.rooms.values()]
    used_opt = {r.room_id for c in opt for r in c.rooms if r.room_id}
    used_fix = {r.room_id for c in fix for r in c.rooms if r.room_id}
    print(f"Ruang di XML                    : {len(inst.rooms)}, kapasitas {_rng(caps_all)}")
    print(f"Ruang kandidat kelas dioptimasi : {len(used_opt)}, kapasitas "
          f"{_rng([inst.rooms[r].capacity for r in used_opt])}")
    print(f"Ruang dipakai kelas tetap       : {len(used_fix)}, kapasitas "
          f"{_rng([inst.rooms[r].capacity for r in used_fix])}")
    print(f"Irisan ruang opt ∩ tetap        : {len(used_opt & used_fix)}")
    print(f"Ruang dengan <sharing> pattern  : "
          f"{[r.id for r in inst.rooms.values() if r.has_sharing]}")
    print(f"Kelas tetap dengan nrRooms>1    : {sum(c.nr_rooms > 1 for c in fix)}")

    print("\n-- Dosen --")
    ins = Counter(i for c in inst.classes for i in c.instructors)
    ins_opt = Counter(i for c in opt for i in c.instructors)
    ins_fix = Counter(i for c in fix for i in c.instructors)
    print(f"Dosen unik                      : {len(ins)}")
    print(f"Kelas dioptimasi punya dosen    : {sum(bool(c.instructors) for c in opt)} / {len(opt)}")
    print(f"Kelas tetap punya dosen         : {sum(bool(c.instructors) for c in fix)} / {len(fix)}")
    print(f"Dosen dengan >1 kelas           : {{{', '.join(f'{k}: {v}' for k, v in ins.items() if v > 1)}}}")
    print(f"Dosen yang muncul di opt & tetap: {len(set(ins_opt) & set(ins_fix))}")

    print("\n-- Mahasiswa --")
    print(f"Mahasiswa                       : {len(inst.students)}")
    print(f"Permintaan offering             : {sum(len(s.offerings) for s in inst.students)}"
          f" (offering unik {len({o for s in inst.students for o in s.offerings})})")
    print(f"Pendaftaran kelas (<class>)     : {sum(len(s.classes) for s in inst.students)}")
    opt_ids = {c.id for c in opt}
    print(f"  ke kelas dioptimasi           : "
          f"{sum(cid in opt_ids for s in inst.students for cid in s.classes)}")

    print("\n-- Waktu --")
    days = Counter(t.days_str for c in inst.classes for t in c.times)
    print(f"Pola hari                       : {dict(days.most_common())}")
    print(f"Panjang (slot)                  : "
          f"{dict(Counter(t.length for c in inst.classes for t in c.times))}")
    print(f"Pola dates unik                 : {len({c.times[0].dates for c in inst.classes})}")

    print("\n-- Group constraints (tidak masuk fitness) --")
    print(f"{dict(Counter(g['type'] for g in inst.group_constraints))}")


def inspect_dataset(cfg: dict) -> str:
    inst = parse_xml(PROJECT_ROOT / cfg["data"]["raw_dir"] / cfg["data"]["instance_xml"])
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(inst)
    text = buf.getvalue()
    print(text)
    out = PROJECT_ROOT / cfg["results"]["dir"] / "dataset_stats.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"[tersimpan] {out.relative_to(PROJECT_ROOT)}")
    return text

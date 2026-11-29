"""Parser XML UniTime v2.3 (pu-spr07-cs) -> struktur kelas, kandidat, okupansi tetap.

Konvensi:
- Waktu: `days` bitstring Senin..Minggu, `start`/`length` dalam slot 5 menit.
- `dates`: bitstring hari-hari dalam semester tempat kelas berjalan. Panjangnya
  bisa beda antar kelas (149 vs 93 di dataset ini). ASUMSI: semua bitstring
  mulai dari tanggal acuan yang sama, jadi yang lebih pendek di-pad nol di kanan.
- Kandidat waktu: duplikat (days, start, length, dates) dibuang, lalu diurutkan
  kronologis (hari pertama, jam mulai, panjang).
- Kandidat ruang: diurutkan berdasarkan kapasitas (lalu id).
- nrRooms="0": kelas tidak butuh ruang -> satu kandidat "tanpa ruang" (room_id None).
- Kelas committed: pakai penempatan solution="true" (di dataset ini memang tunggal).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TimeCand:
    days: int          # bitmask 7 bit, bit 6 = Senin ... bit 0 = Minggu (sesuai urutan string)
    days_str: str
    start: int         # slot (5 menit) sejak 00:00
    length: int        # jumlah slot
    dates: int         # bitmask hari dalam semester (sudah di-pad)
    pref: float

    @property
    def end(self) -> int:
        return self.start + self.length

    @property
    def first_day(self) -> int:
        return self.days_str.index("1") if "1" in self.days_str else len(self.days_str)


@dataclass(frozen=True)
class RoomCand:
    room_id: str | None    # None = tidak butuh ruang
    capacity: int


@dataclass
class ClassInfo:
    id: str
    committed: bool
    instructors: tuple[str, ...]
    times: list[TimeCand]
    rooms: list[RoomCand]          # kandidat ruang (untuk kelas tetap: ruang yang dipakai)
    nr_rooms: int
    class_limit: int | None
    offering: str | None
    subpart: str | None
    # indeks kandidat yang ditandai solution="true" (kalau file memuat solusi)
    solution_time: int | None = None
    solution_room: int | None = None

    @property
    def n_time(self) -> int:
        return len(self.times)

    @property
    def n_room(self) -> int:
        return len(self.rooms)

    @property
    def is_optimized(self) -> bool:
        """Dioptimasi = tidak committed dan punya >1 kandidat waktu atau ruang."""
        return (not self.committed) and (self.n_time > 1 or self.n_room > 1)


@dataclass
class Room:
    id: str
    capacity: int
    has_sharing: bool


@dataclass
class Student:
    id: str
    offerings: list[str]
    classes: list[str]


@dataclass
class Instance:
    name: str
    slots_per_day: int
    n_days: int
    dates_len: int
    rooms: dict[str, Room]
    classes: list[ClassInfo]
    students: list[Student]
    group_constraints: list[dict] = field(default_factory=list)

    @property
    def optimized(self) -> list[ClassInfo]:
        return [c for c in self.classes if c.is_optimized]

    @property
    def fixed(self) -> list[ClassInfo]:
        return [c for c in self.classes if not c.is_optimized]


def _bits(s: str, width: int) -> int:
    """Bitstring kiri-ke-kanan -> int, di-pad nol di kanan sampai `width`."""
    return int(s.ljust(width, "0"), 2) if s else 0


def parse_xml(path: Path | str) -> Instance:
    path = Path(path)
    root = ET.parse(path).getroot()
    slots_per_day = int(root.get("slotsPerDay", 288))
    n_days = int(root.get("nrDays", 7))

    rooms = {
        r.get("id"): Room(r.get("id"), int(r.get("capacity")), r.find("sharing") is not None)
        for r in root.find("rooms")
    }

    xml_classes = list(root.find("classes"))
    dates_len = max(len(c.get("dates", "")) for c in xml_classes)

    classes: list[ClassInfo] = []
    for c in xml_classes:
        committed = c.get("committed") == "true"
        dates = _bits(c.get("dates", ""), dates_len)
        nr_rooms = int(c.get("nrRooms", 1))

        time_elems = c.findall("time")
        room_elems = c.findall("room")
        if committed:
            # pakai penempatan solusi; fallback ke semua kandidat kalau tidak ditandai
            time_elems = [t for t in time_elems if t.get("solution") == "true"] or time_elems
            room_elems = [r for r in room_elems if r.get("solution") == "true"] or room_elems

        seen = set()
        times = []
        for t in time_elems:
            key = (t.get("days"), int(t.get("start")), int(t.get("length")), dates)
            if key in seen:
                continue
            seen.add(key)
            times.append(TimeCand(
                days=int(t.get("days"), 2), days_str=t.get("days"),
                start=key[1], length=key[2], dates=dates, pref=float(t.get("pref", 0)),
            ))
        times.sort(key=lambda t: (t.first_day, t.start, t.length, t.days_str))

        room_ids = list(dict.fromkeys(r.get("id") for r in room_elems))  # buang duplikat, jaga urutan
        if nr_rooms == 0 or not room_ids:
            room_cands = [RoomCand(None, 0)]
        else:
            room_cands = sorted((RoomCand(rid, rooms[rid].capacity) for rid in room_ids),
                                key=lambda r: (r.capacity, r.room_id))

        sol_time = sol_room = None
        sol_t = [t for t in c.findall("time") if t.get("solution") == "true"]
        if sol_t:
            k = (sol_t[0].get("days"), int(sol_t[0].get("start")), int(sol_t[0].get("length")))
            sol_time = next(i for i, t in enumerate(times) if (t.days_str, t.start, t.length) == k)
        sol_r = [r.get("id") for r in c.findall("room") if r.get("solution") == "true"]
        if sol_r:
            sol_room = next(i for i, r in enumerate(room_cands) if r.room_id == sol_r[0])
        elif sol_t and room_cands[0].room_id is None:
            sol_room = 0

        if not committed and nr_rooms > 1:
            raise NotImplementedError(f"Kelas {c.get('id')} butuh {nr_rooms} ruang; belum didukung")

        classes.append(ClassInfo(
            id=c.get("id"),
            committed=committed,
            instructors=tuple(i.get("id") for i in c.findall("instructor")),
            times=times,
            rooms=room_cands,
            nr_rooms=nr_rooms,
            class_limit=int(c.get("classLimit")) if c.get("classLimit") else None,
            offering=c.get("offering"),
            subpart=c.get("subpart"),
            solution_time=sol_time,
            solution_room=sol_room,
        ))

    students = [
        Student(
            id=s.get("id"),
            offerings=[ch.get("id") for ch in s if ch.tag == "offering"],
            classes=[ch.get("id") for ch in s if ch.tag == "class"],
        )
        for s in root.find("students")
    ] if root.find("students") is not None else []

    gcs = root.find("groupConstraints")
    group_constraints = [
        {"type": g.get("type"), "pref": g.get("pref"), "classes": [x.get("id") for x in g]}
        for g in gcs
    ] if gcs is not None else []

    return Instance(path.stem, slots_per_day, n_days, dates_len, rooms, classes, students,
                    group_constraints)

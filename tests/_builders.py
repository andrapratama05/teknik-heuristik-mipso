"""Pembuat instance kecil buatan tangan untuk test."""

from mipso_uctp.parser import ClassInfo, RoomCand, TimeCand

DATES_W = 8          # panjang bitstring dates di instance test
ALL_DATES = "1" * DATES_W

# slot 5 menit: 09:00 = 108, 10:00 = 120
H9, H10 = 108, 120
CAP = {"R1": 10, "R2": 20, "R3": 30}


def T(days: str, start: int, length: int = 12, dates: str = ALL_DATES) -> TimeCand:
    return TimeCand(days=int(days, 2), days_str=days, start=start, length=length,
                    dates=int(dates.ljust(DATES_W, "0"), 2), pref=0.0)


def C(cid: str, times, rooms=(), instructors=(), committed=False) -> ClassInfo:
    """rooms=() -> tidak butuh ruang. Kandidat diurutkan seperti parser."""
    times = sorted(times, key=lambda t: (t.first_day, t.start, t.length, t.days_str))
    rc = (sorted((RoomCand(r, CAP[r]) for r in rooms), key=lambda r: (r.capacity, r.room_id))
          if rooms else [RoomCand(None, 0)])
    return ClassInfo(id=cid, committed=committed, instructors=tuple(instructors), times=times,
                     rooms=rc, nr_rooms=len(rooms) if committed else min(len(rooms), 1),
                     class_limit=None, offering=None, subpart=None)


MON9, MON10, TUE9, WED9 = T("1000000", H9), T("1000000", H10), T("0100000", H9), T("0010000", H9)

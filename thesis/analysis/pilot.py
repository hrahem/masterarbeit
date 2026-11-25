"""Reproduce the initial-invitation pilot: python analysis/pilot.py /path/to/extracted/export"""
import csv
import math
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

root = Path(sys.argv[1])
def records(name):
    with (root / (name + ".csv")).open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)

def parse(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

profiles = {row["profile_id"]: row for row in records("profiles")}
print("Profile-level totals", Counter(int(r["emails_sent"]) for r in profiles.values()))
print("Industry recorded on profiles", sum(bool(r["industry"]) for r in profiles.values()))
train, test = Counter(), Counter()
seen = set()
audit = Counter()
horizons = Counter()
for row in records("email_sends"):
    if None in row or None in row.values():
        audit["malformed"] += 1
        continue
    audit["complete"] += 1
    if row["status"] != "sent" or row["sequence_step"] != "0":
        continue
    pid = row["profile_id"]
    assert pid not in seen
    seen.add(pid)
    profile = profiles[pid]
    start = parse(row["sent_at"])
    assert profile["first_sent_at"] == row["sent_at"]
    claim = parse(profile["claimed_at"]) if profile["claimed_at"] else None
    if claim and claim <= start:
        audit["already claimed"] += 1
        continue
    audit["eligible"] += 1
    for days in (3, 7, 14):
        assert start + timedelta(days=days) < datetime(2026,10,29,tzinfo=timezone.utc)
        horizons[days] += int(bool(claim and claim <= start + timedelta(days=days)))
    y = int(bool(claim and claim <= start + timedelta(days=7)))
    cell = (row["locale"], start.hour // 6)
    if start.date().isoformat() < "2026-05-25":
        train[cell, y] += 1
    elif start.date().isoformat() >= "2026-06-01":
        test[cell, y] += 1
    else:
        audit["maturation gap"] += 1
print(audit, "horizon claims", horizons)
print("train/test", [(sum(c.values()),sum(n for (_,y),n in c.items() if y)) for c in (train,test)])
for mode in ("pooled","locale","time","joint"):
    def key(cell):
        return {"pooled": (), "locale":cell[:1], "time":cell[1:], "joint":cell}[mode]
    n, k = Counter(), Counter()
    for (cell,y), count in train.items():
        n[key(cell)] += count
        k[key(cell)] += y * count
    total = sum(test.values())
    loss = brier = predicted = fallback = 0
    for (cell,y), count in test.items():
        group = key(cell)
        if n[group]:
            p = (1+k[group]) / (200+n[group])
        else:
            p = (1+sum(k.values())) / (200+sum(n.values()))
            fallback += count
        loss -= count * (math.log(p) if y else math.log1p(-p))
        brier += count * (p-y)**2
        predicted += p*count
    print(mode, "log loss, Brier, expected claims, fallback rows:", loss/total,brier/total,predicted,fallback)
# Training examples: fixed locale and all four UTC windows, including sparse ones.
for block in range(4):
    cell = ("de-de", block)
    k = train[cell, 1]
    n = k + train[cell, 0]
    print("de-de training block", block, "n, k, posterior mean:", n, k, (1+k)/(200+n))

"""Prototype v2: parameterize by FINAL normal angle; scan candidate mother sets."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np


def angle_gap(a, b):
    return abs((a - b + 90) % 180 - 90)


def min_mag(q, chirp):
    qx, qy = q
    if chirp == 0:
        return float(np.hypot(qx, qy))
    return float(np.hypot(qx, max(0.0, abs(qy) - 2.0)))


def harmonics(qf, qo, qb):
    return {
        "org": (qo, 0),
        "blu": (qb, 1),
        "fix": (qf, 0),
        "org-fix": (qo - qf, 0),
        "blu-fix": (qb - qf, 1),
        "blu-org": (qb - qo, 1),
        "blu-org-fix": (qb - qo - qf, 1),
    }


def evaluate(qf, ao, bo, fo, fb):
    """ao,bo final angles; fo,fb mother frequencies."""
    qo = fo * np.array([np.cos(np.radians(ao)), np.sin(np.radians(ao))])
    qb = fb * np.array([np.cos(np.radians(bo)), np.sin(np.radians(bo))])
    detail = {n: min_mag(q, s) for n, (q, s) in harmonics(qf, qo, qb).items()}
    worst = min(detail, key=detail.get)
    return detail[worst], worst, detail


def search(qf, mo, mb, step=0.1):
    fo = np.hypot(*mo)
    fb = np.hypot(*mb)
    ao0 = np.degrees(np.arctan2(mo[1], mo[0]))
    bo0 = np.degrees(np.arctan2(mb[1], mb[0]))
    rows = []
    for ao in np.arange(25.0, 65.0001, step):
        for bo in np.arange(15.0, 48.0001, step):
            w, name, _ = evaluate(qf, ao, bo, fo, fb)
            if w >= 0.8:
                do = angle_gap(ao, ao0)
                db = angle_gap(bo, bo0)
                rows.append((do + db, do, db, ao, bo, w, name))
    rows.sort()
    return (fo, fb, ao0, bo0), rows


sets = {
    "A": dict(mo=np.array([2.0, 2.0]), mb=np.array([0.5, 2.5])),
    "B": dict(mo=np.array([2.5, 1.5]), mb=np.array([0.75, 2.25])),
    "C": dict(mo=np.array([1.5, 2.5]), mb=np.array([0.5, 2.0])),
    "D": dict(mo=np.array([2.25, 2.25]), mb=np.array([0.75, 2.75])),
}
qf = np.array([3.0, 0.0])
for tag, cfg in sets.items():
    info, rows = search(qf, cfg["mo"], cfg["mb"])
    fo, fb, ao0, bo0 = info
    w0, n0, d0 = evaluate(qf, ao0, bo0, fo, fb)
    print(f"--- set {tag}: orange mother {cfg['mo']} (a0={ao0:.2f}, f={fo:.3f}), "
          f"blue mother {cfg['mb']} (b0={bo0:.2f}, f={fb:.3f})")
    print(f"    at originals: worst={w0:.3f} at {n0}  detail=" +
          " ".join(f"{k}:{v:.3f}" for k, v in d0.items()))
    print(f"    feasible={len(rows)}")
    for r in rows[:6]:
        print("    obj %6.3f dO %5.2f dB %5.2f aO %6.2f aB %6.2f worst %.3f %s" % r)
    # best feasible with orange kept within 2 deg
    kept = [r for r in rows if r[1] <= 2.0]
    print("    feasible with orange within 2deg:", len(kept),
          ("best " + " ".join(f"{kept[0][3]:.2f},{kept[0][4]:.2f},dB={kept[0][2]:.2f}") if kept else ""))
    both = [r for r in rows if r[1] <= 2.0 and r[2] <= 2.0]
    print("    feasible with BOTH marks within 2deg:", len(both))

"""Numerical prototype for the transmission proofing station."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

# Mother screen vectors: cycles per unit (x, y), read from the three rulers.
MOTHER = {
    "fix": np.array([3.0, 0.0]),
    "org": np.array([2.4, 1.8]),     # |q|=3, normal angle 36.87 deg
    "blu": np.array([1.2, 2.4]),     # |q|=sqrt(7.2)=2.683, angle 63.435 deg
}
ORIG_ANGLE = {"org": float(np.degrees(np.arctan2(1.8, 2.4))),
              "blu": float(np.degrees(np.arctan2(2.4, 1.2)))}
print("mother angles", ORIG_ANGLE)
print("mother freqs", {k: float(np.hypot(*v)) for k, v in MOTHER.items()})


def rotation(theta_deg):
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    return np.array([[c, -s], [s, c]])


def minimum_local_magnitude(q, chirp):
    """Closed-form min over y in [-1,1] of |(qx, qy + chirp*2y)|."""
    qx, qy = q
    if chirp == 0:
        return float(np.hypot(qx, qy))
    return float(np.hypot(qx, max(0.0, abs(qy) - 2.0)))


def evaluate(th_org, th_blu):
    qo = rotation(th_org) @ MOTHER["org"]
    qb = rotation(th_blu) @ MOTHER["blu"]
    qf = MOTHER["fix"]
    harmonics = {
        "org": (qo, 0),
        "blu": (qb, 1),
        "fix": (qf, 0),
        "org-fix": (qo - qf, 0),
        "blu-fix": (qb - qf, 1),
        "blu-org": (qb - qo, 1),
        "blu-org-fix": (qb - qo - qf, 1),
    }
    detail = {name: minimum_local_magnitude(q, s) for name, (q, s) in harmonics.items()}
    worst_name = min(detail, key=detail.get)
    return detail[worst_name], worst_name, detail


def angle_gap(a, b):
    return abs((a - b + 90) % 180 - 90)


feasible = []
for th_org in np.arange(25.0, 65.0001, 0.25):
    for th_blu in np.arange(15.0, 48.0001, 0.25):
        worst, name, _ = evaluate(th_org, th_blu)
        if worst >= 0.8:
            d_o = angle_gap(th_org, ORIG_ANGLE["org"])
            d_b = angle_gap(th_blu, ORIG_ANGLE["blu"])
            feasible.append((d_o + d_b, d_o, d_b, th_org, th_blu, worst, name))
feasible.sort()
print("feasible grid points:", len(feasible))
for row in feasible[:15]:
    print("obj %6.3f dOrg %5.2f dBlu %5.2f  thOrg %5.2f thBlu %5.2f  worst %.3f %s" % row)

w, name, detail = evaluate(ORIG_ANGLE["org"], ORIG_ANGLE["blu"])
print("at original angles: worst %.3f at %s" % (w, name))
for k, v in detail.items():
    print("  %-12s %.4f" % (k, v))

# Examine feasibility regions: which angle combos fail and why
fails = {}
for th_org in np.arange(25.0, 65.0001, 0.5):
    for th_blu in np.arange(15.0, 48.0001, 0.5):
        worst, name, _ = evaluate(th_org, th_blu)
        if worst < 0.8:
            fails.setdefault(name, 0)
            fails[name] += 1
print("fail reasons (0.5-deg grid):", fails)

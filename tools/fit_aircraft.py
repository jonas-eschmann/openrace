"""Fits the aircraft model of src/presets.h to recorded flights.

python3 tools/fit_aircraft.py layout.txt flight-directory[@ms]...      (needs numpy)

Every piece of half a second of the race starts from a free state; the recorded commands then have to explain where the marks appear in the pictures. The position filter is only used for a first guess and for which mark is which, because its estimate already leans on the present model.
@ms: the VIDEO_DELAY of the preset the flight was flown with, which is contained in its log: 20 (robust, the default) or 12 (measured, rotor).
Prints the parameters fitted to all flights, to each flight alone (their spread is what the ranges of a preset have to cover), and how well the parameters fitted to the other flights predict each flight.
"""
import csv, sys
import numpy as np

NAMES = ["lag up [ms]", "lag down/up", "linear thrust", "drag xy [1/s]", "drag z [1/s]", "rate P roll/pitch", "rate P yaw", "rate D", "delay [ms]", "tilt [deg]", "drag power"]
START = np.array([40, 1.5, 0.2, 0.9, 0.4, 240, 120, 1.4, 30, 28.5, 0]) # presets::Robust; delay: command to picture, COMMAND_DELAY + VIDEO_DELAY; drag: at hover thrust, power: DRAG_POWER, how much of it grows with the motor speed
STEP = np.array([1, 0.05, 0.02, 0.05, 0.05, 6, 4, 0.06, 1, 0.1, 0.1])
PRIOR = np.array([40, 0.8, 0.4, 2, 2, 200, 100, 1.5, 20, 1.5, 1]) # weak: only what the flights leave open stays near START
MOTOR_THRUST, MASS, IDLE, SAG, G = 0.44, 0.0272, 0.055, 0.17, 9.81
MOUNT, FOCAL, SECONDS, SUBSTEPS = np.array([0.022, 0, 0.012]), 130, 0.5, 4
LOCAL = np.array([0.05]*3 + [0.3]*3 + [0.08]*3 + [1.5]*3 + [3, 0.1]) # position, velocity, attitude, rates, thrust acceleration, thrust scale: uncertainty of the first guess
LOCAL_STEP = LOCAL*0.02

def matrix(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], -1), np.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], -1), np.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1)], -2)
def turn(q, a):
    w, x, y, z = np.moveaxis(q, -1, 0)
    b = np.concatenate([np.ones_like(a[..., :1]), a/2], -1)
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    p, r, s, t = np.moveaxis(b, -1, 0)
    return np.stack([w*p - x*r - y*s - z*t, w*r + x*p + y*t - z*s, w*s - x*t + y*p + z*r, w*t + x*s - y*r + z*p], -1)
def marks(path):
    outer, opening, outer_radius, opening_radius = 0.29, 0.211, 0.215, 0.145
    band, r = (outer + opening)/2, (outer_radius + opening_radius)/2
    d = band - r + r*0.70710678
    local = np.array([(0, band, 0), (0, 0, band), (0, -band, 0), (0, 0, -band)] + [(0, d if k & 1 else -d, d if k & 2 else -d) for k in range(4, 8)])
    points = []
    for line in open(path):
        x, y, z, yaw, pitch, roll = map(float, line.split())
        a, b, c = np.radians([yaw, pitch, roll])
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
        points.append(np.array([x, y, z]) + local@(Rz@Ry@Rx).T)
    return np.concatenate(points)

def pieces(flight):
    directory, _, video_delay = flight.partition("@")
    video_delay = float(video_delay or 20)/1000
    rows = [r for r in csv.DictReader(open(directory + "/flight.csv"))]
    g = lambda k, R=rows: np.array([float(r[k]) for r in R])
    t, age, phase = g("t"), g("video_age"), np.array([r["phase"] for r in rows])
    command, velocity = np.stack([g(k) for k in ("throttle", "roll_rate", "pitch_rate", "yaw_rate")], 1), np.stack([g(k) for k in ("vx", "vy", "vz")], 1)
    updates = list(csv.DictReader(open(directory + "/updates.csv")))
    ut, position, attitude = g("t", updates), np.stack([g(k, updates) for k in ("x", "y", "z")], 1), np.stack([g(k, updates) for k in ("qw", "qx", "qy", "qz")], 1)
    seen = {}
    for r in csv.DictReader(open(directory + "/marks.csv")):
        if int(r["mark"]) >= 0:
            seen.setdefault(r["t"], []).append((float(r["u"]), float(r["v"]), float(r["std"]), int(r["mark"])))
    race = np.where(phase == "race")[0]
    n = int(SECONDS*100)
    result = []
    for k in range(race[0] + 10, race[-1] - n - 6, n):
        observed = []
        for j in np.where((ut > t[k] + 0.03) & (ut < t[k] + 0.03 + SECONDS))[0]:
            row = np.argmin(abs(t - ut[j])) # the rows of a tick carry the same time in both files up to the print
            for u, v, std, mark in seen.get(updates[j]["t"], []):
                observed.append((t[row] - age[row] + video_delay - t[k], u, v, std, mark)) # arrival of the picture after the beginning
        j = np.argmin(abs(ut - 0.04 - t[k]))
        if len(observed) < 60 or phase[k + n + 5] != "race":
            continue
        result.append((np.concatenate([position[j], velocity[max(0, k - 1)], [0, 0, 0], command[k - 3, 1:], [12, 1]]), attitude[j], command[k - 1:k + n + 6], np.array(observed)))
    return result

def simulate(theta, x, attitude, command): # theta, x: rows; returns positions and attitudes after every tick
    lag, ratio, linear, drag, drag_z, p, p_yaw, d, _, _, power = theta.T
    h = 0.01/SUBSTEPS
    position, velocity, rate, a, scale = x[:, 0:3].copy(), x[:, 3:6].copy(), x[:, 9:12].copy(), x[:, 12].copy(), x[:, 13]
    q, spin = turn(attitude, x[:, 6:9]), np.zeros_like(rate)
    P, D = np.stack([p, p, p_yaw], 1), np.stack([d, d, d*0.64], 1)
    rising, falling = h/(lag/1000), h/(lag*ratio/1000)
    blend, K = ((rising + falling)/2)[:, None], np.stack([drag, drag, drag_z], 1)
    trail = [(position, q)]
    for k in range(command.shape[1]):
        motor = IDLE + (1 - IDLE)*np.clip(command[:, k, 0], 0, 1)
        voltage = 1 - SAG*motor
        w = motor*voltage*np.sqrt(voltage)
        target = 4*MOTOR_THRUST/MASS*(linear*w + (1 - linear)*w*w)
        for _ in range(SUBSTEPS):
            a = a + (target - a)*np.where(target > a, rising, falling)
            spin = spin + (P*(command[:, k, 1:] - rate) - D*spin - spin)*blend
            rate = rate + spin*h
            R = matrix(q)
            body = -K*(1 + power*(np.sqrt(np.maximum(scale*a, 0)/G) - 1))[:, None]*np.einsum("nji,nj->ni", R, velocity)
            body[:, 2] += scale*a
            force = np.einsum("nij,nj->ni", R, body)
            force[:, 2] -= G
            position, velocity = position + velocity*h, velocity + force*h
            q = turn(q, rate*h)
        trail.append((position, q))
    return np.stack([p for p, _ in trail], 1), np.stack([q for _, q in trail], 1)

class Fit:
    def __init__(self, data, points):
        self.x = np.array([d[0] for d in data]); self.guess = self.x.copy(); self.attitude = np.array([d[1] for d in data]); self.command = np.array([d[2] for d in data])
        self.owner = np.concatenate([np.full(len(d[3]), i) for i, d in enumerate(data)]); self.observed = np.concatenate([d[3] for d in data]); self.points = points
    def residuals(self, theta, x):
        position, q = simulate(np.broadcast_to(theta, (len(x), len(theta))) if theta.ndim == 1 else theta, x, self.attitude, self.command)
        theta = np.broadcast_to(theta, (len(x), theta.shape[-1]))
        o, i = self.observed, self.owner
        s = np.clip((o[:, 0] - theta[i, 8]/1000)*100 + 1, 0, position.shape[1] - 1.001) # the first command of a piece acts one tick before its beginning
        k = s.astype(int); s = (s - k)[:, None]
        p = position[i, k]*(1 - s) + position[i, k + 1]*s
        b = q[i, k + 1]*np.sign((q[i, k]*q[i, k + 1]).sum(1, keepdims=True))
        b = q[i, k]*(1 - s) + b*s
        R = matrix(b/np.linalg.norm(b, axis=1, keepdims=True))
        local = np.einsum("nji,nj->ni", R, self.points[o[:, 4].astype(int)] - p) - MOUNT
        tilt = np.radians(theta[i, 9]); c, sn = np.cos(tilt), np.sin(tilt)
        depth = np.maximum(c*local[:, 0] + sn*local[:, 2], 0.05)
        pixel = np.stack([160 - FOCAL*local[:, 1]/depth, 120 + FOCAL*(sn*local[:, 0] - c*local[:, 2])/depth], 1)
        sigma = np.sqrt(1.5**2 + o[:, 3]**2 + (FOCAL*0.006/depth)**2)[:, None]
        return (o[:, 1:3] - pixel)/sigma
    def solve(self, theta, free=True, iterations=12):
        x, n, L, M = self.guess.copy(), len(self.guess), self.x.shape[1], len(theta)
        theta = theta.astype(float).copy(); damping = 1e-2
        def cost(theta, x):
            r = self.residuals(theta, x); e = (r*r).sum(1)
            return (np.where(e < 9, e, 6*np.sqrt(e) - 9)).sum() + (((x - self.guess)/LOCAL)**2).sum() + (((theta - START)/PRIOR)**2).sum()
        now = cost(theta, x)
        for _ in range(iterations):
            r = self.residuals(theta, x); e = np.sqrt((r*r).sum(1)); weight = np.where(e < 3, 1, 3/np.maximum(e, 1e-9))
            JL = np.zeros((len(r), 2, L)); JG = np.zeros((len(r), 2, M))
            for j in range(L):
                y = x.copy(); y[:, j] += LOCAL_STEP[j]; JL[:, :, j] = (self.residuals(theta, y) - r)/LOCAL_STEP[j]
            for j in range(M if free else 0):
                y = theta.copy(); y[j] += STEP[j]*0.2; JG[:, :, j] = (self.residuals(y, x) - r)/(STEP[j]*0.2)
            A = np.zeros((n, L, L)); B = np.zeros((n, L, M)); a = np.zeros((n, L))
            np.add.at(A, self.owner, np.einsum("nki,nkj,n->nij", JL, JL, weight)); np.add.at(B, self.owner, np.einsum("nki,nkj,n->nij", JL, JG, weight)); np.add.at(a, self.owner, -np.einsum("nki,nk,n->ni", JL, r, weight))
            A += np.diag(1/LOCAL**2); a -= (x - self.guess)/LOCAL**2
            C = np.einsum("nki,nkj,n->ij", JG, JG, weight) + np.diag(1/PRIOR**2); c = -np.einsum("nki,nk,n->i", JG, r, weight) - (theta - START)/PRIOR**2
            improved = False
            for _ in range(6):
                inverse = np.linalg.inv(A*(1 + damping*np.eye(L)))
                S = C*(1 + damping*np.eye(M)) - np.einsum("nki,nkl,nlj->ij", B, inverse, B)
                step = np.linalg.solve(S, c - np.einsum("nki,nkl,nl->i", B, inverse, a)) if free else np.zeros(M)
                new_theta, new_x = theta + step, x + np.einsum("nij,nj->ni", inverse, a - np.einsum("nij,j->ni", B, step))
                new_theta[:8] = np.maximum(new_theta[:8], [5, 0.3, -1, -1, -1, 30, 15, 0.05])
                new = cost(new_theta, new_x)
                if new < now:
                    improved = now - new > 1e-4*now; theta, x, now, damping = new_theta, new_x, new, damping/5; break
                damping *= 6
            if not improved:
                break
        self.theta, self.x, self.cost = theta, x, now
        self.std = np.sqrt(np.diag(np.linalg.inv(C - np.einsum("nki,nkl,nlj->ij", B, np.linalg.inv(A), B)))) if free else None
        r = self.residuals(theta, x); self.rms = np.sqrt(np.minimum((r*r).sum(1), 25).mean()/2)
        return self

if __name__ == "__main__":
    points = marks(sys.argv[1])
    flights = [(d, pieces(d)) for d in sys.argv[2:]]
    flights = [(d, p) for d, p in flights if len(p) > 4]
    everything = Fit([p for _, f in flights for p in f], points)
    before = everything.solve(START, free=False).rms
    everything.solve(START)
    print("%-20s %8s %8s %8s   each flight alone" % ("", "before", "all", "+-"))
    alone = [Fit(f, points).solve(everything.theta) for _, f in flights]
    for j, name in enumerate(NAMES):
        print("%-20s %8.2f %8.2f %8.2f   %s" % (name, START[j], everything.theta[j], everything.std[j], " ".join("%7.2f" % a.theta[j] for a in alone)))
    print("mark error in units of its noise: %.3f before, %.3f fitted (%d pieces, %d marks)" % (before, everything.rms, len(everything.x), len(everything.owner)))
    if len(flights) < 2:
        raise SystemExit
    print("\nper flight, parameters from the other flights only")
    for k, (d, f) in enumerate(flights):
        others = Fit([p for i, (_, g) in enumerate(flights) for p in g if i != k], points).solve(everything.theta).theta
        fit = Fit(f, points)
        old, new = fit.solve(START, free=False), None; old_rms, scale = old.rms, np.median(old.x[:, 13])
        new = fit.solve(others, free=False)
        print("%-46s mark error %.3f -> %.3f, thrust %.3f -> %.3f of the model" % (d[-46:], old_rms, new.rms, scale, np.median(new.x[:, 13])))

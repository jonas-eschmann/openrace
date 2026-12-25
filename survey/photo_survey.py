"""Recovers the relative gate layout from photos: bundle adjustment over the centres of the four orange patches of every gate.
Gate frame: origin at the opening centre, x = flight direction out of the printed front, y = left and z = up when looking along x (FLU)."""
import json, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

W, H = 1071, 1428
# patches as seen from the printed front (RunCam readable): T top, B bottom, L the "T" logo side, R the drone drawing side
photos = {
    1705: (1, dict(a=dict(T=(425,590),B=(412,1232),L=(117,855),R=(765,1075)), b=dict(T=(270,430),B=(300,945)), c=dict(T=(707,415),B=(632,890),R=(462,610),L=(930,745)), d=dict(T=(972,550)))),
    1706: (1, dict(a=dict(T=(600,398),B=(615,1085),L=(282,752),R=(970,783)), c=dict(B=(697,848),R=(487,610)), b=dict(T=(350,392),B=(392,910)))),
    1707: (1, dict(d=dict(T=(585,555),B=(550,1150),L=(195,945),R=(895,845)), b=dict(T=(410,305),B=(432,762),R=(180,585)), c=dict(T=(822,385),B=(742,885)))),
    1708: (0, dict(a=dict(T=(290,505),B=(398,758),R=(212,775),L=(470,545)), b=dict(T=(625,437),B=(645,708),R=(492,545)), c=dict(T=(710,690),B=(703,930),L=(572,1010),R=(823,660)), d=dict(T=(287,780),B=(408,998),R=(525,1030)))),
    1709: (0, dict(a=dict(T=(598,535),B=(570,757),R=(458,597),L=(722,725)), d=dict(T=(337,580),B=(350,812),L=(438,600)), c=dict(T=(390,792),B=(415,995),L=(255,830),R=(567,1005)))),
    1710: (0, dict(b=dict(T=(393,680),B=(768,790),L=(665,958),R=(553,580)), c=dict(T=(283,1105),B=(695,1095),L=(405,1183),R=(690,1003)), a=dict(T=(262,655),B=(578,745),R=(345,795)), d=dict(T=(175,970),B=(520,985),L=(345,825),R=(395,1155)))),
    1711: (0, dict(a=dict(T=(378,480),B=(705,495),L=(695,627),R=(455,352)), b=dict(T=(420,860),B=(722,780),L=(495,950),R=(700,668)), c=dict(T=(245,840),B=(553,765),L=(347,680)), d=dict(T=(212,530),B=(530,520),R=(345,653)))),
}
OUTER = 0.58          # listed outer size
BAND = 0.2585        # centre of the printed band from the gate centre, from the rim-to-band ratio in photo 1706
PATCH = dict(T=(0,0,BAND), B=(0,0,-BAND), L=(0,-BAND,0), R=(0,BAND,0))  # x points out of the back, i.e. a viewer in front looks along +x with y to the left
PATCH = {k: np.array(v, float) for k, v in PATCH.items()}
PATCH['L'], PATCH['R'] = PATCH['R'], PATCH['L']  # left as seen by that viewer is +y
gates, ids = 'abcd', list(photos)

def unpack(x):
    focal = np.exp(x[:2]) * 1000
    g = x[2:2+24].reshape(4, 6); c = x[26:26+6*len(ids)].reshape(-1, 6)
    return focal, {k: g[i] for i, k in enumerate(gates)}, {k: c[i] for i, k in enumerate(ids)}

def project(focal, camera, points):  # camera optical frame: z forward, x right, y down
    p = Rotation.from_rotvec(camera[:3]).apply(points) + camera[3:]
    z = np.maximum(p[:, 2], 0.05)
    return np.stack([W/2 + focal*p[:, 0]/z, H/2 + focal*p[:, 1]/z], 1)

def residuals(x, raw=False):
    focal, G, C = unpack(x); out = []
    for i in ids:
        f, seen = photos[i]
        for g, marks in seen.items():
            pts = Rotation.from_rotvec(G[g][:3]).apply(np.stack([PATCH[m] for m in marks])) + G[g][3:]
            out.append(project(focal[f], C[i], pts) - np.array(list(marks.values())))
    r = np.concatenate(out)
    if raw: return r
    prior = np.concatenate([10*(x[:2]-np.log([0.97, 1.41])), 1e3*np.array([G['c'][5]-0.29])])
    return np.concatenate([r.ravel(), prior])

# box with outward printed fronts: the viewer in front of a gate looks inwards. Corner compass from photo 1709: a = back-right, b = right-front, c = front-left, d = left-back
heading = dict(a=-135, b=135, c=45, d=-45)
G0 = {g: np.r_[Rotation.from_euler('z', h, degrees=True).as_rotvec(), -0.29*np.cos(np.radians(h)), -0.29*np.sin(np.radians(h)), 0.29] for g, h in heading.items()}
view = {1705: -115, 1706: -135, 1707: -45, 1708: 0, 1709: 90, 1710: 150, 1711: 180}  # viewing azimuth
roll = {1710: 90, 1711: 90}
best = None
def camera_guess(az, elevation, distance, roll):
    f = Rotation.from_euler('ZY', [az, elevation], degrees=True)  # FLU camera
    optical = np.array([[0,-1,0],[0,0,-1],[1,0,0]], float)
    R = Rotation.from_euler('z', roll, degrees=True).as_matrix() @ optical @ f.as_matrix().T
    return np.r_[Rotation.from_matrix(R).as_rotvec(), R @ (-(np.array([0,0,0.29]) - distance*f.apply([1,0,0])))]
cams = []
for i in ids:  # resection of each view against the ideal box over a grid of starts
    f, seen = photos[i]; focal = [970, 1410][f]
    pts = np.concatenate([Rotation.from_rotvec(G0[g][:3]).apply(np.stack([PATCH[m] for m in marks])) + G0[g][3:] for g, marks in seen.items()])
    uv = np.concatenate([np.array(list(m.values()), float) for m in seen.values()])
    sols = [least_squares(lambda c: (project(focal, c, pts)-uv).ravel(), camera_guess(az, e, 1.3, r), loss='soft_l1', f_scale=20, max_nfev=60) for az in range(-180, 180, 45) for e in (20, 50) for r in (0, 90, -90)]
    s = min(sols, key=lambda s: s.cost); cams.append(s.x)
    print(i, 'resection rms px', np.sqrt(np.mean((project(focal, s.x, pts)-uv)**2)).round(1))
x0 = np.concatenate([np.log([0.97, 1.41]), *[G0[g] for g in gates], *cams])
s = least_squares(residuals, x0, loss='soft_l1', f_scale=4, max_nfev=300)
focal, G, C = unpack(s.x); r = residuals(s.x, raw=True)
print('focal px', focal.round(0), 'rms px', np.sqrt((r**2).mean()).round(2), 'median', np.median(np.abs(r)).round(2), 'max', np.abs(r).max().round(1))
# level frame: z = mean gate up axis, floor through the lowest rims, origin at the box centre, x = flight direction of gate c
Rg = {g: Rotation.from_rotvec(G[g][:3]).as_matrix() for g in gates}; pg = {g: G[g][3:] for g in gates}
up = sum(Rg[g][:, 2] for g in gates); up /= np.linalg.norm(up)
xa = Rg['c'][:, 0] - up*(up@Rg['c'][:, 0]); xa /= np.linalg.norm(xa)
A = np.stack([xa, np.cross(up, xa), up]); o = np.mean([pg[g] for g in gates], 0)
z0 = np.mean([(A@(pg[g]-o))[2] for g in gates]) - OUTER/2
layout = {}
for g in 'cbad':
    p = A@(pg[g]-o); p[2] -= z0; R = A@Rg[g]
    yaw, pitch, roll_ = Rotation.from_matrix(R).as_euler('ZYX', degrees=True)
    layout[g] = dict(position=p.round(4).tolist(), yaw=round(yaw,2), pitch=round(pitch,2), roll=round(roll_,2)); print(g, layout[g])
cameras = {i: dict(position=(A@(-Rotation.from_rotvec(C[i][:3]).as_matrix().T@C[i][3:]-o)-[0,0,z0]).round(3).tolist(), rotation=(Rotation.from_rotvec(C[i][:3]).as_matrix()@A.T).round(6).tolist(), focal=float(focal[photos[i][0]])) for i in ids}
for i in ids: print(i, 'camera at', cameras[i]['position'])
json.dump(dict(gates=layout, photos=cameras, outer=OUTER), open(sys.argv[1], 'w'), indent=1)

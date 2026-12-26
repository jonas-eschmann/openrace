"""Fits lens and camera tilt from recordings of the aircraft standing still on the floor.

python calibrate_camera.py layout.txt placements.txt      placements.txt: one line per recording, `fly-log-directory x y yaw`, in metres and degrees, good to about 5 cm and 10 degrees
python calibrate_camera.py layout.txt placements.txt --lens-known      keeps the lens in src/airframe.h, as measured by calibrate_lens.py, and fits the tilt: one or two placements are enough
python calibrate_camera.py --test                         recovers a made-up camera from synthetic recordings
"""
import os, re, sys, tempfile
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
def constant(file, name):
    return float(re.search(rf'\b{name} = (-?[\d.]+)', open(os.path.join(SOURCE, file)).read()).group(1))
NAMES = ['CENTER_X', 'CENTER_Y', 'FOCAL_X', 'FOCAL_Y', 'DISTORTION', 'DISTORTION_2']
LENS = np.array([constant('airframe.h', n) for n in NAMES])
TILT, FOCAL = constant('camera.h', 'TILT'), constant('camera.h', 'FOCAL')
OFFSET = np.array([0.022, 0, 0.012])
HEIGHT = constant('pilot.h', 'GROUND_HEIGHT')
OUTER_HALF, OPENING_HALF, OUTER_RADIUS, OPENING_RADIUS = [constant('course.h', n) for n in ['OUTER_HALF', 'OPENING_HALF', 'OUTER_RADIUS', 'OPENING_RADIUS']]
PRIOR = np.array([15, 10, 60, 60, 0.1, 0.001, 10, 3]) # one sigma of lens, tilt and roll before the measurement
LENS_KNOWN = '--lens-known' in sys.argv
if LENS_KNOWN:
    sys.argv.remove('--lens-known')
    PRIOR[:6] = [0.5, 0.5, 0.5, 0.5, 0.001, 0.001]

def lens_pixel(lens, a, b):
    radius = np.hypot(a, b) + 1e-9
    angle = np.arctan(radius)
    scale = angle*(1 + lens[4]*angle**2 + lens[5]*angle**4)/radius
    return np.stack([lens[0] + lens[2]*scale*a, lens[1] + lens[3]*scale*b], -1)
def marks(layout):
    band, middle = (OUTER_HALF + OPENING_HALF)/2, (OUTER_RADIUS + OPENING_RADIUS)/2
    d = band - middle + middle*np.sqrt(0.5)
    local = np.array([[0, band, 0], [0, 0, band], [0, -band, 0], [0, 0, -band], [0, -d, -d], [0, d, -d], [0, -d, d], [0, d, d]])
    points = np.concatenate([local @ Rotation.from_euler('ZYX', g[3:], degrees=True).as_matrix().T + g[:3] for g in layout])
    return points, np.tile([0, 0, 0, 0, 1, 1, 1, 1], len(layout))
def project(x, pose, points): # x: lens, tilt, roll
    tilt, roll = np.radians(x[6:8])
    right, down = np.array([0, -1, 0]), np.array([np.sin(tilt), 0, -np.cos(tilt)])
    axes = np.stack([np.cos(roll)*right + np.sin(roll)*down, np.cos(roll)*down - np.sin(roll)*right, [np.cos(tilt), 0, np.sin(tilt)]])
    body = Rotation.from_euler('z', pose[2], degrees=True).as_matrix()
    optical = (points - np.array([pose[0], pose[1], HEIGHT]) - body @ OFFSET) @ body @ axes.T
    pixel = lens_pixel(x, optical[:, 0]/np.maximum(optical[:, 2], 1e-3), optical[:, 1]/np.maximum(optical[:, 2], 1e-3))
    pixel[optical[:, 2] < 0.1] = -1e4
    return pixel
def steady_marks(path): # detections of a still camera, clustered over the recording
    data = np.atleast_2d(np.genfromtxt(os.path.join(path, 'marks.csv'), delimiter=',', skip_header=1))
    frames, found = len(np.unique(data[:, 0])), []
    remaining = data
    while len(remaining):
        near = lambda c: (np.hypot(remaining[:, 1] - c[0], remaining[:, 2] - c[1]) < 4) & (remaining[:, 3] == remaining[0, 3])
        member = near(remaining[0, 1:3])
        member = near(np.median(remaining[member, 1:3], 0)) | (np.arange(len(remaining)) == 0)
        if member.sum() > 0.25*frames:
            found.append([*np.median(remaining[member, 1:3], 0), remaining[0, 3]])
        remaining = remaining[~member]
    found = np.array(found).reshape(-1, 3)
    return np.c_[lens_pixel(LENS, (found[:, 0] - 160)/FOCAL, (found[:, 1] - 120)/FOCAL), found[:, 2]]
def fit(layout, observed, poses):
    points, classes = marks(layout)
    start = np.r_[LENS, TILT, 0]
    x = np.r_[start, np.ravel(poses)]
    pose_prior = np.tile([0.05, 0.05, 10], len(poses))
    for gate in [90, 60, 40, 25, 15, 10, 8, 8]: # receiver pixels
        pairs = []
        for i, o in enumerate(observed):
            pixel = project(x[:8], x[8 + 3*i:11 + 3*i], points)
            distance = np.linalg.norm(pixel[:, None] - o[None, :, :2], axis=-1) + 1e6*(classes[:, None] != o[None, :, 2])
            pairs += [(i, a, b) for a, b in enumerate(distance.argmin(1)) if distance[a, b] < gate and distance[:, b].argmin() == a]
        def residuals(x):
            r = [(project(x[:8], x[8 + 3*i:11 + 3*i], points[[a for k, a, b in pairs if k == i]]) - o[[b for k, a, b in pairs if k == i], :2]).ravel()/2 for i, o in enumerate(observed)]
            return np.concatenate(r + [(x[:8] - start)/PRIOR, (x[8:] - np.ravel(poses))/pose_prior])
        solution = least_squares(residuals, x, loss='soft_l1', x_scale=np.r_[PRIOR, pose_prior])
        x = solution.x
    r = 2*residuals(x)[:2*len(pairs)]
    deviation = np.sqrt(np.diag(np.linalg.pinv(solution.jac.T @ solution.jac)))
    return x, deviation, len(pairs), np.sqrt(2*np.mean(r**2))
def report(x, deviation, n, rms):
    print(f'{n} marks matched, rms distance {rms:.2f} receiver pixels')
    for name, value, std in zip(NAMES + ['TILT', 'roll'], x, deviation):
        print(f'{name:10s} {value:9.3f} +- {std:.3f}')
    if rms > 5 or n < (12 if LENS_KNOWN else 40):
        print('NOT USABLE: check the placements and the layout')

if __name__ == '__main__':
    if sys.argv[1] == '--test':
        rng = np.random.default_rng(0)
        layout = np.loadtxt(os.path.join(SOURCE, '..', 'survey', 'layout.txt'))
        points, classes = marks(layout)
        truth = np.r_[LENS + [-8, 7, 0.08*LENS[2], 0.055*LENS[3], -0.04, 0], 29.5, 1.2]
        if LENS_KNOWN:
            truth[:6] = LENS
        with tempfile.TemporaryDirectory() as directory:
            observed, guesses = [], []
            for i, pose in enumerate([(-0.95, 0, 0), (-0.75, 0.55, -35), (-0.7, -0.6, 40), (0.95, 0.1, 180), (0.7, 0.6, -140), (0.0, -0.8, 90), (0.1, 0.8, -90)][:2 if LENS_KNOWN else None]):
                recording = os.path.join(directory, str(i))
                os.makedirs(recording)
                pixel = project(truth, pose, points)
                # receiver pixel -> canonical pixel through the constants `fly` was built with
                a, b = (pixel[:, 0] - LENS[0])/LENS[2], (pixel[:, 1] - LENS[1])/LENS[3]
                angle = np.minimum(np.hypot(a, b), 1.5)
                u, v = 160 + FOCAL*np.tan(angle)*a/np.hypot(a, b), 120 + FOCAL*np.tan(angle)*b/np.hypot(a, b)
                inside = (u > 3) & (u < 317) & (v > 3) & (v < 237) & (pixel[:, 0] > 0)
                with open(os.path.join(recording, 'marks.csv'), 'w') as f:
                    f.write('t,u,v,class,std\n')
                    for t in range(60):
                        for k in np.flatnonzero(inside):
                            if rng.random() > 0.3:
                                f.write(f'{t},{u[k] + rng.normal(0, 1)},{v[k] + rng.normal(0, 1)},{classes[k]},1\n')
                        f.write(f'{t},{rng.uniform(0, 320)},{rng.uniform(0, 240)},0,1\n')
                observed.append(steady_marks(recording))
                guesses.append(np.array(pose) + rng.normal(0, [0.03, 0.03, 5]))
        result = fit(layout, observed, np.array(guesses))
        report(*result)
        error = np.abs(result[0][:8] - truth)
        assert (error < [6, 6, 8, 8, 0.03, 0.03, 1, 0.5]).all(), error
        print('ok')
    else:
        placements = [line.split() for line in open(sys.argv[2]) if line.strip()]
        report(*fit(np.loadtxt(sys.argv[1]), [steady_marks(p[0]) for p in placements], np.array([[float(v) for v in p[1:4]] for p in placements])))

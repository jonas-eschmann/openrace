"""Measures the lens with a checkerboard shown full screen on a flat display. The size of the squares does not matter.

python calibrate_lens.py --board board.pdf         writes the pattern
python calibrate_lens.py views 5800                captures views from the live video into the directory `views`, then fits; Q or 4 minutes end the capture
python calibrate_lens.py views                     fits the views captured earlier
python calibrate_lens.py --test                    recovers a made-up lens from drawn video

Needs numpy, scipy and opencv-python. `receive_video` is taken from build/ or --receiver.
"""
import argparse, glob, os, re, subprocess, sys, tempfile, threading, time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
AIRFRAME = open(os.path.join(ROOT, 'src', 'airframe.h')).read()
NAMES = ['CENTER_X', 'CENTER_Y', 'FOCAL_X', 'FOCAL_Y', 'DISTORTION', 'DISTORTION_2']
LENS = np.array([float(re.search(rf'\b{n} = (-?[\d.]+)', AIRFRAME).group(1)) for n in NAMES])
WIDTH, HEIGHT = 720, 484
COLUMNS, ROWS = 9, 6 # squares
INNER = COLUMNS - 1, ROWS - 1
BOARD = np.array([[x - (INNER[0] - 1)/2, y - (INNER[1] - 1)/2, 0] for y in range(INNER[1]) for x in range(INNER[0])])
GRID = 6, 5       # cells of the picture that should all contain corners
MAX_VIEWS, MIN_VIEWS = 60, 12

def write_board(path): # 16:10 page
    square, width, height = 26, 280, 175 # mm
    left, bottom, mm = (width - COLUMNS*square)/2, (height - ROWS*square)/2, 72/25.4
    draw = '0 g\n' + ''.join(f'{(left + x*square)*mm:.3f} {(bottom + y*square)*mm:.3f} {square*mm:.3f} {square*mm:.3f} re\n' for y in range(ROWS) for x in range(COLUMNS) if (x + y) % 2 == 0) + 'f\n'
    objects = ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [3 0 R] /Count 1 >>', f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width*mm:.3f} {height*mm:.3f}] /Contents 4 0 R /Resources << >> >>', f'<< /Length {len(draw)} >>\nstream\n{draw}endstream']
    text, offsets = '%PDF-1.4\n', []
    for i, o in enumerate(objects):
        offsets.append(len(text))
        text += f'{i + 1} 0 obj\n{o}\nendobj\n'
    start = len(text)
    text += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n' + ''.join(f'{o:010d} 00000 n \n' for o in offsets) + f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n'
    open(path, 'w', newline='\n').write(text)

def find(picture): # corners in receiver pixels, or None
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (WIDTH//2, HEIGHT//2), interpolation=cv2.INTER_AREA)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(small, INNER, flags=flags | cv2.CALIB_CB_FAST_CHECK)
    if not found:
        return None
    corners = np.float32(corners.reshape(-1, 2)*2 + 0.5)
    grid = corners.reshape(INNER[1], INNER[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=-1).min(), np.linalg.norm(np.diff(grid, axis=1), axis=-1).min())
    if spacing < 12:
        return None
    window = int(np.clip(spacing*0.35, 4, 11))
    corners = cv2.cornerSubPix(cv2.GaussianBlur(grey, (0, 0), 1), corners.reshape(-1, 1, 2), (window, window), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01))
    return corners.reshape(-1, 2).astype(float) + 0.5 # pixel centres are at .5, as in lens.h

def cells(corners):
    c = np.clip((corners/[WIDTH, HEIGHT]*GRID).astype(int), 0, np.array(GRID) - 1)
    return {tuple(v) for v in c}
def signature(corners): # position, size and slant of a view, in pixels
    q = corners.reshape(INNER[1], INNER[0], 2)[[0, 0, -1, -1], [0, -1, 0, -1]]
    return min((np.ravel(q), np.ravel(q[::-1])), key=lambda s: s[0] + s[1])

class Capture:
    STEADY, NOVEL = 1.5, 35 # pixels: largest movement since the last picture, smallest mean difference from every stored view
    def __init__(self, directory):
        self.directory, self.previous, self.signatures, self.covered, self.message = directory, None, [], set(), 'no checkerboard'
    def add(self, picture):
        corners = find(picture)
        previous, self.previous = self.previous, corners
        if corners is None:
            self.message = 'no checkerboard'
            return corners, False
        if previous is None or np.abs(corners - previous).max() > self.STEADY:
            self.message = 'hold still'
            return corners, False
        s = signature(corners)
        if any(np.abs(s - other).mean() < self.NOVEL for other in self.signatures) and not cells(corners) - self.covered:
            self.message = 'have this view: move on'
            return corners, False
        cv2.imwrite(os.path.join(self.directory, f'{len(self.signatures):03d}.png'), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
        self.signatures.append(s)
        self.covered |= cells(corners)
        self.message = 'stored'
        return corners, True

def capture_live(directory, command, show=True, seconds=240):
    os.makedirs(directory, exist_ok=True)
    if glob.glob(os.path.join(directory, '*.png')):
        sys.exit(f'{directory} already holds views: choose another directory, or leave out the frequency to fit them')
    log = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
    latest, changed = [None, 0], threading.Condition()
    def read(): # keeps the newest picture only
        while len(data := process.stdout.read(WIDTH*HEIGHT*4)) == WIDTH*HEIGHT*4:
            with changed:
                latest[0], latest[1] = data, latest[1] + 1
                changed.notify()
                if not show: # test: every picture counts
                    changed.wait_for(lambda: latest[0] is None, 5)
        with changed:
            latest[1] = -1
            changed.notify()
    threading.Thread(target=read, daemon=True).start()
    capture, seen, flash, begin = Capture(directory), 0, 0, time.monotonic()
    try:
        while time.monotonic() - begin < seconds and len(capture.signatures) < MAX_VIEWS:
            with changed:
                changed.wait_for(lambda: latest[1] == -1 or latest[0] is not None, 0.2)
                data, number = latest
                latest[0] = None
                changed.notify()
            if data is None:
                if number == -1:
                    log.seek(0)
                    print('the video ended:', (log.read().decode(errors='replace').strip().splitlines() or ['no message'])[-1])
                    if not capture.signatures:
                        sys.exit('no views captured; is `fly` or another receiver still running?')
                    break
                if show and cv2.waitKey(1) & 0xff == ord('q'):
                    break
                continue
            picture = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]
            corners, stored = capture.add(picture)
            if stored:
                flash = time.monotonic()
                print(f'\a{len(capture.signatures)} views, {len(capture.covered)} of {GRID[0]*GRID[1]} cells', flush=True)
            if show:
                view = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
                w, h = WIDTH/GRID[0], HEIGHT/GRID[1]
                for x in range(GRID[0]):
                    for y in range(GRID[1]):
                        if (x, y) not in capture.covered:
                            cv2.rectangle(view, (int(x*w) + 2, int(y*h) + 2), (int((x + 1)*w) - 3, int((y + 1)*h) - 3), (60, 60, 230), 1)
                if corners is not None:
                    for c in corners:
                        cv2.circle(view, (int(c[0]), int(c[1])), 4, (80, 220, 80), 1)
                view = cv2.resize(view, (1280, 960))
                if time.monotonic() - flash < 0.3:
                    cv2.rectangle(view, (0, 0), (1279, 959), (80, 220, 80), 24)
                text = f'{len(capture.signatures)} views   {capture.message}   red: still missing   Q: done'
                for color, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                    cv2.putText(view, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, width, cv2.LINE_AA)
                cv2.imshow('lens calibration', view)
                if cv2.waitKey(1) & 0xff == ord('q'):
                    break
    finally:
        process.terminate()
        process.wait()
        if show:
            cv2.destroyAllWindows()

def lens_pixel(lens, camera): # lens.h
    a, b = camera[:, 0]/camera[:, 2], camera[:, 1]/camera[:, 2]
    radius = np.hypot(a, b) + 1e-12
    angle = np.arctan(radius)
    scale = angle*(1 + lens[4]*angle**2 + lens[5]*angle**4)/radius
    return np.stack([lens[0] + lens[2]*scale*a, lens[1] + lens[3]*scale*b], -1)
def in_camera(pose):
    points = BOARD @ cv2.Rodrigues(pose[:3])[0].T + pose[3:]
    points[:, 2] = np.maximum(points[:, 2], 1e-2)
    return points
def errors(lens, pose, corners):
    return lens_pixel(lens, in_camera(pose)) - corners
def first_pose(lens, corners): # undistort, then the pose of a plane
    a, b = (corners[:, 0] - lens[0])/lens[2], (corners[:, 1] - lens[1])/lens[3]
    distorted = np.hypot(a, b) + 1e-12
    angle = distorted.copy()
    for _ in range(20):
        angle = np.clip(distorted/(1 + lens[4]*angle**2 + lens[5]*angle**4), 0, 1.45)
    flat = np.stack([a, b], -1)*(np.tan(angle)/distorted)[:, None]
    ok, rotation, translation = cv2.solvePnP(BOARD, flat, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    return best_pose(lens, np.r_[rotation.ravel(), translation.ravel()], corners)
def best_pose(lens, pose, corners):
    return least_squares(lambda p: errors(lens, p, corners).ravel(), pose, loss='soft_l1', max_nfev=50).x
def fit(views, weights): # weights: 0 for corners to leave out
    views, terms = np.array(views), len(LENS)
    x = np.r_[LENS, np.concatenate([first_pose(LENS, v) for v in views])]
    n = 2*len(BOARD)
    pattern = lil_matrix((n*len(views), len(x)), dtype=int)
    pattern[:, :terms] = 1
    for i in range(len(views)):
        pattern[n*i:n*(i + 1), terms + 6*i:terms + 6*(i + 1)] = 1
    distances = lambda x: np.array([errors(x[:terms], x[terms + 6*i:terms + 6*(i + 1)], v) for i, v in enumerate(views)])
    s = least_squares(lambda x: (distances(x)*weights[..., None]).ravel(), x, jac_sparsity=pattern, loss='soft_l1', x_scale=np.r_[10, 10, 30, 30, 0.1, 0.1, np.tile([0.1, 0.1, 0.1, 0.3, 0.3, 0.3], len(views))], max_nfev=300)
    d = np.linalg.norm(distances(s.x), axis=-1)
    J = s.jac.toarray()
    deviation = np.sqrt(np.diag(np.linalg.pinv(J.T @ J))[:terms]*np.sum((d*weights)**2)/2/weights.sum())
    return s.x[:terms], deviation, d
def rms(distances, weights):
    return np.sqrt(np.sum(distances**2*weights)/weights.sum())
def calibrate(directory):
    paths = sorted(glob.glob(os.path.join(directory, '*.png')))
    views = [find(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)) for p in paths]
    views = np.array([v for v in views if v is not None])
    if len(views) < MIN_VIEWS:
        sys.exit(f'only {len(views)} views: at least {MIN_VIEWS} are needed')
    before = np.array([np.linalg.norm(errors(LENS, first_pose(LENS, v), v), axis=-1) for v in views])
    weights = np.ones(views.shape[:2])
    for _ in range(4): # on-screen text and dropouts displace single corners
        lens, deviation, distances = fit(views, weights)
        weights = (distances < max(4*np.median(distances), 1)).astype(float)
    lens, deviation, distances = fit(views, weights)
    unseen = np.zeros(weights.shape)
    parts = []
    for part in range(4):
        test = np.arange(len(views)) % 4 == part
        parts.append(fit(views[~test], weights[~test])[0])
        unseen[test] = [np.linalg.norm(errors(parts[-1], best_pose(parts[-1], first_pose(parts[-1], v), v), v), axis=-1) for v in views[test]]
    covered = set().union(*(cells(v[w > 0]) for v, w in zip(views, weights)))
    print(f'{len(views)} views, corners in {len(covered)} of {GRID[0]*GRID[1]} cells, {int((weights == 0).sum())} of {weights.size} corners left out')
    new = rms(unseen, weights)
    print(f'rms distance: {rms(before, weights):.2f} pixels with the present constants, {new:.2f} with the new ones (on views not used for the fit)')
    for name, value, std, old in zip(NAMES, lens, deviation, LENS):
        print(f'{name:12s} {value:9.3f} +- {std:.3f}   (now {old:g})')
    # the constants trade off against each other, so what counts is where a direction lands in the picture
    angle = np.radians(np.arange(5, 60, 5))
    radius = lambda l: l[2]*angle*(1 + l[4]*angle**2 + l[5]*angle**4)
    change = np.abs(np.array([radius(l) for l in parts]) - radius(lens)).max()
    print(f'leaving out a quarter of the views moves a direction by at most {change:.1f} pixels')
    for name, i, half in (('width', 0, 360), ('height', 1, 242)):
        angles = np.linspace(0, 1.3, 1301)
        print(f'the picture {name} spans about {2*np.degrees(np.interp(half, np.maximum.accumulate(lens[2 + i]*angles*(1 + lens[4]*angles**2 + lens[5]*angles**4)), angles)):.0f} degrees')
    if new > 1 or change > 4 or (deviation[:2] > 2).any() or len(covered) < 20 or (weights == 0).mean() > 0.15:
        print('NOT USABLE YET: capture more views, slanted ones and at the edges of the picture')
    return lens

def test():
    rng = np.random.default_rng(0)
    truth = np.array([351, 249, 250, 224, 0.5, -0.17])
    # texture: white page with the board in its middle, drawn through the lens by looking up every pixel's ray on the board plane
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    a, b = (x - truth[0])/truth[2], (y - truth[1])/truth[3]
    distorted = np.hypot(a, b)
    angle = distorted.copy()
    for _ in range(60):
        angle = 0.5*angle + 0.5*distorted/(1 + truth[4]*angle**2 + truth[5]*angle**4)
    rays = np.stack([a/distorted*np.sin(angle), b/distorted*np.sin(angle), np.cos(angle)], -1)
    def draw(pose):
        R = cv2.Rodrigues(pose[:3])[0]
        origin, direction = -R.T @ pose[3:], rays @ R
        s = -origin[2]/direction[..., 2]
        p = (origin + s[..., None]*direction)[..., :2] + [COLUMNS/2, ROWS/2]
        on = (s > 0) & (p > 0).all(-1) & (p < [COLUMNS, ROWS]).all(-1)
        page = (s > 0) & (p > -0.4).all(-1) & (p < np.array([COLUMNS, ROWS]) + 0.4).all(-1)
        image = np.where(on, np.where(np.floor(p).sum(-1) % 2 == 0, 25., 215.), np.where(page, 215., 90.))
        field = cv2.GaussianBlur(image, (0, 0), sigmaX=1.6, sigmaY=0.8)
        field = field[::2] + rng.normal(0, 8, (HEIGHT//2, WIDTH)) # a field has half the lines
        field = cv2.resize(field, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        field[430:] = 150 # propeller guards
        return np.repeat(np.clip(field, 0, 255).astype(np.uint8)[..., None], 4, -1)
    with tempfile.TemporaryDirectory() as directory:
        video = os.path.join(directory, 'video.rgb0')
        with open(video, 'wb') as f:
            for _ in range(70):
                distance = rng.uniform(4, 8)
                h, v = rng.uniform(-0.9, 0.9), rng.uniform(-0.65, 0.45)
                pose = np.r_[rng.normal(0, 0.35, 2), rng.normal(0, 0.3), np.sin(h)*distance, np.sin(v)*distance, np.cos(h)*np.cos(v)*distance]
                for _ in range(2):
                    f.write(draw(pose + np.r_[0, 0, 0, rng.normal(0, 0.002, 3)]).tobytes())
        views = os.path.join(directory, 'views')
        capture_live(views, ['cat', video], show=False)
        lens = calibrate(views)
    angle = np.linspace(0.05, 0.95, 19)
    radius = lambda l: l[2:4, None]*angle*(1 + l[4]*angle**2 + l[5]*angle**4)
    print('true', truth, 'largest displacement of a direction', np.abs(radius(lens) - radius(truth)).max())
    assert np.abs(radius(lens) - radius(truth)).max() < 2 and (np.abs(lens - truth)[:2] < 1.5).all()
    print('ok')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('views', nargs='?')
    parser.add_argument('mhz', nargs='?')
    parser.add_argument('--board')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--receiver', default=os.path.join(ROOT, 'build', 'receive_video'))
    arguments = parser.parse_args()
    if arguments.board:
        write_board(arguments.board)
    elif arguments.test:
        test()
    elif arguments.views:
        if arguments.mhz:
            capture_live(arguments.views, [arguments.receiver, arguments.mhz, '--frames'])
        calibrate(arguments.views)
    else:
        parser.error('nothing to do')

"""Draws what the estimator saw and believed during a flight recorded by `fly`.

python visualize_flight.py log-directory layout.txt output.mp4 [--truth truth.csv] [--from s] [--to s] [--speed 1]     times count from the start of the take-off
python visualize_flight.py log-directory layout.txt --live     follows a running `fly` in a window (needs pygame), Q closes it
"""
import argparse, os, re, subprocess, time
from multiprocessing import get_context
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
def constant(file, name):
    return float(re.search(rf'\b{name} = (-?[\d.]+)', open(os.path.join(SOURCE, file)).read()).group(1))
def constants(file, name):
    return np.array(eval(re.search(rf'{name}\(int i\)\{{\s*constexpr T VALUES\[\] = \{{(.*?)\}}', open(os.path.join(SOURCE, file)).read()).group(1)))
FOCAL, TILT, NEAR, FAR, MIN_INCIDENCE = [constant('camera.h', n) for n in ['FOCAL', 'TILT', 'NEAR', 'FAR', 'MIN_INCIDENCE']]
OFFSET = constants('camera.h', 'offset')
OUTER_HALF, OUTER_RADIUS, OPENING_HALF, OPENING_RADIUS, VIRTUAL_HALF = [constant('course.h', n) for n in ['OUTER_HALF', 'OUTER_RADIUS', 'OPENING_HALF', 'OPENING_RADIUS', 'VIRTUAL_HALF']]
ARENA = constants('course.h', 'arena_min'), constants('course.h', 'arena_max')
COURSE = open(os.path.join(SOURCE, 'course.h')).read()
PASSAGES = [int(g) for g in re.findall(r'\{(\d), (?:true|false)\}', COURSE)]
WINDOWS = np.array([[float(v) for v in row.split(',')] for row in re.findall(r'\{([^{}]*,[^{}]*,[^{}]*,[^{}]*,[^{}]*,[^{}]*)\},', COURSE)][4:8])
WIDTH, HEIGHT = 320, 240

SURFACE, PLANE, INK, SECONDARY, GRID, AXIS = '#191919', '#0b0b0b', '#efefef', '#9c9c9c', '#303030', '#474747'
ESTIMATE, DETECTION, TRUTH, REJECTED = '#338ced', '#e76624', '#00a888', '#dc3c3d'
SCALE = 2 # drawn larger and reduced, which smooths the lines
VIEW = 4  # screen pixels per camera pixel
FONTS = {}

def font(size, bold=False):
    if (size, bold) not in FONTS:
        FONTS[size, bold] = ImageFont.truetype(f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if bold else ""}.ttf', size*SCALE)
    return FONTS[size, bold]
def mix(color, amount, background=SURFACE):
    a, b = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (color, background)]
    return tuple(int(v) for v in np.round(a*amount + b*(1 - amount)))
def matrices(q):
    w, x, y, z = np.moveaxis(np.asarray(q), -1, 0)
    return np.moveaxis(np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]]), (0, 1), (-2, -1))
def euler(yaw, pitch, roll):
    (cy, cp, cr), (sy, sp, sr) = np.cos(np.radians([yaw, pitch, roll])), np.sin(np.radians([yaw, pitch, roll]))
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr], [-sp, cp*sr, cp*cr]])
def rounded_square(half, radius, n=9):
    angle = np.linspace(0, np.pi/2, n)
    corner = np.stack([np.cos(angle), np.sin(angle)], -1)*radius + half - radius
    turned = [corner @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) for a in np.arange(4)*np.pi/2]
    loop = np.concatenate(turned + [corner[:1]])
    return np.c_[np.zeros(len(loop)), loop]
def square_distance(p, half, radius):
    d = np.abs(p) - (half - radius)
    return np.hypot(*np.maximum(d, 0).T) + np.minimum(d.max(-1), 0) - radius
AXES = np.array([[0, -1, 0], [np.sin(np.radians(TILT)), 0, -np.cos(np.radians(TILT))], [np.cos(np.radians(TILT)), 0, np.sin(np.radians(TILT))]])
def optical(pose, points): # pose: x y z qw qx qy qz
    R = matrices(pose[3:])
    return (points - pose[:3] - R @ OFFSET) @ R @ AXES.T
def pixels(o):
    return o[:, :2]/np.maximum(o[:, 2:], 1e-6)*FOCAL + [WIDTH/2, HEIGHT/2]

class Flight:
    def __init__(self, arguments):
        read = lambda path: np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf8')
        table = lambda rows, names: np.stack([rows[n].astype(float) for n in names.split()], -1)
        POSE = 'x y z qw qx qy qz'
        self.video = np.memmap(os.path.join(arguments.log, 'onboard.rgb'), np.uint8, 'r').reshape(-1, HEIGHT, WIDTH, 3)
        flight, updates, marks = [read(os.path.join(arguments.log, f'{n}.csv')) for n in ('flight', 'updates', 'marks')]
        self.phase = flight['phase']
        self.zero = flight['t'][np.argmax(self.phase != 'ground')]
        self.t = flight['t'] - self.zero
        self.pose, self.velocity = table(flight, POSE), table(flight, 'vx vy vz')
        self.uncertainty, self.passed = 100*flight['uncertainty'], flight['passed']
        self.update_t, self.frame = updates['t'] - self.zero, updates['frame']
        self.prior, self.posterior = table(updates, 'prior_x prior_y prior_z prior_qw prior_qx prior_qy prior_qz'), table(updates, POSE)
        self.covariance = table(updates, 'xx yx yx yy').reshape(-1, 2, 2)
        self.marks = [table(marks, 'u v class mark')[slice(*r)] for r in zip(np.searchsorted(marks['t'], updates['t'], 'left'), np.searchsorted(marks['t'], updates['t'], 'right'))]
        self.used = np.array([(m[:, 3] >= 0).sum() for m in self.marks])
        self.found = np.array([len(m) for m in self.marks])
        self.truth = None
        if arguments.truth:
            truth = read(arguments.truth)
            self.truth = np.stack([np.interp(self.t, truth['t'] - self.zero, truth[n]) for n in 'xyz'], -1)
            self.error = 100*(self.pose[:, :3] - self.truth)
            self.distance = np.linalg.norm(self.error, axis=1)
            racing = self.phase == 'race'
            self.rms = np.sqrt(np.cumsum(self.distance**2*racing)/np.maximum(np.cumsum(racing), 1))
        self.load_course(arguments.layout)
    def load_course(self, layout):
        self.gates = [(g[:3], euler(*g[3:])) for g in np.loadtxt(layout)]
        self.windows = [(g[:3], euler(*g[3:])) for g in WINDOWS]
        band, middle = (OUTER_HALF + OPENING_HALF)/2, (OUTER_RADIUS + OPENING_RADIUS)/2
        d = band - middle + middle*np.sqrt(0.5)
        local = np.array([[0, band, 0], [0, 0, band], [0, -band, 0], [0, 0, -band], [0, -d, -d], [0, d, -d], [0, -d, d], [0, d, d]])
        self.points = np.concatenate([local @ R.T + p for p, R in self.gates])
        self.edges = [[rounded_square(*size) @ R.T + p for size in ((OUTER_HALF, OUTER_RADIUS), (OPENING_HALF, OPENING_RADIUS))] for p, R in self.gates]
    def expected(self, pose): # marks the filter can look for from this pose, as in mark_visible()
        o = optical(pose, self.points)
        p = pixels(o)
        visible = (o[:, 2] > NEAR) & (o[:, 2] < FAR) & (p > 3).all(1) & (p < [WIDTH - 3, HEIGHT - 3]).all(1)
        eye = pose[:3] + matrices(pose[3:]) @ OFFSET
        ray = self.points - eye
        for i, (position, R) in enumerate(self.gates):
            own = np.arange(len(self.points))//8 == i
            visible &= ~own | (np.abs(ray @ R[:, 0]) > MIN_INCIDENCE*np.linalg.norm(ray, axis=1))
            a, b = (eye - position) @ R, (self.points - position) @ R
            s = a[0]/np.where(a[0] == b[:, 0], 1, a[0] - b[:, 0])
            hit = a[1:] + s[:, None]*(b[:, 1:] - a[1:])
            visible &= own | (a[0]*b[:, 0] >= 0) | (square_distance(hit, OUTER_HALF, OUTER_RADIUS) >= 0) | (square_distance(hit, OPENING_HALF, OPENING_RADIUS) <= 0)
        return p, visible

class Tail: # complete new lines of a growing file
    def __init__(self, path):
        self.path, self.file, self.rest = path, None, ''
    def read(self): # None: the file was started again
        if self.file is None:
            if not os.path.exists(self.path):
                return []
            self.file = open(self.path)
        if os.fstat(self.file.fileno()).st_size < self.file.tell():
            self.file, self.rest = None, ''
            return None
        lines = (self.rest + self.file.read()).split('\n')
        self.rest = lines.pop()
        return [line.split(',') for line in lines if line and line[0].isdigit()]

class LiveFlight(Flight): # the last seconds of a flight that is still being recorded
    KEEP = 8
    def __init__(self, arguments):
        self.log, self.truth, self.zero = arguments.log, None, 0
        self.load_course(arguments.layout)
        self.restart()
    def restart(self):
        self.tails = [Tail(os.path.join(self.log, f'{n}.csv')) for n in ('flight', 'updates', 'marks')]
        self.rows, self.update_rows, self.mark_rows, self.picture = [], [], {}, None
    def poll(self): # whether there is anything to draw
        new = [tail.read() for tail in self.tails] # updates before marks, see recorder.h
        if any(n is None for n in new):
            self.restart()
            return False
        self.rows += new[0]
        for t, *mark in new[2]:
            self.mark_rows.setdefault(t, []).append([float(mark[i]) for i in (0, 1, 2, 4)])
        self.update_rows += new[1]
        if not self.rows or not self.update_rows:
            return False
        oldest = float(self.rows[-1][0]) - self.KEEP
        self.rows = [r for r in self.rows if float(r[0]) > oldest]
        self.update_rows = [r for r in self.update_rows[:-1] if float(r[0]) > oldest] + self.update_rows[-1:]
        self.mark_rows = {t: m for t, m in self.mark_rows.items() if float(t) > oldest or t == self.update_rows[-1][0]}
        numbers = np.array([[r[0], *r[2:]] for r in self.rows], float)
        self.phase = np.array([r[1] for r in self.rows])
        self.t, self.pose, self.velocity = numbers[:, 0], numbers[:, 1:8], numbers[:, 8:11]
        self.uncertainty, self.passed = 100*numbers[:, 11], numbers[:, 14].astype(int)
        updates = np.array(self.update_rows, float)
        self.update_t, self.frame = updates[:, 0], updates[:, 1].astype(int)
        self.prior, self.posterior = updates[:, 2:9], updates[:, 9:16]
        self.covariance = updates[:, [16, 17, 17, 18]].reshape(-1, 2, 2)
        self.marks = [np.array(self.mark_rows.get(r[0], [])).reshape(-1, 4) for r in self.update_rows]
        self.used = np.array([(m[:, 3] >= 0).sum() for m in self.marks])
        self.found = np.array([len(m) for m in self.marks])
        return True
    @property
    def video(self):
        return self
    def __getitem__(self, frame):
        with open(os.path.join(self.log, 'onboard.rgb'), 'rb') as file:
            file.seek(int(frame)*WIDTH*HEIGHT*3)
            data = file.read(WIDTH*HEIGHT*3)
        if len(data) == WIDTH*HEIGHT*3:
            self.picture = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
        return self.picture if self.picture is not None else np.zeros((HEIGHT, WIDTH, 3), np.uint8)

class Canvas:
    def __init__(self):
        self.image = Image.new('RGB', (1920*SCALE, 1080*SCALE), PLANE)
        self.draw = ImageDraw.Draw(self.image)
    def line(self, points, color, width=2):
        if len(points) > 1:
            self.draw.line([tuple(p) for p in np.asarray(points)*SCALE], fill=color, width=round(width*SCALE), joint='curve')
    def polygon(self, points, fill=None, outline=None, width=2):
        self.draw.polygon([tuple(p) for p in np.asarray(points)*SCALE], fill=fill, outline=outline, width=round(width*SCALE))
    def circle(self, center, radius, fill=None, outline=None, width=2):
        x, y = np.asarray(center)*SCALE
        self.draw.ellipse([x - radius*SCALE, y - radius*SCALE, x + radius*SCALE, y + radius*SCALE], fill=fill, outline=outline, width=round(width*SCALE))
    def box(self, x, y, w, h, fill=SURFACE):
        self.draw.rectangle([x*SCALE, y*SCALE, (x + w)*SCALE, (y + h)*SCALE], fill=fill)
    def text(self, x, y, text, size=15, color=INK, bold=False, anchor='ls'):
        self.draw.text((x*SCALE, y*SCALE), text, fill=color, font=font(size, bold), anchor=anchor)
    def mark(self, center, kind, radius, **style): # square: orange patch, circle: white corner arc
        if kind == 0:
            self.polygon(np.asarray(center) + radius*np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]), **style)
        else:
            self.circle(center, radius, **style)
    def cross(self, center, radius, color, width):
        for s in (-1, 1):
            self.line(np.asarray(center) + radius*np.array([[-1, -s], [1, s]]), color, width)

def draw_camera(c, f, k, target):
    c.image.paste(Image.fromarray(f.video[f.frame[k]]).resize((WIDTH*VIEW*SCALE, HEIGHT*VIEW*SCALE), Image.Resampling.BICUBIC), (0, 0))
    for i, edges in enumerate(f.edges):
        for loop in edges:
            o = optical(f.posterior[k], loop)
            p = pixels(o)*VIEW
            for a, b, near in zip(p[:-1], p[1:], np.minimum(o[:-1, 2], o[1:, 2]) > 0.06):
                if near and max(np.abs(a).max(), np.abs(b).max()) < 4000:
                    c.line([a, b], ESTIMATE, 3 if i == target else 1.5)
    tracks = {}
    for back in range(k, -1, -1):
        if f.update_t[k] - f.update_t[back] > 0.2:
            break
        for u, v, _, mark in f.marks[back]:
            if mark >= 0:
                track = tracks.setdefault(int(mark), [])
                if not track or track[-1][0] - back <= 4: # a longer gap ends the track
                    track.append((back, u*VIEW, v*VIEW))
    for track in tracks.values():
        if k - track[0][0] <= 3:
            for n, (a, b) in enumerate(zip(track[:-1], track[1:])):
                c.line([a[1:], b[1:]], mix(DETECTION, max(0.95 - 0.06*n, 0.35)), 1.5)
    predicted, visible = f.expected(f.prior[k])
    predicted *= VIEW
    used = {int(m) for m in f.marks[k][:, 3] if m >= 0}
    for i in np.flatnonzero(visible):
        if i not in used:
            c.mark(predicted[i], int(i % 8 >= 4), 7, outline=INK, width=1.5)
    for u, v, kind, mark in f.marks[k]:
        p = np.array([u, v])*VIEW
        if mark >= 0:
            c.line([predicted[int(mark)], p], INK, 2)
            c.mark(p, kind, 6, fill=DETECTION, outline=PLANE, width=1)
        else:
            c.cross(p, 8, PLANE, 5)
            c.cross(p, 8, REJECTED, 3)
    c.box(1280, 0, 640, 1080, PLANE)
    c.box(0, 960, 1280, 120, PLANE)

def draw_map(c, f, i, k, target, passage):
    left, top, width, height = 1296, 44, 608, 470
    scale = 215
    at = lambda p: np.stack([left + width/2 + scale*np.asarray(p)[..., 0], top + height/2 - scale*np.asarray(p)[..., 1]], -1)
    c.text(left, 30, 'Map from above', 17, bold=True)
    c.box(left, top, width, height)
    c.polygon(at([[ARENA[a][0], ARENA[b][1]] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]), outline=AXIS, width=1)
    c.text(*(at([ARENA[0][0], ARENA[0][1]]) + [6, -8]), 'flyable area', 13, SECONDARY)
    c.line(np.array([[left + width - 16 - scale/2, top + height - 14], [left + width - 16, top + height - 14]]), SECONDARY, 2)
    c.text(left + width - 16 - scale/4, top + height - 20, '50 cm', 13, SECONDARY, anchor='ms')
    pose = f.pose[i]
    R = matrices(pose[3:])
    eye = pose[:3] + R @ OFFSET
    for mark in f.marks[k][:, 3]:
        if mark >= 0:
            c.line(at([eye, f.points[int(mark)]]), mix(DETECTION, 0.45), 1)
    for j, (p, G) in enumerate(f.gates):
        side = G[:, 1]*OUTER_HALF
        c.line(at([p - side, p + side]), INK if j == target else SECONDARY, 6 if j == target else 4)
        outward = p[:2]/np.linalg.norm(p[:2])*0.055
        c.text(*at(p[:2] - outward), str(j + 1), 13, INK, anchor='mm')
    if passage >= 4: # free-air window
        p, G = f.windows[passage - 4]
        ends = np.array([p - G[:, 1]*VIRTUAL_HALF, p + G[:, 1]*VIRTUAL_HALF])
        for s in np.arange(0, 1, 0.2):
            c.line(at(ends[0] + (ends[1] - ends[0])*np.array([[s], [s + 0.1]])), INK, 2)
    recent = slice(np.searchsorted(f.t, f.t[i] - 2), i + 1)
    if f.truth is not None:
        c.line(at(f.truth[recent]), TRUTH, 5)
    c.line(at(f.pose[recent]), ESTIMATE, 2)
    nose, side = R[:2, 0]/np.linalg.norm(R[:2, 0]), R[:2, 1]/np.linalg.norm(R[:2, 1])
    if f.truth is not None:
        c.circle(at(f.truth[i]), 10, outline=TRUTH, width=3)
    c.polygon(at(pose[:2] + 0.05*np.array([1.3*nose, -nose + 0.8*side, -0.5*nose, -nose - 0.8*side])), fill=ESTIMATE, outline=PLANE, width=1)

def draw_offset(c, f, i, k):
    left, top, size, limit = 1296, 566, 270, 10
    c.text(left, 552, 'Position error from above' if f.truth is not None else 'Position uncertainty', 17, bold=True)
    c.box(left, top, size, size)
    center = np.array([left + size/2, top + size/2])
    scale = (size/2 - 12)/limit
    for ring in (5, 10):
        c.circle(center, ring*scale, outline=GRID, width=1.5)
        c.text(center[0], center[1] + ring*scale - 4, f'{ring} cm', 12, SECONDARY, anchor='ms')
    at = lambda e: center + np.clip(np.asarray(e)*[1, -1], -limit, limit)*scale
    offset = np.zeros(2)
    if f.truth is not None:
        recent = slice(np.searchsorted(f.t, f.t[i] - 1), i + 1)
        c.line(at(f.error[recent, :2]), mix(ESTIMATE, 0.5), 2)
        offset = f.error[i, :2]
        c.cross(center, 7, TRUTH, 3)
    values, vectors = np.linalg.eigh(f.covariance[k])
    angle = np.linspace(0, 2*np.pi, 49)
    ellipse = np.stack([np.cos(angle), np.sin(angle)], -1)*200*np.sqrt(np.maximum(values, 0)) @ vectors.T
    c.line(at(offset + ellipse), ESTIMATE, 2)
    c.circle(at(offset), 6, fill=ESTIMATE, outline=SURFACE)
    c.text(left + 8, top + 18, "ellipse: filter's own 2-sigma", 12, SECONDARY)

def draw_strip(c, f, t, top, height, title, series, limit, ticks, unit='', left=1296, width=608, legend=()):
    c.text(left, top - 14, title, 17, bold=True)
    c.box(left, top, width, height)
    right = left + width - 14
    begin = left + 40
    y = lambda v: top + height - 8 - np.clip(np.asarray(v, float), 0, limit)/limit*(height - 18)
    for tick in ticks:
        c.line([[begin, y(tick)], [right, y(tick)]], GRID if tick else AXIS, 1)
        c.text(begin - 6, y(tick), f'{tick}{unit}', 12, SECONDARY, anchor='rm')
    for times, values, color, line_width in series:
        shown = (times > t - 6) & (times <= t)
        points = np.stack([right - (t - times[shown])/6*(right - begin), y(values[shown])], -1)
        c.line(points, color, line_width)
        if len(points):
            c.circle(points[-1], 4, fill=color, outline=SURFACE)
    x = left + width
    for name, color in reversed(legend):
        c.text(x, top - 12, name, 13, SECONDARY, anchor='rs')
        x -= font(13).getlength(name)/SCALE + 8
        c.line([[x - 16, top - 17], [x, top - 17]], color, 3)
        x -= 30

def draw_status(c, f, i, k, laps):
    at_race = f.phase[i] == 'race'
    lap = (f'lap {min(f.passed[i]//len(PASSAGES) + 1, laps)} of {laps}' if laps else f'lap {f.passed[i]//len(PASSAGES) + 1}') if at_race else f.phase[i].replace('return', 'stop')
    tiles = [('Phase', lap), ('Speed', f'{np.linalg.norm(f.velocity[i]):.1f} m/s'), ('Marks used / found', f'{f.used[k]} / {f.found[k]}')]
    if f.truth is not None:
        tiles.append(('Position error', f'{f.distance[i]:.1f} cm'))
        tiles.append(('RMS while racing', f'{f.rms[i]:.1f} cm' if f.rms[i] else '-'))
    else:
        tiles.append(('Position uncertainty', f'{f.uncertainty[i]:.1f} cm'))
        tiles.append(('Position x, y, z', ', '.join(f'{100*v:.0f}' for v in f.pose[i, :3]) + ' cm'))
    for j, (label, value) in enumerate(tiles):
        c.text(16 + 176*j, 988, label, 14, SECONDARY)
        c.text(16 + 176*j, 1020, value, 23, bold=True)
    c.text(1264, 988, 'The filter works on the frame shown,', 14, SECONDARY, anchor='rs')
    c.text(1264, 1008, 'about 40 ms old; the map shows now', 14, SECONDARY, anchor='rs')
    x, y = 16, 1058
    def entry(symbol, text):
        nonlocal x
        symbol(np.array([x + 10, y - 5]))
        c.text(x + 28, y, text, 14, SECONDARY)
        x += 28 + font(14).getlength(text)/SCALE + 22
    entry(lambda p: (c.line([p - [10, 0], p], DETECTION, 1.5), c.mark(p + [4, 0], 0, 6, fill=DETECTION)), 'detected patch + track')
    entry(lambda p: c.mark(p, 1, 6, fill=DETECTION), 'detected corner')
    entry(lambda p: c.line([p - [8, 0], p + [8, 0]], INK, 2), 'filter correction')
    entry(lambda p: c.mark(p, 1, 7, outline=INK, width=1.5), 'expected, not found')
    entry(lambda p: c.cross(p, 7, REJECTED, 3), 'not used')
    entry(lambda p: c.line([p - [9, 0], p + [9, 0]], ESTIMATE, 3), 'gates at estimated pose')

def render(t, warning=None):
    f, laps, speed = FLIGHT
    i = max(np.searchsorted(f.t, t, 'right') - 1, 0)
    k = max(np.searchsorted(f.update_t, t, 'right') - 1, 0)
    while f.frame[k] < 0 and k > 0:
        k -= 1
    passage = PASSAGES[f.passed[i] % len(PASSAGES)] if f.phase[i] == 'race' else -1
    target = passage if 0 <= passage < 4 else -1
    c = Canvas()
    draw_camera(c, f, k, target)
    draw_map(c, f, i, k, target, passage)
    draw_offset(c, f, i, k)
    known = f.truth is not None
    height = [(f.t, 100*f.truth[:, 2], TRUTH, 5)] if known else []
    draw_strip(c, f, t, 566, 270, 'Height, last 6 s', height + [(f.t, 100*f.pose[:, 2], ESTIMATE, 2)], 100, [0, 50, 100], left=1582, width=322)
    c.text(1904, 552, 'cm', 13, SECONDARY, anchor='rs')
    error = [(f.t, f.distance, INK, 2)] if known else []
    draw_strip(c, f, t, 888, 80, 'Error, cm' if known else 'Uncertainty, cm', error + [(f.t, f.uncertainty, ESTIMATE, 2)], 17, [0, 5, 10, 15], legend=[('actual', INK), ("filter's own 1-sigma", ESTIMATE)] if known else ())
    draw_strip(c, f, t, 1008, 62, 'Marks used per frame', [(f.update_t, f.used, DETECTION, 2)], 24, [0, 10, 20])
    x = 1904
    for name, color in ([('truth (simulator)', TRUTH)] if known else []) + [('estimate', ESTIMATE)]:
        c.text(x, 30, name, 14, SECONDARY, anchor='rs')
        x -= font(14).getlength(name)/SCALE + 8
        c.line([[x - 18, 25], [x, 25]], color, 4)
        x -= 34
    if speed != 1:
        c.box(12, 12, 150, 34)
        c.text(87, 29, f'{speed:g}x speed', 17, bold=True, anchor='mm')
    draw_status(c, f, i, k, laps)
    if warning:
        c.box(340, 420, 600, 90, REJECTED)
        c.text(640, 465, warning, 30, bold=True, anchor='mm')
    return np.asarray(c.image.reduce(SCALE)).tobytes()

def follow(arguments):
    global SCALE, FLIGHT
    import pygame
    SCALE = 1 # smooth lines would take four times as long
    flight = LiveFlight(arguments)
    FLIGHT = flight, None, 1
    pygame.display.init()
    pygame.display.set_caption('fly: ' + arguments.log)
    window = pygame.display.set_mode((1920, 1080), pygame.RESIZABLE | pygame.SCALED)
    clock, last, changed = pygame.time.Clock(), None, 0
    while not any(e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_q for e in pygame.event.get()):
        if flight.poll():
            t = flight.t[-1]
            if t != last:
                last, changed = t, time.monotonic()
            silent = time.monotonic() - changed > 0.5
            warning = 'fly is not running' if silent else 'NO VIDEO' if t - flight.update_t[-1] > 0.3 else None
            window.blit(pygame.image.frombuffer(render(t, warning), (1920, 1080), 'RGB'), (0, 0))
        elif flight.rows == []:
            window.fill(PLANE)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('log', 'layout'):
        parser.add_argument(name)
    parser.add_argument('output', nargs='?')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--truth')
    parser.add_argument('--from', dest='begin', type=float, default=-1)
    parser.add_argument('--to', type=float, default=np.inf)
    parser.add_argument('--speed', type=float, default=1)
    arguments = parser.parse_args()
    if arguments.live:
        follow(arguments)
        raise SystemExit
    if not arguments.output:
        parser.error('output is missing')
    flight = Flight(arguments)
    laps = max(int(np.ceil(flight.passed.max()/len(PASSAGES))), 1)
    FLIGHT = flight, laps, arguments.speed # inherited by the workers
    times = np.arange(max(arguments.begin, flight.t[0]), min(arguments.to, flight.t[-1]), arguments.speed/60)
    if arguments.output.endswith('.png'):
        Image.frombytes('RGB', (1920, 1080), render(times[0])).save(arguments.output)
    else:
        encoder = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', '60', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', arguments.output], stdin=subprocess.PIPE)
        with get_context('fork').Pool(5) as pool:
            for picture in pool.imap(render, times, 8):
                encoder.stdin.write(picture)
        encoder.stdin.close()
        encoder.wait()
    if flight.truth is not None:
        racing = flight.phase == 'race'
        print(f'racing: rms position error {flight.rms[-1]:.2f} cm, largest {flight.distance[racing].max():.1f} cm, {100*np.mean(flight.distance[racing] < 3*flight.uncertainty[racing]):.0f} % within 3 sigma')

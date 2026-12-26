"""Presentation video of a flight recorded by `fly`: the onboard picture with the detected marks and the gate model at the estimated pose, next to the same moment in 3D.
For all details of the filter use visualize_flight.py.

python visualize_race.py log-directory layout.txt output.mp4 [--from s] [--to s] [--speed 1]     times count from the start of the take-off
python visualize_race.py log-directory layout.txt output.png --from s     one picture
"""
import argparse, os, subprocess
from multiprocessing import get_context
import numpy as np
from PIL import Image
import visualize_flight as vf
from visualize_flight import SCALE, SURFACE, PLANE, INK, SECONDARY, GRID, AXIS, ESTIMATE, DETECTION, REJECTED, PASSAGES, OFFSET, WIDTH, HEIGHT, matrices, mix, optical

MARGIN, TOP, PANEL = 24, 84, 792 # the 3D view is PANEL x PANEL, the picture has the same height
PICTURE = PANEL*WIDTH//HEIGHT
VIEW = PANEL/HEIGHT # screen pixels per camera pixel
RATE = 60
VIDEO_LATENCY = 0.04 # s, age of the picture at the time of its update, see README
ORANGE, WHITE, RIM = '#e8622a', '#dcdcd8', '#050505'
PATCH_HALF, RIM_WIDTH = 0.095, 0.012 # look of the gates, see scene.h
RADIUS, ARM = vf.constant('vehicle.h', 'RADIUS'), vf.constant('vehicle.h', 'ARM')
PHASES = {'ground': 'on the ground', 'spool': 'take-off', 'hover': 'hover', 'return': 'stopping', 'land': 'landing', 'off': 'landed'}
TRACE = 1.3 # s until the trace has faded

class Panel(vf.Canvas):
    def __init__(self, width, height, color=PLANE):
        self.image = Image.new('RGB', (width*SCALE, height*SCALE), color)
        self.draw = vf.ImageDraw.Draw(self.image)

def ring(half, radius, angle): # outline of a rounded square seen from its centre
    direction = np.stack([np.cos(angle), np.sin(angle)], -1)
    low, high = np.zeros(len(angle)), np.full(len(angle), 2*half)
    for _ in range(40):
        middle = (low + high)/2
        inside = vf.square_distance(direction*middle[:, None], half, radius) < 0
        low, high = np.where(inside, middle, low), np.where(inside, high, middle)
    return np.c_[np.zeros(len(angle)), direction*low[:, None]]
def gate_model():
    edge = np.arctan(PATCH_HALF/((vf.OUTER_HALF + vf.OPENING_HALF)/2))
    side = np.r_[np.linspace(-edge, edge, 8, endpoint=False), np.linspace(edge, np.pi/2 - edge, 8, endpoint=False)]
    angle = np.r_[np.concatenate([side + i*np.pi/2 for i in range(4)]), 2*np.pi - edge]
    outline = lambda inset: (ring(vf.OUTER_HALF - inset, vf.OUTER_RADIUS - inset, angle), ring(vf.OPENING_HALF + inset, vf.OPENING_RADIUS + inset, angle))
    return outline(0), outline(RIM_WIDTH), np.tile(np.arange(16) < 8, 4)

class View: # perspective camera that circles slowly around the box
    def __init__(self, progress):
        azimuth, elevation, distance = np.radians(218 + 50*(progress - 0.5)), np.radians(40), 4.0
        target = np.array([-0.08, 0, 0.12])
        back = np.array([np.cos(elevation)*np.cos(azimuth), np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])
        right = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
        self.eye, self.axes = target + distance*back, np.array([right, -np.cross(back, right), -back])
        self.focal = PANEL*distance/1.95
    def __call__(self, points): # pixels and depth
        p = (np.asarray(points, float) - self.eye) @ self.axes.T
        return p[..., :2]/p[..., 2:]*self.focal + PANEL/2, p[..., 2]

def state(f, k): # index of the control step in which the picture was exposed
    return max(np.searchsorted(f.t, f.update_t[k] - VIDEO_LATENCY, 'right') - 1, 0)
def next_gate(f, i):
    return PASSAGES[f.passed[i] % len(PASSAGES)] if f.phase[i] == 'race' else -1

def draw_picture(f, k, target):
    c = Panel(PICTURE, PANEL)
    c.image.paste(Image.fromarray(f.video[f.frame[k]]).resize(c.image.size, Image.Resampling.BICUBIC))
    pose = f.posterior[k]
    for i in sorted(range(4), key=lambda i: i == target):
        for loop in f.model[i][0]:
            o = optical(pose, loop)
            for a, b in zip(o[:-1], o[1:]):
                if max(a[2], b[2]) < 0.04:
                    continue
                if min(a[2], b[2]) < 0.04: # cut at the picture plane
                    cut = a + (b - a)*(0.04 - a[2])/(b[2] - a[2])
                    a, b = (cut, b) if a[2] < 0.04 else (a, cut)
                line = vf.pixels(np.array([a, b]))*VIEW
                if np.abs(line).max() < 20000:
                    c.line(line, ESTIMATE, 3.5 if i == target else 2)
    model = vf.pixels(optical(pose, f.points))*VIEW
    for u, v, kind, mark in f.marks[k]:
        p = np.array([u, v])*VIEW
        if mark >= 0:
            c.line([model[int(mark)], p], INK, 2)
            c.mark(p, kind, 6, fill=DETECTION, outline=PLANE, width=1.5)
        else:
            c.cross(p, 6, PLANE, 4)
            c.cross(p, 6, REJECTED, 2)
    return c.image

def draw_scene(f, k, progress, target):
    c, view = Panel(PANEL, PANEL, SURFACE), View(progress)
    for v in np.arange(-1.5, 1.51, 0.25): # floor
        for line in ([[-1.5, v, 0], [1.5, v, 0]], [[v, -1.5, 0], [v, 1.5, 0]]):
            c.line(view(line)[0], mix(GRID, 0.55), 1)
    pose = f.posterior[k]
    position, R = pose[:3], matrices(pose[3:])
    first = np.argmax(f.update_t > 0)
    trace = f.posterior[first:k + 1, :3]
    age = f.update_t[k] - f.update_t[first:k + 1]
    on_floor = lambda p: np.asarray(p)*[1, 1, 0]
    recent = trace[age < TRACE]
    if len(recent) > 1:
        c.line(view(on_floor(recent))[0], '#0c0c0c', 4)
    for (outer, _), _, _ in f.model: # where the gates stand
        c.line(view(on_floor(outer))[0], '#101010', 4)
    c.polygon(view(on_floor(position) + RADIUS*f.circle)[0], fill='#080808')

    items = [] # painted from far to near
    def add(depth, draw, *arguments, **style):
        items.append((float(depth), len(items), draw, arguments, style))
    def path(points, color, width):
        p, depth = view(points)
        for a, b, d in zip(p[:-1], p[1:], (depth[:-1] + depth[1:])/2):
            add(d, c.line, [a, b], color, width)
    for i, (rim, face, orange) in enumerate(f.model):
        shade = 0.72 + 0.28*abs(f.gates[i][1][:, 0] @ view.axes[2])
        (outer, depth), (inner, _), (a, _), (b, _) = [view(loop) for loop in (*rim, *face)]
        for s in range(len(orange)):
            d = (depth[s] + depth[s + 1])/2
            for x, y in ((outer, a), (inner, b)):
                add(d + 1e-4, c.polygon, [x[s], x[s + 1], y[s + 1], y[s]], fill=RIM)
            add(d, c.polygon, [a[s], a[s + 1], b[s + 1], b[s]], fill=mix(ORANGE if orange[s] else WHITE, shade, '#000000'))
            if i == target:
                for loop in (outer, inner):
                    add(d - 1e-4, c.line, [loop[s], loop[s + 1]], ESTIMATE, 3)
    p, depth = view(trace)
    for n in range(len(trace) - 1):
        fresh = max(1 - age[n]/TRACE, 0)
        add((depth[n] + depth[n + 1])/2, c.line, [p[n], p[n + 1]], mix(ESTIMATE, 0.42 + 0.58*fresh), 1.5 + 3*fresh)
    path(np.linspace(position, on_floor(position), 8), AXIS, 1.5)
    lens = position + R @ OFFSET
    for mark in f.marks[k][:, 3].astype(int):
        if mark >= 0:
            path(np.linspace(lens, f.points[mark], 10), mix(DETECTION, 0.6), 1.2)
            q, d = view(f.points[mark])
            add(d - 0.06, c.circle, q, 4.5, fill=DETECTION, outline=INK, width=1.5)
    corner = np.array([[u, v, vf.FOCAL] for u, v in ((-WIDTH/2, -HEIGHT/2), (WIDTH/2, -HEIGHT/2), (WIDTH/2, HEIGHT/2), (-WIDTH/2, HEIGHT/2))])/vf.FOCAL*0.11
    corner = lens + corner @ vf.AXES @ R.T
    for q in corner: # field of view of the camera
        path([lens, q], INK, 1.2)
    path(np.r_[corner, corner[:1]], INK, 1.2)
    for x in (-1, 1): # aircraft in its true size
        for y in (-1, 1):
            duct = position + (np.array([x*ARM, y*ARM, 0]) + (RADIUS - ARM)*f.circle) @ R.T
            q, d = view(duct)
            add(d.mean(), c.polygon, q, fill=mix(ESTIMATE, 0.75), outline=INK, width=1.5)
    items.sort(key=lambda item: (-item[0], item[1]))
    for _, _, draw, arguments, style in items:
        draw(*arguments, **style)
    return c.image

def draw_header(c):
    right = MARGIN + PICTURE + MARGIN
    c.text(MARGIN, 40, 'Onboard video and gate model at the estimated pose', 22, bold=True)
    c.text(right, 40, 'Estimated flight in 3D', 22, bold=True)
    x = MARGIN
    def entry(symbol, text, width=20):
        nonlocal x
        symbol(np.array([x + width/2, 61]))
        c.text(x + width + 8, 66, text, 14, SECONDARY)
        x += width + 8 + vf.font(14).getlength(text)/SCALE + 26
    entry(lambda p: c.line([p - [10, 0], p + [10, 0]], ESTIMATE, 3), 'gate model (thick: next gate)')
    entry(lambda p: (c.mark(p - [9, 0], 0, 6, fill=DETECTION), c.mark(p + [9, 0], 1, 6, fill=DETECTION)), 'detected marks', 32)
    entry(lambda p: c.line([p - [9, 0], p + [9, 0]], INK, 2), 'distance to the model')
    entry(lambda p: c.cross(p, 6, REJECTED, 2), 'detection not used', 14)
    x = right
    entry(lambda p: c.line([p - [10, 0], p + [10, 0]], ESTIMATE, 4), 'trajectory')
    entry(lambda p: c.line([p - [10, 0], p + [10, 0]], mix(DETECTION, 0.6), 1.5), 'camera to marks in use')
    entry(lambda p: c.line([p - [10, 0], p + [10, 0]], INK, 1.5), 'field of view')

def draw_footer(c, f, i, k, laps, speed):
    t, racing = f.t[i], f.phase[i] == 'race'
    begin, end, crossings = f.race
    clock = '-' if t < begin else f'{min(t, end) - begin:.2f} s'
    done = [b - a for a, b in zip([begin] + crossings[:-1], crossings) if b <= t]
    lap = f'{min(f.passed[i]//len(PASSAGES) + 1, laps)} of {laps}' if racing else PHASES.get(f.phase[i], f.phase[i])
    tiles = [('Lap' if racing else 'Phase', lap, 190), ('Race time', clock, 150), ('Speed', f'{np.linalg.norm(f.velocity[i]):.1f} m/s', 140), ('Marks used', f'{f.used[k]}', 140), ('Lap times', '   '.join(f'{s:.2f} s' for s in done) or '-', 0)]
    x = MARGIN
    for label, value, width in tiles:
        c.text(x, 920, label, 15, SECONDARY)
        c.text(x, 954, value, 25, bold=True)
        x += width
    if speed != 1:
        c.text(MARGIN + PICTURE, 954, f'{speed:g}x speed', 25, bold=True, anchor='rs')
    # speed over the whole recording
    left, right, top, bottom = MARGIN + 44, 1920 - MARGIN, 984, 1052
    first, last = f.shown
    at = lambda s: left + (np.asarray(s) - first)/(last - first)*(right - left)
    height = lambda v: bottom - np.asarray(v)/f.top_speed*(bottom - top)
    for a, b, n in zip([begin] + crossings[:-1], crossings, range(laps)):
        c.box(at(a) + 1, top, at(b) - at(a) - 2, bottom - top)
        c.text(at(a) + 1, top - 8, f'Lap {n + 1}', 14, SECONDARY)
    for v in range(0, int(f.top_speed) + 1):
        c.line([[left, height(v)], [right, height(v)]], GRID if v else AXIS, 1)
        c.text(left - 8, height(v), f'{v}', 12, SECONDARY, anchor='rm')
    c.text(right, 976, 'Speed, m/s', 14, SECONDARY, anchor='rs')
    shown = (f.t >= first) & (f.t <= t)
    points = np.stack([at(f.t[shown]), height(np.linalg.norm(f.velocity[shown], axis=1))], -1)
    c.line(points, ESTIMATE, 2)
    if len(points):
        c.circle(points[-1], 5, fill=ESTIMATE, outline=PLANE)

def render(k):
    f, laps, speed = FLIGHT
    i = state(f, k)
    target = next_gate(f, i)
    target = target if 0 <= target < 4 else -1
    c = Panel(1920, 1080)
    progress = np.clip((f.update_t[k] - f.shown[0])/(f.shown[1] - f.shown[0]), 0, 1)
    c.image.paste(draw_picture(f, k, target), (MARGIN*SCALE, TOP*SCALE))
    c.image.paste(draw_scene(f, k, progress, target), ((2*MARGIN + PICTURE)*SCALE, TOP*SCALE))
    draw_header(c)
    draw_footer(c, f, i, k, laps, speed)
    return c.image.reduce(SCALE).tobytes()

def steady(t): # the times are those of the 100 Hz control loop; this follows the even clock of the pictures behind them
    even = t.copy()
    for n in range(1, len(t)):
        if t[n] - t[n - 1] < 0.03:
            guess = even[n - 1] + 1/59.94
            even[n] = guess + 0.1*(t[n] - guess)
    return even

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('log', 'layout', 'output'):
        parser.add_argument(name)
    parser.add_argument('--from', dest='begin', type=float, default=-1)
    parser.add_argument('--to', type=float, default=np.inf)
    parser.add_argument('--speed', type=float, default=1)
    arguments = parser.parse_args()
    arguments.truth = None
    f = vf.Flight(arguments)
    rim, face, orange = gate_model()
    f.model = [([loop @ R.T + p for loop in rim], [loop @ R.T + p for loop in face], orange) for p, R in f.gates]
    angle = np.linspace(0, 2*np.pi, 21)
    f.circle = np.stack([np.cos(angle), np.sin(angle), 0*angle], -1)
    laps = int(f.passed.max()//len(PASSAGES))
    racing = f.t[f.phase == 'race']
    begin, end = (racing[0], racing[-1]) if len(racing) else (np.inf, np.inf)
    f.race = begin, end, [f.t[np.argmax(f.passed >= len(PASSAGES)*(n + 1))] for n in range(laps)]
    if laps: # the race ends with the last lap
        f.race = begin, f.race[2][-1], f.race[2]
    laps = max(laps, 1)
    f.top_speed = max(np.ceil(np.linalg.norm(f.velocity, axis=1).max()*2)/2, 1)
    f.shown = max(-1, f.t[0]), f.t[-1]
    FLIGHT = f, laps, arguments.speed # inherited by the workers
    clock = steady(f.update_t)
    times = np.arange(max(arguments.begin, clock[0]), min(arguments.to, clock[-1]), arguments.speed/RATE)
    pictures = np.maximum(np.searchsorted(clock, times + 0.5/RATE*min(arguments.speed, 1), 'right') - 1, 0)
    if arguments.output.endswith('.png'):
        Image.frombytes('RGB', (1920, 1080), render(pictures[0])).save(arguments.output)
        raise SystemExit
    encoder = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(RATE), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', arguments.output], stdin=subprocess.PIPE)
    with get_context('fork').Pool(os.cpu_count()) as pool:
        for picture in pool.imap(render, pictures, 8):
            encoder.stdin.write(picture)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit('ffmpeg failed')

"""Resamples the course photos into the canonical camera so that evaluate_photos can run the detector and the estimator on them.
Usage: photo_frames.py directory-with-upright-photos output-directory (photos are named up_<id>_full.jpg)"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates

source, output = Path(sys.argv[1]), Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
layout = json.loads((Path(__file__).parent / 'layout.json').read_text())
WIDTH, HEIGHT, FOCAL = 320, 240, 130
rng = np.random.default_rng(0)

def analog(image):  # luma and chroma bandwidth of NTSC, noise and lower contrast
    luma = image @ [0.299, 0.587, 0.114]
    chroma = gaussian_filter1d(image - luma[..., None], 2.5, axis=1)
    luma = gaussian_filter1d(luma, 1.0, axis=1)
    noisy = (luma[..., None] + 0.7*chroma)*0.75 + 0.1 + rng.normal(0, 0.05, image.shape[:2])[..., None] + rng.normal(0, 0.02, image.shape)
    return np.clip(noisy, 0, 1)

frames, lines = [], []
for photo_id, photo in layout['photos'].items():
    image = np.asarray(Image.open(source / f'up_{photo_id}_full.jpg').convert('RGB'), dtype=float)/255
    scale = image.shape[1]/1071
    for zoom in (1.0, 1.6, 2.2):  # 1: true scale; above: as if photographed from closer
        u, v = np.meshgrid((np.arange(WIDTH) + 0.5 - WIDTH/2)/(FOCAL*zoom), (np.arange(HEIGHT) + 0.5 - HEIGHT/2)/(FOCAL*zoom))
        x, y = (535.5 + photo['focal']*u)*scale - 0.5, (714 + photo['focal']*v)*scale - 0.5
        footprint = photo['focal']*scale/(FOCAL*zoom)
        shifts = (np.arange(6) + 0.5)/6 - 0.5
        frame = np.mean([[map_coordinates(image[..., c], [y + dy*footprint, x + dx*footprint], order=1, mode='nearest') for c in range(3)] for dx in shifts for dy in shifts], axis=0).transpose(1, 2, 0)
        for name, variant in (('clean', frame), ('analog', analog(frame))):
            frames.append((variant*255).round().astype(np.uint8))
            rotation = np.array(photo['rotation']).ravel()
            lines.append(' '.join([photo_id, name, str(zoom), *(f'{value:.6f}' for value in [*photo['position'], *rotation])]))
np.stack(frames).tofile(output / 'frames.rgb')
(output / 'frames.txt').write_text('\n'.join(lines) + '\n')
print(len(frames), 'frames')

"""Trains a race policy in stages of rising speed: several seeds per stage, the best one is where the next stage starts.

python3 tools/train_race.py build-directory output-directory flight-directory [--preset robust|measured|rotor] [--from policy.tar] [--stages speed:errors[:draughts[:crash]],...] [--seeds N]

flight-directory: where hover.tar and stop.tar are, for example data/drone-racing/final/10. Without --from the first stage starts from scratch, which only works at 1.0:0.5.
Every candidate flies test_race with aircraft of its own preset. The best has the smallest lap time*(1 + 4*share of failed flights) with all model errors at 50 and 75 %: how close the real aircraft comes to the gates lies between these two.
Uses the whole GPU: not while `fly` is running.
"""
import argparse, os, re, shutil, subprocess

p = argparse.ArgumentParser()
p.add_argument("build"); p.add_argument("output"); p.add_argument("flight")
p.add_argument("--preset", default="robust"); p.add_argument("--start", "--from", dest="start")
p.add_argument("--stages", default="1.0:0.5,1.5:0.7,2.0:0.7,2.5:0.7"); p.add_argument("--seeds", type=int, default=3)
a = p.parse_args()
suffix = "" if a.preset == "robust" else "-" + a.preset
def score(directory):
    text = subprocess.run([f"{a.build}/test_race{suffix}", f"{directory}/policy.tar", "300", "3", "300000", a.preset], stdout=subprocess.PIPE, text=True).stdout
    with open(f"{directory}/test_race.txt", "w") as file:
        file.write(text)
    rows = {m[1].strip(): (float(m[2])/100, float(m[3])) for m in re.finditer(r"^(\S.*?)\s+([\d.]+) %\s+([\d.]+) s", text, re.M)}
    failed = (rows["all at 50 %"][0] + rows["all at 75 %"][0])/2
    lap = rows["all at 50 %"][1] or 99
    return lap*(1 + 4*failed), lap, *(rows[k][0] for k in ("training", "all at 50 %", "all at 75 %", "wind"))
best = a.start
for stage in a.stages.split(","):
    speed, errors, draughts, crash = (stage + ":1:1").split(":")[:4]
    running = []
    for seed in range(1, a.seeds + 1):
        directory = f"{a.output}/{speed}/{seed}"
        os.makedirs(directory, exist_ok=True)
        for name in ("hover.tar", "stop.tar"):
            shutil.copy(f"{a.flight}/{name}", directory)
        log = open(f"{directory}/log", "w")
        running.append((directory, subprocess.Popen([f"{a.build}/train_policy{suffix}", directory, str(seed)] + ([best] if best else []) + ["--speed", speed, "--errors", errors, "--draughts", draughts, "--crash", crash], stdout=log, stderr=log)))
    for directory, process in running:
        if process.wait() != 0:
            raise SystemExit(f"training failed: {directory}/log")
    results = sorted((*score(directory), directory) for directory, _ in running)
    for s, lap, training, half, most, wind, directory in results:
        print(f"{directory}: score {s:.2f}, lap {lap:.2f} s, failed {100*training:.1f} % as trained, {100*half:.1f} % and {100*most:.1f} % with all errors at 50 and 75 %, {100*wind:.1f} % in draughts", flush=True)
    best = results[0][-1] + "/policy.tar"
shutil.copy(best, f"{a.output}/policy.tar")
print("best:", best)

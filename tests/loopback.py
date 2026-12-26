"""Flies the real `fly` binary against `simulate_link` in real time.

python3 tests/loopback.py build-directory policy.tar detector.tar output-directory [room] [seed] [laps] [errors]

laps 0 hovers until the video ends; errors 0 to 1 widens the model errors as in src/stress.h
"""
import os, subprocess, sys, threading, time

build, policy, detector, output = map(os.path.abspath, sys.argv[1:5])
room, seed, laps, errors = (sys.argv[5:] + ["170", "1", "5", "0"][len(sys.argv) - 5:])[:4]
os.makedirs(output, exist_ok=True)
radio = os.path.join(output, "radio")
controller = os.path.join(output, "controller")
def hold(button):
    with open(controller, "w") as file:
        file.write(button)
hold("0")
layout = radio + "-layout.txt"
if os.path.exists(layout):
    os.remove(layout)
aircraft = subprocess.Popen([f"{build}/simulate_link", radio, room, seed, "60"] + ([errors] if float(errors) > 0 else []), stdout=subprocess.PIPE)
while not os.path.exists(layout):
    time.sleep(0.05)
time.sleep(1)
pilot = subprocess.Popen([f"{build}/fly", policy, detector, layout, radio, laps, output, "--deadman", controller], env={**os.environ, "LD_PRELOAD": f"{build}/libfake_controller.so"}, stdin=aircraft.stdout, stdout=subprocess.PIPE, text=True)
aircraft.stdout.close()
threading.Timer(12, lambda: hold("1")).start()
print(pilot.stdout.read().replace("\r", "\n").strip().splitlines()[-1])
sys.exit(pilot.wait() or aircraft.wait())

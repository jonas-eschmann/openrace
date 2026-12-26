"""Flies the real `fly` binary against `simulate_link` in real time.

python3 tests/loopback.py build-directory policy.tar detector.tar output-directory [room] [seed] [laps]
"""
import os, subprocess, sys, threading, time

build, policy, detector, output = map(os.path.abspath, sys.argv[1:5])
room, seed, laps = (sys.argv[5:] + ["170", "1", "5"][len(sys.argv) - 5:])[:3]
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
aircraft = subprocess.Popen([f"{build}/simulate_link", radio, room, seed, "60"], stdout=subprocess.PIPE)
while not os.path.exists(layout):
    time.sleep(0.05)
time.sleep(1)
pilot = subprocess.Popen([f"{build}/fly", policy, detector, layout, radio, laps, output, "--deadman", controller], env={**os.environ, "LD_PRELOAD": f"{build}/libfake_controller.so"}, stdin=aircraft.stdout, stdout=subprocess.PIPE, text=True)
aircraft.stdout.close()
threading.Timer(12, lambda: hold("1")).start()
print(pilot.stdout.read().replace("\r", "\n").strip().splitlines()[-1])
sys.exit(pilot.wait() or aircraft.wait())

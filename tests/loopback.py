"""Flies the real `fly` binary against `simulate_link` in real time.

python3 tests/loopback.py build-directory policy.tar detector.tar output-directory [room] [seed] [laps] [errors] [smoothness] [crossings] [pace] [aircraft]

laps 0 hovers until the video ends; laps "manual" makes a hop with the sticks of a simulated radio (--manual), laps "unplug" disconnects that radio in the air, "test" hops with --test-inputs; errors 0 to 1 widens the model errors as in src/stress.h; aircraft is the preset the simulated one comes from, robust, measured or rotor
"""
import os, subprocess, sys, threading, time

build, policy, detector, output = map(os.path.abspath, sys.argv[1:5])
room, seed, laps, errors, smoothness, crossings, pace, preset = (sys.argv[5:] + ["170", "1", "5", "0", "0.5", "0", "1", "robust"][len(sys.argv) - 5:])[:8]
os.makedirs(output, exist_ok=True)
radio = os.path.join(output, "radio")
controller = os.path.join(output, "controller")
def hold(button):
    with open(controller, "w") as file:
        file.write(button)
manual = laps in ("manual", "unplug", "test")
def sticks(throttle, switch, roll=0): # axes of an EdgeTX radio, 0 to 2047
    hold(" ".join(str(round(1023.5*(1 + v))) for v in (roll, 0, 2*throttle - 1, 0, 1 if switch else -1, 1 if laps == "test" else 0, 0, 0)))
sticks(0, False) if manual else hold("0")
layout = radio + "-layout.txt"
for old in (layout, os.path.join(output, "flight.csv")): # `fly` does not overwrite a recording
    if os.path.exists(old):
        os.remove(old)
aircraft = subprocess.Popen([f"{build}/simulate_link", radio, room, seed, "60", errors, preset], stdout=subprocess.PIPE)
while not os.path.exists(layout):
    time.sleep(0.05)
time.sleep(1)
pilot = subprocess.Popen([f"{build}/fly", policy, detector, layout, radio, "0" if manual else laps, output, "--manual" if manual else "--deadman", controller, "--smoothness", smoothness, "--crossings", "0" if manual else crossings, "--pace", pace] + (["--test-inputs", "5"] if laps == "test" else []), env={**os.environ, "LD_PRELOAD": f"{build}/libfake_controller.so"}, stdin=aircraft.stdout, stdout=subprocess.PIPE, text=True)
aircraft.stdout.close()
def fly_by_hand():
    for seconds, action in ((12, lambda: sticks(0.55, True)), # has to be refused: throttle up
                            (1, lambda: sticks(0, True)), # still refused, the switch was not off in between
                            (1, lambda: sticks(0, False)), (0.5, lambda: sticks(0, True)), (2, lambda: sticks(0.55, True)), (0.5, lambda: sticks(0.33, True, 0.1)),
                            (0.3, lambda: hold("x") if laps == "unplug" else sticks(0, False))):
        time.sleep(seconds)
        action()
threading.Thread(target=fly_by_hand, daemon=True).start() if manual else threading.Timer(12, lambda: hold("1")).start()
print(pilot.stdout.read().replace("\r", "\n").strip().splitlines()[-1])
sys.exit(pilot.wait() or aircraft.wait())

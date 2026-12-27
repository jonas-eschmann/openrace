# OpenRace

Analog video in, stick commands out, both on the ground station. Nothing on the aircraft changes except the Betaflight settings below.

```
T4U v3 + kepyur --raw frames--> lens correction -> CNN: 32 marks on the gates -> Kalman filter -> MLP policy -> CRSF over USB -> ELRS -> Betaflight (acro)
                                                                                 ^                    |
                                                                                 +--- sent commands --+
```

The video link carries no IMU data, so the filter predicts with the commands that were sent and corrects with the marks. It runs 40 ms in the past, where the newest frame was exposed, and replays the commands since then. The policies never see an image. One takes off and hovers, another one races; a third one stops after the last lap, and a model-based controller lands.

| Part | File |
|---|---|
| Course, route, flyable volume | `src/course.h` |
| Model of the aircraft and its randomisation, by preset | `src/presets.h`, `src/vehicle.h` |
| Reward, speed limit, disturbances, detector error model | `src/environment.h` |
| Mark association and filter | `src/estimator.h` |
| Detector and its rendered training data | `src/detector*.h`, `src/scene.h`, `src/rooms.h`, `src/train_detector.cu` |
| Policy training (PPO), the same program for race and hover | `src/training_config.h`, `src/train_policy.cu` |
| Model errors the hover policy is trained and tested with | `src/stress.h` |
| Search for the position after the filter used wrong marks | `src/relocate.h` |
| Take-off, race, landing, abort rules | `src/pilot.h` |
| Everything to be measured on the real link | `src/airframe.h` |
| Flight program | `src/fly.cu` |
| Reading an EdgeTX radio for manual flights | `src/sticks.h` |
| Video receiver and its bring-up tool | `src/video.*`, `src/receive_video.cpp` |
| Video or live view of what the estimator saw and believed | `visualize_flight.py` |
| Presentation video: onboard picture with marks and gate model next to a 3D view | `visualize_race.py` |

## Train

RLtools is pinned as a submodule: `git submodule update --init external/rl-tools` fetches it. To build against a checkout under development, configure with `-DRL_TOOLS_ROOT=/vm/git/rl-tools`. The Python scripts need numpy, scipy and Pillow, and `visualize_flight.py` also ffmpeg.

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cmake -S . -B /vm/data/drone-racing/build -DCMAKE_BUILD_TYPE=Release
make -C /vm/data/drone-racing/build -j5 train_detector train_policy train_hover fly simulate_link test_simulator test_flight test_hover evaluate_rendered evaluate_photos
export CONTA_SEARCH_PATH=/data/conta-shards/procthor
./train.sh /vm/data/drone-racing/build /vm/data/drone-racing/final/1 1
```

This takes 9 minutes on one RTX 5060 Ti, plus the hover policy (2.5 minutes on an RTX 5090). `fly` expects `hover.tar` next to `policy.tar`. The detector only depends on the look of the gates and the camera; the policy only on course, aircraft and error model. A change of one does not require retraining the other.

### Training on Apple silicon

Use CMake 3.24 or newer and an Apple Clang with `__bf16` support. The macOS build selects HyperLux Metal for rendering and MPSGraph for detector and PPO forward and backward passes. Rollout inference uses Accelerate. The CPU runs the parallel flight simulator, image augmentation, losses and Adam updates. The detector uses float32 arithmetic with bfloat16 checkpoint weights. The training commands and tar formats are shared with CUDA. The default build includes the flight program and USB video receiver, so install pkg-config and libusb-1.0 and initialize the BirriaSDR and kepyur submodules before configuring.

```bash
cmake -S . -B build-mac -DCMAKE_BUILD_TYPE=Release
cmake --build build-mac -j 8
ctest --test-dir build-mac --output-on-failure
export CONTA_SEARCH_PATH=/path/to/conta-shards/procthor
./train.sh build-mac runs/1 1
```

Only the detector needs ProcTHOR. Run `build-mac/train_policy runs/1 1 --speed 1 --errors 0.5` to train just the race policy. The build also includes `train_hover`, `train_stop` and `train_policy-measured`.

For a short end-to-end check, configure a separate build with `-DOPENRACE_SMOKE=ON` and set `OPENRACE_SCENE` to the path of one local ProcTHOR GLB before running `train.sh`. This runs three updates at the normal batch sizes, shortens evaluation, and uses the same scene for training and validation. Keep these test checkpoints separate from trained models.

### Flight program on Apple silicon

The detector runs on Metal. The following check uses the MT7921AU receiver at 5800 MHz and disables radio output with `-`.

```bash
cmake -S . -B build-mac -DCMAKE_BUILD_TYPE=Release
cmake --build build-mac -j 8 --target fly fly-measured receive_video test_video
./build-mac/test_video
./build-mac/fly runs/1/policy.tar runs/1/detector.tar survey/layout.txt - 0 runs/look --video 5800
```

Omit `--video 5800` to pipe raw 720×484 RGBX frames on stdin. Check timing and tracking in receive-only mode before using a transmitter. For serial output the radio argument is the transmitter's `/dev/cu.*` path. Autonomous flight requires a GameController-compatible extended gamepad with a right shoulder button. Use `--deadman auto` with one controller or specify its vendor name. For manual input use `--manual auto` with one EdgeTX or OpenTX USB joystick or specify its product name. Check channel order, arming, release and disconnect behavior with props removed as part of bring-up. The macOS hardware paths still need physical verification.

### Real pictures for the detector

`train.sh` trains the detector on rendered pictures only. That is enough to recognise the gates from a distance, but in our room it missed about half of the marks closer than 40 cm and took furniture for marks. 1100 real frames made the first crossings possible, 3300 are what the later detectors were trained with.

1. **Record.** Survey the gates and calibrate the camera first (Bring-up, steps 3 and 4): the labels are only as good as these. Then carry the aircraft around and through the box by hand for a minute or two, near and far, tilted, from both sides of every gate, with the lighting you fly in. `onboard.rgb` holds the pictures, 320 x 240 RGB without a header:
   ```bash
   $B/build/fly $F/policy.tar $F/detector.tar survey/layout.txt - 0 $B/scan/1 --video 5800
   ```
   Later add flights: only they have the motion blur of racing. Keep a few flights out of the training to test with.
2. **Find the camera poses.** For the recording by hand, take about every fifth picture, reconstruct them with COLMAP, and align the result with the surveyed gates. For flights, the estimate in `updates.csv` will do (`frame` is the picture it belongs to, -1 if it was not recorded); leave out pictures where few marks were matched or the estimate jumps.
3. **Label.** Nobody has to click on marks: `project_marks` in `src/detector_kernels.h` computes from a pose and the layout where the 32 marks are in the picture and which are visible. Draw some of them over the pictures; they should sit on the gates within a few pixels. Write one `RealFrame` (same file) after the other into a binary file: the pixels as RGBA, then the marks. There is no script for steps 2 and 3 in this repository yet.
4. **Train** on both kinds of pictures, starting from the rendered-only detector:
   ```bash
   $B/build/train_detector $F/real 1 $F/detector.tar pictures.bin
   ```
   On flights it had not seen, this raised the share of marks found from 70-80 % to 89-92 %, and lowered the false ones from about one per picture to 0.1.

## Check without hardware

```bash
B=/vm/data/drone-racing; F=$B/final/1
$B/build/test_simulator
$B/build/test_flight $F/policy.tar 160                                  # take-off, 5 laps, landing against simulated detections
$B/build/test_hover $F/hover.tar 3000                                   # take-off and 12 s of hover with one kind of model error at a time and with all of them; - instead of hover.tar: the position controller
$B/build/evaluate_rendered $F/policy.tar $F/detector.tar $B/rendered 1  # 64 aircraft with rendered video in unseen rooms
$B/build/evaluate_photos $F/detector.tar $B/photos                      # the photos of the real course
python3 tests/loopback.py $B/build $F/policy.tar $F/detector.tar $B/loopback/demo 171 1   # the real `fly` in real time against simulated video and radio
python3 tests/loopback.py $B/build $F/policy.tar $F/detector.tar $B/loopback/hover 171 1 0 0.75   # one minute of hover with wide model errors
python3 tests/loopback.py $B/build $F/policy.tar $F/detector.tar $B/loopback/manual 171 1 manual      # a hop with a simulated radio, unplug instead of manual: disconnected in the air
```

`fly` logs every filter update (`updates.csv`) and which mark each detection was used as (`marks.csv`). `visualize_flight.py` turns a log into a video with the marks, their tracks, the gates drawn at the estimated pose and a map. Real flights have no `--truth`; the error plots then show the filter's own uncertainty.

`--live` shows the same in a window while `fly` runs, by reading the log directory `fly` writes. Start it before or after `fly`; Q closes it and does not affect `fly`:

```bash
uv run --no-project --with numpy --with pillow --with pygame python visualize_flight.py $B/look/1 survey/layout.txt --live
```

```bash
L=$B/loopback/demo
python visualize_flight.py $L $L/radio-layout.txt $L/estimator.mp4 --truth $L/radio-truth.csv   # also --from, --to, --speed 0.25
```

`visualize_race.py` makes a cleaner video of the same log to show to others: the picture with the marks and the gates at the estimated pose, and the box, the aircraft and its trajectory in 3D at the moment of that picture:

```bash
python visualize_race.py data/drone-racing/final/10/race/r1-4 survey/layout.txt race.mp4   # also --from, --to, --speed 0.25
```

## Video through an MT7921AU WiFi adapter

`receive_video` replaces the T4U v3 and `kp_live`: BirriaSDR (`external/BirriaSDR`) turns the adapter into a radio receiver, the decoder of kepyur (`external/kepyur`, GPL-2.0) makes pictures of its samples. Received the Hummingbird at 5800 MHz (F4) from close by with 60 pictures per second and no lost samples; not tested in flight. The adapter must never have been claimed by the kernel driver since it was plugged in, because the driver's firmware stays loaded:

```bash
echo "blacklist mt7921u" | sudo tee /etc/modprobe.d/blacklist-mt7921u.conf
sudo cp external/BirriaSDR/tools/99-birriasdr.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules
sudo modprobe -r mt7921u   # then unplug the adapter and plug it into a USB 3 port
```

```bash
$B/build/test_video                                     # without the adapter
$B/build/receive_video scan                             # carriers between 5645 and 5945 MHz
$B/build/receive_video 5800 --gain 5 7                  # reception once per second; lower the gain if samples clip. Use the frequency of the scan: 6 MHz off already ruins the picture
$B/build/receive_video 5800 --frames | ffplay -f rawvideo -pixel_format rgb0 -video_size 720x484 -framerate 60 -fflags nobuffer -i -
$B/build/fly $F/policy.tar $F/detector.tar survey/layout.txt - 0 $B/look/1 --video 5800   # look only; without --video it reads frames from stdin
```

## Bring-up

Do these in order, each before the first powered flight that depends on it. The values in the code marked ASSUMED are placeholders until then.

1. **Betaflight.** Acro mode, arm switch on AUX1, and rates that match `src/airframe.h`:
   ```
   set rates_type = ACTUAL
   set roll_rc_rate = 20
   set pitch_rc_rate = 20
   set yaw_rc_rate = 20
   set roll_srate = 100
   set pitch_srate = 100
   set yaw_srate = 100
   set roll_expo = 54
   set pitch_expo = 54
   set yaw_expo = 54
   set thr_mid = 50
   set thr_expo = 0
   set deadband = 0
   set yaw_deadband = 0
   set f_roll = 0
   set f_pitch = 0
   set f_yaw = 0
   set throttle_boost = 0
   save
   ```
   Props off: check in the Receiver tab that `fly` moves the channels in the right direction (roll right, nose down and yaw right are above 1500) and that stopping `fly` disarms.
2. **Radio.** `CRSF_BAUD` and the channel order in `src/airframe.h` fit a RadioMaster Ranger Nano set up as in [jonas-eschmann/elrs](https://github.com/jonas-eschmann/elrs). Set the receiver's failsafe to drop.
3. **Survey.** Clear the floor within 1.2 m in x and 0.9 m in y of the box. Photograph the assembled box and run `survey/photo_survey.py`, then write one line per gate to `survey/layout.txt`. A box within 3 cm and 4 degrees of the present one needs no retraining. The scale assumes gates 58 cm wide: measure one.
4. **Camera.** Set the camera to about 25 degrees. Measure the lens with a checkerboard, then the tilt with the aircraft standing flat and still on one or two measured spots, a few seconds on each:
   ```bash
   PY="uv run --no-project --with numpy --with scipy --with opencv-python python"
   $PY survey/calibrate_lens.py --board checkerboard.pdf   # show it full screen on a laptop
   $PY survey/calibrate_lens.py $B/calibration/lens 5800   # hold the aircraft in front of it; prints the lens for src/airframe.h, then rebuild fly
   $B/build/fly $F/policy.tar $F/detector.tar survey/layout.txt - 0 $B/calibration/1 --video 5800
   $PY survey/calibrate_camera.py survey/layout.txt placements.txt --lens-known
   ```
   `-` means that nothing is transmitted. Copy the tilt to `src/camera.h`. Retrain the policies if it changes by more than 2 degrees, and the detector if it is more than 5 degrees from the 25 it was trained with.
5. **Video delay.** Only the time from a command to the picture that shows its effect matters, the sum of `COMMAND_DELAY` and `VIDEO_DELAY`. Step 6 measures it.
6. **Aircraft.** Fly by hand (step 7) and fit thrust, motor lag, drag, the rate-loop response (`rate_p`, `rate_d`) in `src/presets.h` and the delay to commands and marks of the recording; none of them is published. Then retrain the policies. The present values come from three flights by hand and 2 minutes of hover: a turn is visible 30 to 45 ms after its command, the thrust follows the throttle with a lag of 40 ms upwards and 60 ms downwards, hovering takes 32 to 33 % throttle, and around it the thrust changes by 35 m/s^2 per unit of throttle. The filter needs these values as much as the policy: with 27 m/s^2 and a lag of 17 ms it made the hover bounce by 5 cm at 1.8 Hz, with a delay in place of the slow motors by 2 cm at 4 Hz. The simulator reproduces both.
7. **By hand.** An EdgeTX radio in USB joystick mode flies the aircraft through `fly`, which records video, commands and the estimate; the policies do nothing. Every flight gets a folder of its own: if the given one holds a flight, a number is added. Turn off the internal and external RF of the radio model: two transmitters must not compete for the receiver. Channels 1 to 4 are roll, pitch, throttle and yaw, the arm switch is channel 5 (`--arm-axis` picks another axis, counted from 0):
   ```bash
   $B/build/fly $F/policy.tar $F/detector.tar survey/layout.txt /dev/ttyUSB0 0 $B/manual/1 --video 5800 --manual auto
   ```
   Start on the marked spot and wait for the position and the radio link (about 6 s); moving the switch then starts the motors, moving it back stops them and ends `fly`. It only starts at zero throttle, at once or not at all. Unplugging the radio, leaving its joystick mode and Ctrl+C also stop the motors; losing the video or the position does not. `--test-inputs 5` adds small quick inputs while the switch on axis 5 (channel 6) is up, to measure the response of the aircraft. `--start 0.95,0,180` starts on the opposite side of the box, facing it. `NO RADIO LINK` that stays: the module has gone into its WiFi mode, plug it in again and start `fly` right away. Acro only, with the default rates of Betaflight (70 deg/s around the centre, 670 at most) and 60 % throttle at full stick, both in `src/sticks.h`; the rates set on the aircraft stay as they are. Stay between 25 and 50 cm: higher up few marks are in view, and touching the floor confuses the filter.
8. **Hover.** Run `fly` with `laps` = 0: it takes off from the floor at (-0.95, 0), facing the box, and hovers until the button is released, then drops. Compare `flight.csv` with a tape measure.
   Then **through the box, slowly**: `--crossings 1` flies in forwards from the door side, turns around over the middle and leaves backwards towards the desk, where it hovers until the button is released; 2 comes back (`COURSE::shuttle`, 16 s per crossing). The camera always looks at the box: flown straight through, it sees no mark from the far gate on. `--pace 2` flies it twice as fast; in simulation that fails as rarely as 1, 2.5 begins to lose clearance. The hover policy does it, following a moving reference; outside, the reference waits when the aircraft is more than 10 cm away from it.
9. **Race.** One lap, then more. It flies only while the right shoulder button of a game controller is held, and releasing it cuts the motors at once, also in the air. `fly` does not start without a controller. **Ctrl+C also cuts the motors.** They are also cut when the position is uncertain by more than 0.3 m, no gate has been recognised for 0.6 s, the aircraft leaves the flyable volume or the video ends.

After the first flights, replace the detector error model in `src/environment.h` (misses, outliers, dropouts per second and their length) by what `marks.csv` and `flight.csv` show.

## Going faster

### Presets

`src/presets.h` holds what we believe about the aircraft: the model that filter and simulator share, and how far the real one may be from it while a policy trains. A preset lists only what it changes in the one before, and which flights justify it. A new one is added for a major step, not for every fit.

| Step | Commit | What changed |
|---|---|---|
| Guess | `8aa70e7` | Constants of similar aircraft, nothing flown |
| First flights by hand | `236c5a9` | Thrust, lag and rate loop fitted; hovers, but bounces |
| Hovers fitted | `565fc12` | Thrust against throttle and slow motors; hover is smooth |
| `Robust` | | The same model with wide ranges, everything up to `final/10`. Hover and stop policies stay here, and new tasks start here |
| `Measured` | | Drag 1.35 instead of 0.9, command to picture 22 instead of 30 ms, narrower drag, thrust, lag, rate and delay; 18 race flights |

- A policy file carries the name of its preset. `fly`, `test_race` and `test_flight` read it and continue as `fly-measured` and so on, because the filter needs the same model. Files without a name are `robust`.
- `test_race POLICY FLIGHTS LAPS SEED measured` and the last argument of `tests/loopback.py` choose the preset of the simulated aircraft, whatever that of the policy. `measured` tells how a policy does on this aircraft, `robust` (the default) what it costs if the measurement is wrong or the aircraft has changed. Then go back to a `robust` policy and fit again.
- Draughts, detector faults, gate positions and camera angle depend on the day or the room. They are not part of a preset and are not tightened.

`tools/fit_aircraft.py survey/layout.txt FLIGHTS...` fits the model to recorded races. It predicts half a second at a time from the recorded commands and compares with the marks in the pictures, without the filter. On simulated flights it finds the drag 0.09 too high (within 0.06) and the delay 4 ms too short (within 5 ms) when only drag, delay and tilt are free. With all ten parameters free it cannot tell delay, lag and rate gains apart; on flights that were not fitted, drag, delay and tilt bring most of the improvement (mark error 1.335 to 1.154, all ten: 1.121).

### Training

`tools/train_race.py BUILD OUTPUT final/10 --preset measured --from POLICY --stages 2.5:0.7,3.0:0.7` raises the speed in stages, trains three seeds each and continues from the one that does best in `test_race` with aircraft of its preset. Single runs are erratic: with the same settings one seed can collapse while another improves. By hand: `train_policy OUTPUT SEED PREVIOUS/policy.tar --speed 2.5 --errors 0.7`, 3 minutes alone on the GPU. The limit is soft: with 1.0 the policy flies 1.3 m/s on average. Training includes the model errors and draughts of `src/stress.h` up to the level `--errors`. From scratch that only worked at 1.0 m/s with 0.5; at 1.5 and 2.2 m/s the policy learned to hang back instead of racing. `final/8` was then continued with 0.9. Failures of `test_race POLICY 200 1` (take-off, one lap, landing):

| Policy | Lap | Training randomisation | All errors at 50 % | Full draught |
|---|---|---|---|---|
| `final/7`, 2.2 m/s, trained before the aircraft was identified | 5.4 s | 34 % | 62 % | 84.5 % |
| `final/8`, 1.0 m/s | 5.3 s | 0 % | 2 % | 9.5 % |
| 1.5 m/s with the position controller after the finish | 4.5 s | 6.5 % | 20.5 % | 21.5 % |
| `final/9`, 1.5 m/s with the stop policy | 4.5 s | 0 % | 0.5 % | 6 % |
| `final/10`, 2.5 m/s, 300 flights | 4.1 s | 0.7 % | 3.7 % | 6.7 % |
| 3.0 m/s (`analysis/race/policy_3.0.tar`), 300 flights | 3.4 s | 2 % | 8 % | 14.3 % |

With 300 other flights, `final/8` fails in 0.7, 5 and 12.3 %. At 1.5 m/s the position controller brakes too hard after the finish, reverses and pitches the nose up, so that the camera sees only the ceiling. `stop.tar`, if it lies next to `policy.tar`, replaces it: the hover network trained from the states in which the race ends (`train_stop OUTPUT SEED HOVER.tar`, `StopTask`), until the hover policy takes over below 0.35 m/s. With 300 other flights of three laps, `final/9` fails in 0.7, 3 and 17.3 %.

On rendered video in real time (`tests/loopback.py`, errors 0 to 0.75), 14 of 15 simulated aircraft landed; the other one (seed 6: drag 0.46 instead of 0.9, slow motors) flies up to 2.5 m/s and hits a gate in 7 of 9 tries. The real aircraft is not like it: it flew `final/8` in 5.2 to 5.3 s per lap (4 laps, never closer than 12 cm to the fabric by its own estimate), as the nominal model does, and that one in 4.8 s. `final/9` flew three real laps in 4.3 s each, never closer than 14 cm, and landed within 3 cm of the start; the filter's corrections along the flight direction say that the real drag is slightly higher than the model's, not lower.

`final/10` continues from `final/9` for 1000 iterations and keeps its `stop.tar`: one trained from wider, independently drawn finish states was worse. In flights of three laps it is as reliable as `final/9` with the training randomisation (0.3 % each) and with all errors at 50 % somewhat less (4 against 1 %); 15 of 16 simulated aircraft land on rendered video, seed 6 again hits a gate. Continuing further at 3.0 m/s gave laps of 3.1 s, but 13 % failures, or fell back to 4.1 s.

`final/11` is the first `measured` policy: from `final/10` with `--stages 2.5:1.0,3.0:1.0`. With the ranges of the aircraft narrower, training can afford draughts and detector faults at full level; with 0.7 all of the gain went into speed and draughts failed four times as often. 400 flights of three laps that were not used to choose it:

| Policy | Aircraft | Lap | As sampled | All errors at 50 % | at 75 % | Full draught |
|---|---|---|---|---|---|---|
| `final/10` | measured | 3.81 s | 0 % | 1.8 % | 11.8 % | 4.8 % |
| `final/11` | measured | 3.36 s | 0.2 % | 1.8 % | 10 % | 6 % |
| `final/11` | robust (200 flights) | 3.45 s | 6.5 % | 44 % | 72.5 % | 52 % |
| 3.5 m/s (`analysis/race/policy_measured_3.5.tar`), 300 flights, chosen on them | measured | 3.03 s | 0.3 % | 3.7 % | 16.3 % | 14 % |

The real aircraft flew `final/10` for 41 laps without a crash, 3.7 to 3.8 s per lap where `measured` predicts 3.8. Its closest pass within three laps was 8 to 12 cm; the simulation has a median of 11.9 cm with all errors at 50 % and 9.5 cm at 75 %, which is why `train_race.py` judges by these two rows. In three of these flights the filter lost up to 5 cm in the box and recovered (`uncertainty` jumps to 19 cm); replayed with the `measured` model, one of the three remains.

`final/12` has the policies of `final/11` and a new detector. In ten laps with `final/11`, marks matched to the wrong gate pulled the estimate up to 18 cm away for 0.2 s while it claimed 1.8 cm, and a flight in a dim room lost its position after 0.4 laps.

- Matching: `reconsider` in `src/relocate.h` tries positions around the estimate on the whole frame when it explains a frame badly. With the recorded races, pushed off by 12 cm and 0.7 m/s once per second, the estimate is still wrong after 0.2 s in 9 % of the cases instead of 72 %. In `test_race` (1200 flights of three laps, `measured`) failures with detector faults go from 4.2 to 2.6 %, with all errors at 50 % from 2.3 to 1.7 %. It only runs in the flight program, not in training.
- Detector: trained further from `final/11/detector.tar` with dim, tinted pictures and dashes, and 2194 race pictures labelled by the estimate (`analysis/real_race.bin`, seed 2). On flights that were left out it finds 91 % of the marks instead of 84 % in good light and 89 % instead of 76 % in dimmer light, with 0.1 false ones per picture instead of 0.5. In the darkest flight it finds 72 % instead of 46 %, from 9 pictures only. In rendered rooms it misses about 9 % instead of 15 %.

The black dashes in some recordings are samples blanked by the adapter. The register in `src/packet_detector.c` keeps its value and halves them, but does not stop them.

`final/13` and `final/14` are trained at a speed limit of 3.5 m/s, `final/13` with draughts at full level (`--stages 2.5:1.0,3.0:1.0,3.5:1.0`), `final/14` from `final/12` with half of that (`--stages 3.5:1.0:0.5`, seed 3). Laps of the real aircraft repeat within 0.8 to 1.5 cm, which the simulation shows with draughts at 25 to 35 %. 1000 flights of three laps with `measured` aircraft, draughts at 35 % and all other errors at:

| Policy | Lap | Mean, top | 50 % | 75 % |
|---|---|---|---|---|
| `final/12` | 3.38 s | 2.6, 3.8 m/s | 1.5 % | 3.5 % |
| `final/13` | 3.02 s | 2.8, 4.2 m/s | 1.4 % | 4.5 % |
| `final/14` | 2.78 s | 3.0, 4.3 m/s | 1.9 % | 7.7 % |

Both have a new `stop.tar`. With the old one most failures at 3.5 m/s were in the stop: it sank to the floor while it braked. Three things were needed together: the whole range of throttle and turn rates instead of the share the hover has, a crash that costs more than a hard stop, and episodes that begin with states recorded at the finish: `test_race POLICY 300 1 SEED measured FINISHES`, then `train_stop OUTPUT SEED HOVER.tar --errors 0.6 --finishes FINISHES`. Crashes in the stop went from 24 in 600 flights to 2 in 1000. Stop policies up to `final/12` still fly with the limits of the hover; the file says which kind it is.

The landing cut the motors when its reference had reached the floor, in 6 to 7 % of these simulated flights with the aircraft still more than 12 cm up. The reference now waits for the aircraft (0 to 0.4 %), and `test_race` no longer counts that as landed; the tables up to here do.

Going on from `final/14` gave 2.7 s, but 3 to 7 % failures at 50 %; at 4.0 m/s 2.5 s and 5 %, half of them still in the stop.

Earlier results, with an aircraft model that has since been replaced and without model errors:

| `SPEED_LIMIT`, `CRASH`, `SENSING_SEVERITY` | Mean speed | Median lap | Crashed within 20 s on rendered video |
|---|---|---|---|
| 2.2, 20, 2.4 | 2.1 m/s | 3.8 s | 5 of 128 |
| 4.0, 10, 1.6 | 3.2 m/s | 2.5 s | 13 of 64 |

What limits speed on the real aircraft is how well the constants of bring-up step 6 are known.

## Which use constrains which decision

| Decision | Constrained by | Not constrained by |
|---|---|---|
| Marks + filter instead of an end-to-end network | Real flight (no IMU downlink, gaps in the video), survey changes without retraining | Training in simulation, which would also work with a pose network |
| One filter implementation for GPU training, tests and flight | Policy training needs it inside the simulator so that the policy learns to keep gates in view | Photo evaluation, which only uses the update step |
| 100 Hz loop with frames aged to exactly 40 ms | Real flight and loopback test (asynchronous video) | Batch evaluation, where frames already arrive on ticks |
| Canonical 320x240 pinhole image | Real flight (lens is unknown until calibrated), photo evaluation (phone camera) | Rendered training, which could render the fisheye directly |
| Layout read from a file, everything else compiled in | Real flight (the box moves whenever it is re-assembled) | Training, which randomises around the nominal layout |
| Separate take-off and hover policy, landing controller | Real flight with an unidentified aircraft, `test_hover`, loopback | Race training, which starts from hover or mid-lap |

## Known weaknesses

Without `stop.tar`, the stop after the last lap is the least reliable part: about one simulated flight in ten touches something or loses its position there. A slow rate loop is the most dangerous modelling error for the race: at 60 % of the assumed gain most simulated flights crash.

The hover policy has a dial, `fly --smoothness` from 0 (holds the position tightly) to 1 (calm), 0.5 by default. It is an input of the network; in training every episode draws it, and it sets the price of shaking (acceleration and body rates) against position error. Turning it up is only worth something in still air. Simulation, 800 to 1500 flights per number, position error and acceleration (both rms) with the training randomisation, then failures with all errors of `src/stress.h` at three quarters of their width:

| Hover policy | Error | Shaking | Error in a draught | Failures at 75 % |
|---|---|---|---|---|
| without the dial (`final/4`) | 2.5 cm | 0.84 m/s^2 | 9.8 cm | 1.5 % |
| smoothness 0 | 3.0 cm | 0.43 m/s^2 | 12 cm | 1.4 % |
| 0.5 | 2.8 cm | 0.35 m/s^2 | 15 cm | 2.5 % |
| 0.75 | 3.3 cm | 0.27 m/s^2 | 18 cm | 3.1 % |
| 1 | 3.8 cm | 0.23 m/s^2 | 23 cm | 9.9 % |

Most of the error is the error of the estimate (2.7 cm). Trained from scratch with these prices, the policy often does not take off, so it starts from one that can already hover: `train_hover OUTPUT SEED data/drone-racing/final/5/hover-start.tar`. That one was trained from scratch with the fixed price 0.05; `final/5` then took 1500 iterations. Slow crossings (`test_hover POLICY 1000 24 SEED 0.25 1`, `final/7`): 0.3 % fail with the training randomisation in still air, 2.4 % with the full survey error, 1.2 % with twice the detector errors, 31 % in a full draught; with all errors together, draught included, 3 % at half of their width and 23 % at three quarters.

The first two real crossings ended in the middle of the box. Closer than 40 cm the detector, trained only on rendered pictures, missed about half of the marks, and 5 to 15 false marks per frame (monitor, furniture, people) made the filter take itself for lost. The estimate was wrong there by 7 to 12 cm and 8 to 10 degrees. `final/7` corrects this with a hand-held recording of the room: COLMAP places 1137 of its pictures and of the two flights, the gates are fitted to that (`survey/layout.txt`: 2 to 3 degrees and up to 1.4 cm from the photo survey), and the detector is trained further with 12 of 32 pictures per batch from this set (`train_detector OUTPUT SEED final/6/detector.tar PICTURES`, 90 s). On pictures that were left out, a detector trained the same way finds 71 to 100 % of the marks closer than 42 cm, with 0.4 false ones per picture. `detect_recording` runs a detector over a recording; with it the filter is within 1.2 cm and 1.4 degrees (rms) in the box in the second crossing, which that detector had not seen, and within 2.0 cm and 2.8 degrees in the hand-held turns, given the turn rate. Filming is in one room and one light: after moving the box or changing the light, film it again. The scripts and the labelled pictures are in `data/drone-racing/analysis`, which is not in git.

The half turn between the gates is the weak point: only 5 to 7 marks are visible there, 25 cm away, where a gate that is 1 cm off its surveyed place moves them by 5 pixels (`LAYOUT_STD`). Turning more slowly makes it worse. `final/6/hover.tar` was trained from `final/5` for 1500 iterations with the path in half of the episodes, before `LAYOUT_STD` existed; training again with it did not help. With the previous model and hover policy, with text over the lower part of the picture and half of the marks missing, as in the first real flights, the hover policy fails in 4 % (training randomisation) and 12 % (half width) of 600 flights: turn off the on-screen display.


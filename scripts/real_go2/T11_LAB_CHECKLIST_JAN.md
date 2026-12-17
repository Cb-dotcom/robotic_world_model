# Go2 lab checklist · next visit (not before 8 January 2027) · DRAFT

**Goal.** Three checks that the 11 Dec bags cannot settle:
1. **Clocks on one time base.** Log the Jetson's time sync. Record short clock-reference bags that tie the Unitree header clock and the Jetson clock to the `/lowstate` tick (§2).
2. **Point-LIO lag versus foot slip.** Camera tap sync plus slow start/stop walks filmed side-on at ≥ 120 fps over floor marks (§3, §3b). Each figure of the T11b report is then re-scored against the video (§7).
3. **Fresh displacement set.** One straight tape pull from the start mark to the end mark, both marks plumbed under the lidar, read by a second person (§4).

Base procedure: `t11_lab_2026-12-10.md` (slot, safety, 80 °C limit, Wi-Fi check, Point-LIO launch, recorder and on-site bag checks). Changes since: record to `/dev/shm` as on 11 Dec, which removed the recorder gaps. Analysis tools: branch `t11b-velocity`, `scripts/real_go2/t11_base_velocity.py`.

**Why (11 Dec bags, T11b).**
- `/sportmodestate` velocity rises 80–380 ms and falls 220–340 ms before Point-LIO's base velocity on all five measured walks.
- Point-LIO rotation is about 55 ms behind the `/lowstate` gyro. Its translation onset is later still, and it overshoots (about 0.45 m/s at a 0.30 m/s command).
- Stance-leg kinematics from `/lowstate` (independent of both) starts and stops with Unitree, within ±40 ms. So either Point-LIO lags motion onset and stop by about 0.1–0.4 s, or the stance feet slip then. The bags cannot tell these apart.
- On 11 Dec the counting walks were read at a floor mark under the lidar (decisions-log 11 Dec 13:48); only w030_1, w030_2 and w045_1 used the front-left foot. Keep the lidar point, but make the mark a plumbed cross and the reading one straight pull read by a second person: v030_2's 5.7 % miss is probably a measuring error.
- The Unitree header clock (`/sportmodestate`, `/utlidar/robot_odom` and lidar stamps) wanders by about 250 ms against the tick over the session. It slews smoothly, up to ±40 ms/min, with no step inside any bag; the gaps between bags hide what happens there. The tick never resets. The Jetson receive clock stays within about ±1 ms/min of the tick. What steers the robot clock is unknown: the bags hold no time-sync logs.

## 1. Before leaving

- [ ] Everything in §1 of the 10 Dec list: slot, roles, charger, remote, laptop tools at the branch tip, and a fresh session folder `t11_0108` (or the visit's date).
- [ ] **Second person** confirmed. They hold the tape zero and read the end, and they film.
- [ ] Bring a **plumb bob** (or a cross-line laser) and a small marked target to stick on top of the lidar dome.
- [ ] Bring masking tape for floor crosses, a fine marker, a 5 m+ steel tape, and a hard **tap stick** (wooden spoon or rubber mallet).
- [ ] Phone with **≥120 fps** video (240 fps if possible) and free storage. A tripod or a chair to hold it still.
- [ ] Bright **body-centre marker**: tape on the robot's side plate over the base origin, plus a second one under the lidar.

## 2. Clock synchronization (read-only on the robot and the Jetson)

Nothing here changes a clock or a time-sync setting. The commands only print state. Do not restart chrony or timesyncd, and do not set the time, during the session.

**a. Once, in the Jetson recorder terminal, before the first bag.** `S` is this session's recording folder: `/dev/shm/...` as on 11 Dec, copied out at the end.

```bash
S=/dev/shm/t11_0108          # this session's recording folder
mkdir -p "$S"
date '+%Y-%m-%d %H:%M:%S' > "$S/session_start.txt"   # for the journal dump at the end
ts() {  # ts <label>: Jetson time-sync state, read-only
  f="$S/timesync_$1.txt"
  {
    echo "JETSON_EPOCH $(date +%s.%N)"; echo "LABEL $1"
    timedatectl status
    timedatectl show-timesync --all 2>/dev/null
    systemctl is-active chrony chronyd systemd-timesyncd ntp 2>/dev/null
    chronyc -n tracking 2>/dev/null; chronyc -n sources -v 2>/dev/null; chronyc -n sourcestats 2>/dev/null
    ss -uan 2>/dev/null | grep -E ':(123|323) '    # is the Jetson serving or querying NTP?
    [ -f pointlio.pid ] && ps -o lstart=,args= -p "$(cat pointlio.pid)"   # Point-LIO start shifts its stamp offset
    echo "JETSON_EPOCH_END $(date +%s.%N)"
  } > "$f" 2>&1
  echo "wrote $f"
}
ts start
```

**b. Clock-reference bags.** A 20 s bag with the robot standing (or lying) and no motion. Use the recorder block of the 10 Dec list with this `RUN` and topic list:

```bash
RUN=clk_01   # clk_02, clk_03 ... ; same start/stop blocks as the 10 Dec list
ros2 bag record -o "$RUN" /lowstate /sportmodestate /utlidar/robot_odom /state_estimation_at_scan
```

Each one pairs header stamps with the tick (`/sportmodestate`) and the Jetson clock with the tick (`/lowstate` receive time). Every walk bag does the same. The clk bags cover the gaps.

- [ ] `ts clk_01`, then bag `clk_01`, right after Point-LIO is up and before the smoke bag.
- [ ] Again (`ts clk_NN` + bag `clk_NN`) before each speed group, after any break longer than about 10 min, after any Point-LIO restart, and at the very end.
- [ ] Note the wall time of every Point-LIO (re)start. On 11 Dec a restart shifted the Point-LIO−Unitree stamp offset by about −25 ms.

**c. At the end, after the last clk bag.**

```bash
ts end
journalctl -u chrony -u chronyd -u systemd-timesyncd --since "$(cat "$S/session_start.txt")" --no-pager \
  > "$S/timesync_journal.txt" 2>&1    # slews/steps logged by the Jetson's time service, if readable
```

- [ ] Copy `timesync_*.txt` beside the bags. `t11_base_velocity.py` prints them, fits offset and slew per bag (`stamp_vs_tick`, `recv_vs_tick`), and flags offset changes across gaps that in-bag slews cannot explain (`STEP?`).
- [ ] The robot's own computer, which stamps the headers, is not queried. Only its stamps against the tick are used.

## 3. Timing check (camera ↔ bag sync event), once per bag

The **tap**: the robot stands still under `mcf`. The second person gives one firm tap with the stick on the rear body plate, on camera. Its frame gives the contact time. In the bag, `/lowstate` accelerometer shows a spike on the 1 kHz tick. Ask the lab first whether a tap is acceptable. Otherwise press and release a remote button on camera instead: `/lowstate` `wireless_remote` shows it, but the remote link adds an unknown delay.

- [ ] Camera fixed at the side, perpendicular to the line, mid-way. Frame both markers, the floor tape and the tap point. Lock exposure and focus. Say the run ID at the start of the video.
- [ ] Tap **before** each walk: robot still, ≥3 s after the recorder starts. Then wait 3 s still.
- [ ] Walk, then stop. Wait ≥2 s still, then tap **again**. Two taps per bag give the camera clock's offset and drift.
- [ ] **Yaw step** for Point-LIO timing, in a separate 30 s bag `tsync_1`: tap, then a quick in-place yaw of about 90° from the remote, then a tap. The camera sees the rotation start. The gyro and Point-LIO yaw also record it.
- [ ] On site, check that each tap shows in the bag: a clear `/lowstate` accelerometer spike, well above the standing noise, within ±1 s of where you expect it. Re-tap if not.

## 3b. Slow start/stop walks for Point-LIO lag versus foot slip (filmed)

At least **two walks at 0.20–0.30 m/s and one at 0.45 m/s**, separate bags `ss030_1`, `ss030_2`, `ss045_1`. Each is about 2 m with two full start/stop cycles: 3 s still, walk 1 m, stop, 3 s still, walk 1 m, stop, 3 s still. The 11 Dec ramps show the disagreement over the first and last 0.5 s.

- [ ] **Floor scale.** A tape strip along the path on the camera side, with a mark every 10 cm, numbered every 50 cm. Its plane is close to the feet.
- [ ] **Body-height scale.** A 1 m stick with marks every 10 cm, held level at the body-marker height (box or tripod) in the first and last 2 s of the video. It scales the body markers, which sit about 30 cm above the floor.
- [ ] **Markers on the camera side:** body centre (side plate over the base origin), lidar, and the **two near-side feet**, one dot on each calf just above the foot. Use contrasting tape.
- [ ] **Camera:** perpendicular to the path at its middle, 2–3 m away, lens at body height. ≥ 120 fps, 240 if available. Lock exposure, focus and zoom. Use the tripod or a chair, never hand-held. Keep the whole 2 m and both scales in frame.
- [ ] **Tap sync** at the start and the end of each bag (§3). Say the run ID on video.
- [ ] Bright, even light: no motion blur on the foot dots at 120 fps.
- [ ] On site, play back one clip and check that a single frame shows each foot dot sharply against the floor marks.

## 4. Fresh displacement set (frozen V rule: 3 runs at 0.30 m/s, 3 at 0.45 m/s)

Each mark is the floor point plumbed from the target on the lidar dome, the point Point-LIO tracks (as on 11 Dec), now with a plumb bob and one straight pull instead of an along + lateral pair.

- [ ] Robot standing at the start, aligned with the line. Hang the plumb bob from the lidar target. The second person marks a **floor cross** under it, initialled with the run ID.
- [ ] Record: tap, 3 s still, walk, ≥2 s still, tap (§3).
- [ ] Plumb again at the stop and mark the **end cross**.
- [ ] **One straight tape pull from start cross to end cross.** The second person holds the zero on the start cross. The reader reads at the end cross, to the mm. Pull a second time and read again. Write both.
- [ ] Write down: run ID, set speed, both readings, the robot's heading change if easy (a set square against two floor marks), max motor temperature, and any stop. Keep every bag, including spoiled attempts.
- [ ] Remove or strike out the crosses before the next run so the next marks cannot be confused.
- [ ] Optional, same walks: also read the along/lateral pair under the lidar as on 11 Dec, to compare it with the straight pull.

| Run | Set m/s | Pull 1, m | Pull 2, m | Heading change | Taps seen in bag? | Max temp | Listed? Reason if spoiled |
|---|---:|---:|---:|---|---|---|---|
| v030_1 | 0.30 | | | | | | |
| v030_2 | 0.30 | | | | | | |
| v030_3 | 0.30 | | | | | | |
| v045_1 | 0.45 | | | | | | |
| v045_2 | 0.45 | | | | | | |
| v045_3 | 0.45 | | | | | | |
| | | | | | | | |

## 5. Frame check (if time permits)

- [ ] Measure the lidar target's offset from the body centre with a ruler and set square, including the lateral offset and height. The 11 Dec turn fits gave the arm 27.6–28.9 cm ahead and 4–5 cm right of the turning centre. tf_static says 28.9 cm ahead, 0 lateral and 4.7 cm below.
- [ ] Turn in place, about 180°: plumb a floor cross under the **body-centre marker** before and after. Measure the cross-to-cross distance. The 11 Dec turns moved the computed base centre 7.0–7.5 cm.
- [ ] Photograph the mount: front, side, top.

## 6. Before packing up

- [ ] `ts end`, the last clk bag and the journal dump (§2c).
- [ ] Copy the session folder and verify the checksums. Copy the videos named by run ID, original files without re-encoding (keep the frame timing). Photograph the filled sheet.
- [ ] Log the outcome and what is missing for #11. The coordinator records results in the vault.

## 7. Re-scoring the T11b report against the January records (laptop, no robot)

**Time base.**
- Camera frame times map to the tick through the two taps per bag: offset plus camera-clock drift. The tap is the first frame of contact and the `/lowstate` accelerometer peak.
- Tick maps to the Jetson clock through `recv_vs_tick`, and to the header clock through `stamp_vs_tick`, per bag.

**Video measurements.** Click or track the markers frame by frame around each start and stop (±1.5 s), and every 4th frame elsewhere.
- **Body x(t)** in metres from the body-height scale, then a smoothed derivative for body velocity: the **camera reference**.
- **Foot slip:** each near-side foot's displacement along the floor scale while that foot is in stance. Stance means it is not moving vertically, as seen from the same dot.

A marker-tracking script does not exist yet. It is a follow-up after the visit.

| T11b figure (11 Dec) | Re-scored against |
|---|---|
| Point-LIO rotation lag 55 ms behind the gyro (`PL_LAG_S`) | yaw onset in the `tsync_1` video vs gyro and Point-LIO yaw: absolute lag of each, not only relative |
| Start / stop lag: `/sportmodestate` and legs lead Point-LIO by 80–380 / 220–340 ms | `ramp_lag` of each source (Point-LIO reference, pl_hold, legs, `/sportmodestate`) against the camera reference on the `ss*` walks |
| Lag vs slip | foot slip over the first and last 0.5 s of each ramp. Body moves with the legs, feet slip < 1 cm ⇒ Point-LIO lags. Body moves with Point-LIO, feet slide ⇒ slip. Both ⇒ report both sizes |
| Short-time error, 50 Hz and 1 s RMSE vx (pl_hold 5–7 / 1.5–3.2 cm/s, Unitree 7.6–11.4 / 3.7–9.0, legs 7.2–11.1 / 3.3–8.2) | the same metrics against the camera reference, vx only (camera plane), on the filmed segments |
| Leg-kinematic scale 0.87–0.93 of tape (rolling foot), Unitree 0.83–0.89 | summed measured foot slip per stance vs the leg-kinematic shortfall on the same walk |
| Point-LIO displacement 0.943–1.005 of the tape (lidar point) | the plumbed straight pulls of §4 |
| Header clock: slews up to ±40 ms/min, no steps in bags, cause unknown | `stamp_vs_tick` per clk and walk bag, `session_clock` across gaps (`STEP?`), and the Jetson `timesync_*.txt` / journal for slews and steps on the Jetson side |
| Lever arm: about 2 cm turning-centre offset + 1.5 cm IMU-vs-lidar; 0.4–2.2 cm unexplained | §5 ruler measurement and the plumbed turn |

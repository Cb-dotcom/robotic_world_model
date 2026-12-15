# Go2 lab checklist · next visit (not before 8 January 2027) · DRAFT

**Goal.** Two checks that the 11 Dec bags cannot settle:
1. **Independent timing.** One event visible on camera and in the bags, to put the camera, `/lowstate` tick, Unitree header stamps and Point-LIO on one time base. This settles which source has the true walk-start timing (see "Why" below).
2. **Fresh displacement set.** One straight tape pull from the start mark to the end mark, both marks plumbed under the lidar, read by a second person.

Base procedure: `t11_lab_2026-12-10.md` (slot, safety, 80 °C limit, Wi-Fi check, Point-LIO launch, recorder and on-site bag checks). Changes since: record to `/dev/shm` as on 11 Dec, which removed the recorder gaps. Analysis tools: branch `t11b-velocity`, `scripts/real_go2/t11_base_velocity.py`.

**Why (11 Dec bags, T11b).**
- `/sportmodestate` velocity rises 80–380 ms and falls 220–340 ms before Point-LIO's base velocity on all five measured walks.
- Point-LIO rotation is about 55 ms behind the `/lowstate` gyro. Its translation onset is later still, and it overshoots (about 0.45 m/s at a 0.30 m/s command).
- The bags alone cannot tell whether Unitree's estimator anticipates the motion or Point-LIO lags it.
- On 11 Dec the counting walks were read at a floor mark under the lidar (decisions-log 11 Dec 13:48); only w030_1, w030_2 and w045_1 used the front-left foot. Keep the lidar point, but make the mark a plumbed cross and the reading one straight pull read by a second person: the along + lateral pair of readings is where v030_2's 5.7 % miss most likely came from.
- The header clock steps by up to ±150 ms between bags and slews by up to ±40 ms/min within a bag. The `/lowstate` tick stays within about ±1 ms/min of the Jetson receive clock.

## 1. Before leaving

- [ ] Everything in §1 of the 10 Dec list: slot, roles, charger, remote, laptop tools at the branch tip, and a fresh session folder `t11_0108` (or the visit's date).
- [ ] **Second person** confirmed. They hold the tape zero and read the end, and they film.
- [ ] Bring a **plumb bob** (or a cross-line laser) and a small marked target to stick on top of the lidar dome.
- [ ] Bring masking tape for floor crosses, a fine marker, a 5 m+ steel tape, and a hard **tap stick** (wooden spoon or rubber mallet).
- [ ] Phone with **≥120 fps** video (240 fps if possible) and free storage. A tripod or a chair to hold it still.
- [ ] Bright **body-centre marker**: tape on the robot's side plate over the base origin, plus a second one under the lidar.

## 2. Clocks before any walk (Jetson terminal, note the output)

- [ ] `timedatectl; chronyc tracking 2>/dev/null || systemctl status systemd-timesyncd --no-pager | head -5`. Write down which clock source is syncing and whether it is stepping.
- [ ] Print the laptop time and the Jetson time side by side in a 10 s window: `date +%s.%N` on both. Repeat at the end of the session.
- [ ] Do not change the time setup during the session. Write down any step that `chronyc tracking` reports.

## 3. Timing check (camera ↔ bag sync event), once per bag

The **tap**: the robot stands still under `mcf`. The second person gives one firm tap with the stick on the rear body plate, on camera. Its frame gives the contact time. In the bag, `/lowstate` accelerometer shows a spike on the 1 kHz tick. Ask the lab first whether a tap is acceptable. Otherwise press and release a remote button on camera instead: `/lowstate` `wireless_remote` shows it, but the remote link adds an unknown delay.

- [ ] Camera fixed at the side, perpendicular to the line, mid-way. Frame both markers, the floor tape and the tap point. Lock exposure and focus. Say the run ID at the start of the video.
- [ ] Tap **before** each walk: robot still, ≥3 s after the recorder starts. Then wait 3 s still.
- [ ] Walk, then stop. Wait ≥2 s still, then tap **again**. Two taps per bag give the camera clock's offset and drift.
- [ ] **Yaw step** for Point-LIO timing, in a separate 30 s bag `tsync_1`: tap, then a quick in-place yaw of about 90° from the remote, then a tap. The camera sees the rotation start. The gyro and Point-LIO yaw also record it.
- [ ] On site, check that each tap shows in the bag: a clear `/lowstate` accelerometer spike, well above the standing noise, within ±1 s of where you expect it. Re-tap if not.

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

- [ ] Copy the session folder and verify the checksums. Copy the videos named by run ID. Photograph the filled sheet.
- [ ] Save the `timedatectl` / `chronyc` output from §2 at start and end, as text, beside the bags.
- [ ] Log the outcome and what is missing for #11. The coordinator records results in the vault.

## 7. Laptop analysis afterwards (no robot needed)

- Run `t11_base_velocity.py` on the new bags. The tap peaks in `/lowstate` accelerometer, paired with the video frames, give the camera ↔ tick offset per bag.
- Compare the walk start in the video (marker motion, ≥120 fps) with the `/sportmodestate` and Point-LIO velocity onsets.
- Score Point-LIO's lidar-point displacement (lever 0) against the tape pulls.

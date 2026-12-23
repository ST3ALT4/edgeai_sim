"""Headless checks: tracker backend, physics accuracy and gestures."""

import argparse
import math
import os
import threading
import time

import numpy as np

from config import FPS, HEIGHT, WIDTH
from gesture_controller import GestureController
from gravity_system import PRESETS, GravitySystem, resolve_collision
from hand_pose import GRID, INPUT_MEAN, INPUT_SCALE, INPUT_SIZE, decode_hands
from hand_tracker import HandTracker, hand_features, hands_from_landmarks, HandNamer
from lab import Lab
from main import LatestFrame
from web import create_app

FRAME_TIME = 1.0 / FPS


def make_hand(x, y, pinched=False, fingers=4):
    """Synthetic hand data in the format of hand_tracker.hand_features()."""
    return {
        "palm_norm": (x / WIDTH, y / HEIGHT),
        "palm_px": (x, y),
        "fingers_up": [i < fingers for i in range(4)],
        "is_pinched": pinched,
        "pinch_dist": 0.1 if pinched else 1.0,
        "index_tip_px": (x, y),
    }


def check_backend(frames, backend):
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    tracker = HandTracker(backend=backend)
    system = GravitySystem()
    controller = GestureController(system)
    for _ in range(frames):
        controller.update(tracker.process(frame), FRAME_TIME)
        system.update(FRAME_TIME)
    assert np.isfinite(system.pos).all()
    return tracker.backend_name


def check_conservation():
    """Undisturbed presets must conserve energy and momentum."""
    for name in ("solar", "binary", "figure8"):
        system = GravitySystem(name)
        count = system.body_count
        system.energy_drift()   # record the baseline
        scale = (system.mass * np.linalg.norm(system.vel, axis=1)).sum()
        worst = 0.0
        for _ in range(20 * FPS):
            system.update(FRAME_TIME)
            assert system.body_count == count, name + ": a body was lost"
            worst = max(worst, abs(system.energy_drift()))
        assert worst < 1e-3, "{}: energy drift {:.2e}".format(name, worst)
        assert np.linalg.norm(system.momentum()) < 1e-6 * scale, name + ": momentum"
        print("  {:8s} worst energy drift over 20 s: {:.4f}%".format(name, worst * 100))


def check_presets_run():
    for name in PRESETS:
        system = GravitySystem(name)
        start = time.time()
        for _ in range(10 * FPS):
            system.update(FRAME_TIME)
        per_frame = (time.time() - start) / (10 * FPS)
        assert np.isfinite(system.pos).all() and np.isfinite(system.tracer_pos).all(), name
        print("  {:8s} {:.2f} ms of physics per frame (budget {:.0f} ms)".format(
            name, per_frame * 1000, FRAME_TIME * 1000))


def check_gestures():
    system = GravitySystem("empty")
    controller = GestureController(system)

    def play(hand, frames=1):
        for _ in range(frames):
            controller.update({"left": hand, "right": None}, FRAME_TIME)

    # One-handed: pinch, drag right at 10 px/frame, release.
    for i in range(20):
        play(make_hand(100 + 10 * i, 100, pinched=True))
    play(None)   # a single dropped frame must not release the body
    assert system.body_count == 0 and controller.held
    play(make_hand(310, 100, pinched=True))
    play(make_hand(310, 100), frames=5)
    assert system.body_count == 1 and not controller.held
    assert abs(system.vel[0, 0] - 10 * FPS) < 60 and abs(system.vel[0, 1]) < 1
    assert system.mass[0] > 10   # grew while held

    # Pinching near it picks up the same body instead of creating another.
    play(make_hand(312, 102, pinched=True))
    assert system.body_count == 0 and not controller.held["left"].growing
    play(None, frames=5)
    assert system.body_count == 1

    # A fist pulls bodies toward the palm.
    system.load_preset("empty")
    system.add_body(1, (100, 100), (0, 0))
    play(make_hand(300, 100, fingers=0))
    assert system.is_driven and len(controller.wells) == 1
    system.update(FRAME_TIME)
    assert system.vel[0, 0] > 0
    play(None)
    assert not system.is_driven

    # Two open palms far apart speed time up; close together slow it down.
    # They must be held briefly first, so a passing pose changes nothing.
    before = system.time_scale
    controller.update({"left": make_hand(50, 100), "right": make_hand(600, 100)}, FRAME_TIME)
    assert system.time_scale == before
    for _ in range(FPS):
        controller.update({"left": make_hand(50, 100), "right": make_hand(600, 100)}, FRAME_TIME)
    assert system.time_scale > 2
    controller.update({"left": make_hand(300, 100), "right": make_hand(340, 100)}, FRAME_TIME)
    assert system.time_scale < 0.5


def check_hand_features():
    """Pinch and fist must not depend on hand size, angle or position."""
    # Upright hand in palm lengths: wrist at the origin, fingers toward -y.
    def points(tip_reach, index_tip=None):
        pts = np.zeros((21, 2))
        pts[1:5] = [(-0.3, -0.3), (-0.5, -0.6), (-0.6, -0.8), (-0.7, -1.0)]
        for finger, x in enumerate((-0.3, 0.0, 0.2, 0.4)):
            for joint, reach in enumerate((1.0, 1.4, tip_reach, tip_reach)):
                pts[5 + 4 * finger + joint] = (x, -reach)
        if index_tip is not None:
            pts[8] = index_tip
        return pts

    for size in (25.0, 90.0):
        for degrees in range(0, 360, 45):
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            for shape, pinched, fingers in (
                    (points(1.8), False, 4),
                    (points(0.7), None, 0),
                    (points(1.8, index_tip=(-0.65, -1.1)), True, None)):
                px = shape.dot([[c, s], [-s, c]]) * size + (320, 180)
                data = hand_features(px, WIDTH, HEIGHT)
                label = "size {}, angle {}".format(size, degrees)
                assert pinched is None or data["is_pinched"] == pinched, label
                assert fingers is None or sum(data["fingers_up"]) == fingers, label


def check_hand_pose():
    """The decoder must separate two hands and cope with hidden fingertips."""
    # An upright hand on the model's grid, in our joint order (base to tip).
    hand = np.zeros((21, 2))
    hand[0] = (12, 48)
    for finger in range(5):
        for joint in range(4):
            hand[1 + 4 * finger + joint] = (4 + 4 * finger, 34 - 6 * joint)
    hands = [hand, hand + (28, 3)]

    # Paint what the model outputs for them. It numbers fingers tip to base.
    ys, xs = np.mgrid[:GRID, :GRID]
    cmap = np.zeros((21, GRID, GRID), dtype=np.float32)
    paf = np.zeros((40, GRID, GRID), dtype=np.float32)

    def paint_bone(k, start, end):
        along = (end - start) / np.linalg.norm(end - start)
        for t in np.linspace(0, 1, 60):
            x, y = np.rint(start + t * (end - start)).astype(int)
            paf[2 * k:2 * k + 2, y, x] = along[1], along[0]

    for points in hands:
        theirs = [points[0]] + [points[1 + 4 * f + 3 - i] for f in range(5) for i in range(4)]
        for joint, (x, y) in enumerate(theirs):
            cmap[joint] = np.maximum(cmap[joint], np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / 2.0))
        for f in range(5):
            paint_bone(f, theirs[0], theirs[4 * f + 4])
            for i in range(3):
                paint_bone(5 + 3 * f + i, theirs[4 * f + 1 + i], theirs[4 * f + 2 + i])

    cell = np.array([WIDTH / GRID, HEIGHT / GRID])
    found = sorted(decode_hands(cmap, paf, WIDTH, HEIGHT), key=lambda points: points[0, 0])
    assert len(found) == 2
    for points, expected in zip(found, hands):
        assert np.abs(points / cell - 0.5 - expected).max() < 0.5, "a joint is misplaced"
        assert all(hand_features(points, WIDTH, HEIGHT)["fingers_up"])

    # Hide every fingertip: a fist, drawable, and never a stuck pinch.
    cmap[[1, 5, 9, 13, 17]] = 0
    found = decode_hands(cmap, paf, WIDTH, HEIGHT)
    assert len(found) == 2 and np.isnan(found[0][8]).all()
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    data = hands_from_landmarks(found, HandNamer(), frame)["left"]
    assert not any(data["fingers_up"]) and data["pinch_dist"] == float("inf")
    assert decode_hands(cmap * 0, paf, WIDTH, HEIGHT) == []

    # nvinfer reads its own copy of the input settings.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepstream", "hand_pose.txt")
    with open(path) as f:
        settings = dict(line.strip().split("=", 1) for line in f if "=" in line and line[0] != "#")
    assert np.allclose([float(v) for v in settings["offsets"].split(";")], INPUT_MEAN)
    assert math.isclose(float(settings["net-scale-factor"]), INPUT_SCALE, rel_tol=1e-6)
    assert settings["infer-dims"] == "3;{0};{0}".format(INPUT_SIZE)


def check_lab_and_web():
    """The session and web routes that both runtimes share."""
    lab = Lab("test", preset="solar")
    client = create_app(lab, "webrtc").test_client()
    no_hands = {"left": None, "right": None}
    now = [100.0]

    def step(frames=1):
        for _ in range(frames):
            now[0] += FRAME_TIME
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
            lab.step(frame, no_hands, now=now[0])
        return frame

    assert client.get("/state").status_code == 200   # before the first frame
    assert step(5).any(), "nothing was drawn"
    state = client.get("/state").get_json()
    assert state["bodies"] == 5 and state["preset"] == "solar"
    assert abs(state["fps"] - FPS) < FPS

    def post(name, **body):
        return client.post("/command/" + name, json=body).status_code

    assert post("galaxy") == 200 and post("time_scale", value=2) == 200
    assert post("nope") == 400 and post("time_scale", value="fast") == 400
    assert client.get("/command/galaxy").status_code == 405
    step()
    state = lab.snapshot()
    assert state["preset"] == "galaxy" and state["tracers"] > 0
    assert state["time_scale"] == 2

    post("pause")
    step()
    paused_at = lab.snapshot()["sim_time"]
    step(5)
    assert lab.snapshot()["paused"] and lab.snapshot()["sim_time"] == paused_at

    page = client.get("/").get_data(as_text=True)
    assert all('data-preset="{}"'.format(name) in page for name in PRESETS)


def check_viewers():
    """Every open browser tab must receive every frame."""
    latest = LatestFrame()
    seen = [[], []]

    def watch(frames):
        number = 0
        while number < 20:
            jpeg, number = latest.wait_newer(number, timeout=5)
            frames.append(jpeg)

    threads = [threading.Thread(target=watch, args=(frames,)) for frames in seen]
    for thread in threads:
        thread.start()
    for i in range(20):
        latest.put(i)
        time.sleep(0.01)
    for thread in threads:
        thread.join()
    assert all(len(frames) >= 18 for frames in seen), [len(frames) for frames in seen]
    assert latest.wait_newer(20, timeout=0.01) is None


def check_collision():
    """Touching bodies must merge, conserving mass and momentum."""
    m1, p1, v1 = 30.0, np.array([10.0, 20.0]), np.array([5.0, -2.0])
    m2, p2, v2 = 10.0, np.array([14.0, 28.0]), np.array([-7.0, 6.0])
    mass, pos, vel = resolve_collision(m1, p1, v1, m2, p2, v2)
    assert math.isclose(mass, m1 + m2), "a merge must conserve mass"
    assert np.allclose(mass * np.asarray(vel), m1 * v1 + m2 * v2), \
        "a merge must conserve momentum"
    assert np.allclose(mass * np.asarray(pos), m1 * p1 + m2 * p2), \
        "a merged body must sit at the centre of mass"

    system = GravitySystem("empty")
    system.add_body(50, (300, 180), (0, 0))
    system.add_body(50, (340, 180), (0, 0))
    for _ in range(5 * FPS):
        system.update(FRAME_TIME)
    assert system.body_count == 1 and system.merges == 1


def main():
    parser = argparse.ArgumentParser(description="Headless smoke test for Gravity Lab")
    parser.add_argument("--frames", type=int, default=30, help="Frames for the backend check")
    parser.add_argument("--backend", default="mock",
                        help="Tracker backend to test: mock|opencv")
    args = parser.parse_args()

    used = check_backend(args.frames, args.backend)
    print("[PASS] backend '{}' over {} frames".format(used, args.frames))
    check_conservation()
    print("[PASS] energy and momentum conservation")
    check_presets_run()
    print("[PASS] all presets stay finite")
    check_hand_features()
    print("[PASS] pinch and fist at any size and angle")
    check_hand_pose()
    print("[PASS] hand pose decoding: two hands, hidden fingertips")
    check_gestures()
    print("[PASS] gestures")
    check_lab_and_web()
    print("[PASS] shared session and web routes")
    check_viewers()
    print("[PASS] several viewers each get every frame")
    check_collision()
    print("[PASS] collisions merge correctly")


if __name__ == "__main__":
    main()

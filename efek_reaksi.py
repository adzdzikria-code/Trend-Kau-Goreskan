#!/usr/bin/env python3
"""
Efek Reaksi ala iPhone pakai Python + webcam laptop
===================================================
Buat trend "kau goreskan luka di hati":

    👎👎  dua jempol ke bawah     -> HUJAN + awan
    🫶     dua tangan bentuk hati  -> HATI merah beterbangan
    🤘🤘  dua tangan metal         -> LASER warna-warni di belakang badan

Pasang dulu (sekali saja):
    python -m pip install -r requirements.txt

Cara pakai:
    python efek_reaksi.py                      # live pakai webcam
    python efek_reaksi.py --video rekaman.mp4  # tempel efek ke video yang sudah direkam

Tombol saat live webcam:
    R        mulai / stop rekam (ada hitung mundur 3 detik)
    1 2 3    picu manual: 1 = hujan, 2 = hati, 3 = laser
    D        tampilkan / sembunyikan titik tangan (buat ngecek gesture kebaca atau nggak)
    Q / Esc  keluar
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

try:
    import cv2
    import mediapipe as mp
    import numpy as np
except ModuleNotFoundError as _e:
    if _e.name in ("cv2", "mediapipe", "numpy"):
        sys.exit(f"Library '{_e.name}' belum terpasang untuk Python ini:\n  {sys.executable}\n"
                 "Jalankan dulu:  python -m pip install -r requirements.txt")
    raise


# ------------------------------------------------------------------ pengaturan
DUR_RAIN = 3.5      # lama efek hujan (detik)
DUR_HEARTS = 4.0    # lama efek hati
DUR_LASER = 6.0     # lama efek laser
HOLD_TIME = 0.25    # gesture harus ditahan selama ini sebelum efek muncul
OUT_W, OUT_H = 720, 1280   # ukuran video 9:16 untuk TikTok

HERE = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
SEG_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                 "selfie_segmenter/float16/latest/selfie_segmenter.tflite")

GESTURE_LABEL = {
    "rain": "HUJAN (2 jempol bawah)",
    "hearts": "HATI (tangan love)",
    "lasers": "LASER (2 tangan metal)",
}


# ================================================================== MediaPipe
def _legacy_available(name):
    return hasattr(mp, "solutions") and hasattr(mp.solutions, name)


def load_model_bytes(filename, url):
    """Ambil model dari folder script, unduh dulu kalau belum ada."""
    path = os.path.join(HERE, filename)
    if not os.path.exists(path):
        print(f"Mengunduh model {filename} (sekali saja, butuh internet)...")
        tmp = path + ".part"
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Gagal mengunduh {filename} ({e}).\nCek internet, atau unduh manual dari:\n  {url}\n"
                f"lalu simpan dengan nama {filename} di folder yang sama dengan script ini.") from None
        os.replace(tmp, path)
    with open(path, "rb") as f:   # dibaca sebagai bytes: aman untuk path ber-spasi / non-ASCII
        return f.read()


class HandTracker:
    """Deteksi 21 titik tangan. Pakai API lama kalau ada, kalau tidak pakai Tasks API."""

    def __init__(self):
        self.legacy = _legacy_available("hands")
        self.last_ts = -1
        if self.legacy:
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=2, model_complexity=1,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(
                    model_asset_buffer=load_model_bytes("hand_landmarker.task", HAND_MODEL_URL)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self.det = vision.HandLandmarker.create_from_options(opts)

    def detect(self, rgb, ts_ms):
        h, w = rgb.shape[:2]
        if self.legacy:
            res = self.hands.process(rgb)
            lists = [l.landmark for l in (res.multi_hand_landmarks or [])]
        else:
            ts = max(int(ts_ms), self.last_ts + 1)
            self.last_ts = ts
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            lists = self.det.detect_for_video(img, ts).hand_landmarks
        return [np.array([[p.x * w, p.y * h, p.z * w] for p in l], np.float32) for l in lists]

    def close(self):
        (self.hands if self.legacy else self.det).close()


class PersonSegmenter:
    """Masker badan (supaya laser tampil di BELAKANG badan). Kalau gagal, laser tetap jalan."""

    def __init__(self):
        self.ok = True
        self.last_ts = -1
        self.prev = None
        try:
            self.legacy = _legacy_available("selfie_segmentation")
            if self.legacy:
                self.seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
            else:
                from mediapipe.tasks.python import BaseOptions, vision
                opts = vision.ImageSegmenterOptions(
                    base_options=BaseOptions(
                        model_asset_buffer=load_model_bytes("selfie_segmenter.tflite", SEG_MODEL_URL)),
                    running_mode=vision.RunningMode.VIDEO,
                    output_confidence_masks=True, output_category_mask=False)
                self.seg = vision.ImageSegmenter.create_from_options(opts)
        except Exception as e:  # noqa: BLE001
            print(f"[info] Masker badan tidak aktif ({e}). Laser akan tampil di depan badan.")
            self.ok = False

    def mask(self, frame_bgr, ts_ms, size):
        if not self.ok:
            return None
        h, w = frame_bgr.shape[:2]
        sw = 256
        small = cv2.resize(frame_bgr, (sw, int(h * sw / w)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        try:
            if self.legacy:
                m = self.seg.process(rgb).segmentation_mask
            else:
                ts = max(int(ts_ms), self.last_ts + 1)
                self.last_ts = ts
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                masks = self.seg.segment_for_video(img, ts).confidence_masks
                m = masks[0].numpy_view() if len(masks) == 1 else 1.0 - masks[0].numpy_view()
        except Exception as e:  # noqa: BLE001
            print(f"[info] Masker badan error ({e}), dimatikan.")
            self.ok = False
            return None
        m = np.squeeze(np.asarray(m, np.float32))
        m = np.clip((m - 0.25) / 0.5, 0, 1)            # tepi lebih tegas
        m = cv2.GaussianBlur(m, (0, 0), 1.2)
        if self.prev is not None and self.prev.shape == m.shape:
            m = 0.6 * m + 0.4 * self.prev               # halus antar-frame
        self.prev = m
        return cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)

    def close(self):
        if self.ok:
            self.seg.close()


# ================================================================== gesture
TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIPS = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}


def hand_info(p):
    """Baca bentuk satu tangan dari 21 titik (koordinat piksel)."""
    wrist = p[0]
    palm = float(np.linalg.norm(p[9, :2] - p[0, :2])) + 1e-6
    ratio = {f: float(np.linalg.norm(p[TIPS[f]] - wrist) / (np.linalg.norm(p[PIPS[f]] - wrist) + 1e-6))
             for f in TIPS}
    ext = {f: r > 1.15 for f, r in ratio.items()}     # jari lurus
    curl = {f: r < 1.05 for f, r in ratio.items()}    # jari menekuk
    fist = all(curl.values())

    tv = p[4, :2] - p[2, :2]                          # arah jempol (pangkal -> ujung)
    tl = float(np.linalg.norm(tv)) + 1e-6
    thumb_out = float(np.linalg.norm(p[4, :2] - p[5, :2])) > 0.5 * palm
    knuckles_y = p[[5, 6, 9, 10, 13, 14, 17, 18], 1]
    thumb_down = fist and thumb_out and tv[1] > 0.55 * tl and p[4, 1] > knuckles_y.max()
    thumb_up = fist and thumb_out and tv[1] < -0.55 * tl and p[4, 1] < knuckles_y.min()
    rock = ext["index"] and ext["pinky"] and curl["middle"] and curl["ring"]

    if thumb_down:
        label = "jempol bawah"
    elif thumb_up:
        label = "jempol atas"
    elif rock:
        label = "metal"
    elif ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
        label = "telunjuk"
    elif all(ext.values()):
        label = "telapak"
    elif fist:
        label = "kepal"
    else:
        label = "-"
    return {"p": p, "palm": palm, "thumb_down": thumb_down, "rock": rock, "label": label}


def is_heart(a, b):
    pa, pb = a["p"], b["p"]
    palm = (a["palm"] + b["palm"]) / 2
    thumbs = np.linalg.norm(pa[4, :2] - pb[4, :2])                       # ujung jempol ketemu (bawah)
    tops = min(np.linalg.norm(pa[i, :2] - pb[i, :2]) for i in (7, 8))    # ujung telunjuk ketemu (atas)
    tips_above = (pa[8, 1] + pb[8, 1]) / 2 < (pa[4, 1] + pb[4, 1]) / 2 - 0.25 * palm
    return thumbs < 0.6 * palm and tops < 0.7 * palm and tips_above


def classify(hands):
    """-> (gesture | None, titik pusat | None, label per tangan)"""
    infos = [hand_info(p) for p in hands[:2]]
    labels = [i["label"] for i in infos]
    if len(infos) < 2:
        return None, None, labels
    a, b = infos
    if is_heart(a, b):
        c = np.mean([a["p"][4], b["p"][4], a["p"][8], b["p"][8]], axis=0)[:2]
        return "hearts", (float(c[0]), float(c[1])), ["love", "love"]
    if a["thumb_down"] and b["thumb_down"]:
        return "rain", None, labels
    if a["rock"] and b["rock"]:
        return "lasers", None, labels
    return None, None, labels


class GestureGate:
    """Efek muncul kalau gesture ditahan HOLD_TIME detik; harus dilepas dulu sebelum bisa dipicu lagi."""

    def __init__(self):
        self.score = {k: 0.0 for k in GESTURE_LABEL}
        self.armed = {k: True for k in GESTURE_LABEL}

    def update(self, gesture, dt):
        dt = min(dt, 0.1)
        fired = None
        for k in self.score:
            if gesture == k:
                self.score[k] = min(self.score[k] + dt, 1.0)
            else:
                self.score[k] = max(self.score[k] - dt * 1.5, 0.0)
            if self.score[k] == 0.0:
                self.armed[k] = True
            if self.armed[k] and self.score[k] >= HOLD_TIME:
                self.armed[k] = False
                fired = k
        return fired


# ================================================================== efek
def envelope(t, dur, fade_in, fade_out):
    if t < 0 or t >= dur:
        return 0.0
    a = min(1.0, t / fade_in) if fade_in > 0 else 1.0
    b = min(1.0, (dur - t) / fade_out) if fade_out > 0 else 1.0
    x = max(0.0, min(a, b))
    return x * x * (3 - 2 * x)


class Effect:
    needs_mask = False
    fade_in, fade_out = 0.3, 0.6

    def __init__(self, W, H, t0, dur):
        self.W, self.H, self.t0, self.dur = W, H, t0, dur

    def kill(self, now):
        """Hentikan cepat (dipakai saat efek lain muncul)."""
        t = now - self.t0
        if t + 0.35 < self.dur - self.fade_out:
            self.fade_out = 0.35
            self.dur = t + 0.35

    def done(self, now):
        return now - self.t0 >= self.dur

    def alpha(self, t):
        return envelope(t, self.dur, self.fade_in, self.fade_out)


def fbm(h, w, rng, octaves=5, base=2):
    """Noise berlapis untuk tekstur awan."""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh = base * 2 ** o
        gw = max(2, int(round(gh * w / h)))
        n = rng.random((gh + 1, gw + 1)).astype(np.float32)
        out += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    return out / tot


class Rain(Effect):
    fade_in, fade_out = 0.5, 0.8

    def __init__(self, W, H, t0, dur=DUR_RAIN):
        super().__init__(W, H, t0, dur)
        rng = np.random.default_rng()
        n = int(W * H / 3000)
        self.x = rng.uniform(-0.05 * W, 1.05 * W, n)
        self.y0 = rng.uniform(0, 1, n)
        self.speed = rng.uniform(1.3, 2.2, n)              # tinggi layar per detik
        self.len = rng.uniform(0.06, 0.22, n) * H
        self.a = rng.uniform(0.18, 0.6, n)
        self.thick = rng.random(n) < 0.15
        key = (W, H)
        if key not in Rain._cloud_cache:          # awan dibuat sekali, dipakai ulang
            Rain._cloud_cache[key] = self._make_clouds(rng)
        self.cloud_c, self.cloud_a = Rain._cloud_cache[key]

    _cloud_cache = {}

    def _make_clouds(self, rng):
        W, H = self.W, self.H
        s = 3
        cw, ch = int(W * 1.6) // s, int(H * 0.30) // s
        shape = fbm(ch, cw, rng, 5, 2)
        detail = fbm(ch, cw, rng, 4, 5)
        yy = np.linspace(0, 1, ch, dtype=np.float32)[:, None]
        dens = shape * 1.3 - yy * 1.25 + 0.05
        alpha = np.clip(dens * 2.6, 0, 1) ** 0.8
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.5)
        bright = np.clip(0.93 + 0.18 * (detail - 0.5) * 2 - 0.22 * yy - 0.12 * (1 - alpha), 0.55, 1.0)
        col = np.dstack([bright * 244, bright * 241, bright * 236])
        size = (int(W * 1.6), int(H * 0.30))
        cloud_c = np.clip(cv2.resize(col, size, interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
        cloud_a = np.clip(cv2.resize(alpha, size, interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32)
        return cloud_c, cloud_a

    def _rain_layer(self, t):
        W, H = self.W, self.H
        hw, hh = W // 2, H // 2
        layer = np.zeros((hh, hw), np.uint8)
        span = H * 1.4
        ys = (self.y0 * span + self.speed * H * t) % span - 0.25 * H
        for x, y, l, al, th in zip(self.x, ys, self.len, self.a, self.thick):
            x2 = x + l * 0.05
            cv2.line(layer, (int(x / 2), int(y / 2)), (int(x2 / 2), int((y + l) / 2)),
                     int(255 * al * (0.6 if th else 1.0)), 3 if th else 1, cv2.LINE_AA)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
        return cv2.resize(layer, (W, H))

    def render(self, frame, t, ctx):
        a = self.alpha(t)
        if a <= 0.001:
            return frame
        W, H = self.W, self.H
        # suasana mendung: agak blur, pudar, gelap, kebiruan
        small = cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (W, H))
        scene = cv2.addWeighted(frame, 1 - 0.35 * a, blur, 0.35 * a, 0)
        gray = cv2.cvtColor(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        scene = cv2.addWeighted(scene, 1 - 0.35 * a, gray, 0.35 * a, 0)
        scene = cv2.add(cv2.convertScaleAbs(scene, alpha=1 - 0.2 * a), (14.0 * a, 6.0 * a, 0.0, 0.0))
        # garis hujan (screen blend warna putih)
        rl = cv2.convertScaleAbs(self._rain_layer(t), alpha=0.6 * a)
        streak = cv2.multiply(cv2.bitwise_not(scene), cv2.cvtColor(rl, cv2.COLOR_GRAY2BGR), scale=1 / 255)
        scene = cv2.add(scene, streak)
        # awan turun dari atas
        ch = self.cloud_a.shape[0]
        off = int((1 - a) * ch * 0.7)
        rows = ch - off
        if rows > 0:
            x0 = int(0.2 * W + t * 0.03 * W) % (self.cloud_a.shape[1] - W)
            wa = np.ascontiguousarray(self.cloud_a[off:, x0:x0 + W]) * a
            cc = np.ascontiguousarray(self.cloud_c[off:, x0:x0 + W])
            top = np.ascontiguousarray(scene[:rows])
            scene[:rows] = cv2.blendLinear(top, cc, 1 - wa, wa)
        return scene


_HEART_MASTER = None
_HEART_CACHE = {}


def _heart_master(S=320):
    """Gambar hati merah mengkilap (3D) sekali saja, disimpan sebagai BGRA float."""
    big = S * 2
    t = np.linspace(0, 2 * np.pi, 800)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    sc = big * 0.88 / 32
    pts = np.stack([x * sc + big / 2, (y - (y.max() + y.min()) / 2) * sc + big / 2], 1)
    mask = np.zeros((big, big), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 255, cv2.LINE_AA)
    d = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    d = d / d.max()
    h = np.sqrt(np.clip(1 - (1 - np.clip(d * 1.5, 0, 1)) ** 2, 0, 1))
    h = cv2.GaussianBlur(h, (0, 0), big * 0.03)
    gy, gx = np.gradient(h * big * 0.12)
    n = np.dstack([-gx, -gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.45, -0.6, 0.66]); L /= np.linalg.norm(L)
    Hv = L + np.array([0, 0, 1.0]); Hv /= np.linalg.norm(Hv)
    diff = np.clip(n @ L, 0, 1)
    spec = np.clip(n @ Hv, 0, 1) ** 70
    rim = np.clip(n @ np.array([0.5, 0.6, 0.62]), 0, 1) ** 6        # pantulan bawah-kanan
    red = np.array([40, 28, 236], np.float32)                      # BGR
    dark = np.array([22, 8, 120], np.float32)
    col = dark + (red - dark) * (0.25 + 0.85 * diff)[..., None]
    col += (spec * 235)[..., None] + rim[..., None] * np.array([40, 40, 90], np.float32) * 0.6
    col = np.clip(col, 0, 255)
    rgba = np.dstack([col, mask.astype(np.float32) / 255.0 * 255]).astype(np.float32)
    return cv2.resize(rgba, (S, S), interpolation=cv2.INTER_AREA)


def heart_sprite(size):
    global _HEART_MASTER
    size = max(8, int(size) // 4 * 4)
    if size not in _HEART_CACHE:
        if _HEART_MASTER is None:
            _HEART_MASTER = _heart_master()
        _HEART_CACHE[size] = cv2.resize(_HEART_MASTER, (size, size), interpolation=cv2.INTER_AREA)
    return _HEART_CACHE[size]


def blend_sprite(dst, spr, cx, cy, opacity, angle=0.0):
    """Tempel sprite BGRA (float) di tengah (cx, cy)."""
    if abs(angle) > 0.5:
        s = spr.shape[0]
        M = cv2.getRotationMatrix2D((s / 2, s / 2), angle, 1.0)
        spr = cv2.warpAffine(spr, M, (s, s), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    sh, sw = spr.shape[:2]
    x0, y0 = int(cx - sw / 2), int(cy - sh / 2)
    H, W = dst.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + sw), min(H, y0 + sh)
    if ax0 >= ax1 or ay0 >= ay1:
        return
    s = spr[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    al = s[..., 3:4] / 255.0 * opacity
    roi = dst[ay0:ay1, ax0:ax1].astype(np.float32)
    dst[ay0:ay1, ax0:ax1] = (roi * (1 - al) + s[..., :3] * al).astype(np.uint8)


class Hearts(Effect):
    fade_in, fade_out = 0.01, 0.6

    def __init__(self, W, H, t0, origin=None, dur=DUR_HEARTS):
        super().__init__(W, H, t0, dur)
        rng = np.random.default_rng()
        n = 24
        self.ox, self.oy = origin if origin else (W * 0.5, H * 0.55)
        self.spawn = np.sort(rng.uniform(0, 1.3, n))
        self.spawn[:3] = 0
        ang = np.radians(rng.uniform(-155, -25, n))
        spd = rng.uniform(0.25, 0.7, n) * H
        self.vx, self.vy = np.cos(ang) * spd, np.sin(ang) * spd
        self.jx = rng.uniform(-0.03, 0.03, n) * W
        self.size = rng.uniform(0.07, 0.15, n) * W
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.rot = rng.uniform(6, 16, n)

    def render(self, frame, t, ctx):
        a = self.alpha(t)
        if a <= 0.001:
            return frame
        out = frame.copy()
        k = 1.4
        order = np.argsort(self.size)                       # yang kecil di belakang
        for i in order:
            age = t - self.spawn[i]
            if age < 0:
                continue
            disp = (1 - math.exp(-k * age)) / k
            x = self.ox + self.jx[i] + self.vx[i] * disp + math.sin(self.phase[i] + age * 3) * 0.012 * self.W
            y = self.oy + self.vy[i] * disp - 0.08 * self.H * age
            p = min(1.0, age / 0.3)
            pop = 1 + 0.25 * math.sin(p * math.pi) if p < 1 else 1.0   # efek "pop" saat muncul
            s = self.size[i] * p * pop * (1 + 0.12 * age)
            if s < 6:
                continue
            ang = self.rot[i] * math.sin(self.phase[i] + age * 2.5)
            blend_sprite(out, heart_sprite(s), x, y, a, ang)
        return out


# warna (BGR) + pemancar: (posisi x, posisi y, arah dasar, jarak antar sinar, jumlah sinar, ayunan, kecepatan)
LASER_SEGMENTS = [
    ((255, 60, 210), [(0.0, 1.0, -48, 20, 4, 14, 0.35), (1.0, 1.0, -132, 20, 4, 14, 0.35)]),     # ungu
    ((60, 40, 255), [(1.02, 0.10, 150, 15, 5, 12, 0.40), (-0.02, 0.38, 12, 12, 4, 10, 0.45)]),   # merah
    ((40, 200, 255), [(0.0, 0.0, 42, 15, 5, 11, 0.30), (1.0, 0.0, 138, 15, 5, 11, 0.30)]),       # kuning
    ((80, 255, 70), [(0.5, 0.40, 0, 45, 8, 22, 0.15), (0.0, 0.15, 20, 12, 3, 8, 0.4)]),          # hijau
    ((255, 200, 40), [(0.5, 1.02, -90, 16, 7, 18, 0.25)]),                                       # biru muda
]
LASER_SEG_DUR = 1.3


class Lasers(Effect):
    needs_mask = True
    fade_in, fade_out = 0.3, 0.6

    def __init__(self, W, H, t0, dur=DUR_LASER):
        super().__init__(W, H, t0, dur)

    def render(self, frame, t, ctx):
        a = self.alpha(t)
        if a <= 0.001:
            return frame
        W, H = self.W, self.H
        hw, hh = W // 2, H // 2
        color, emitters = LASER_SEGMENTS[int(t / LASER_SEG_DUR) % len(LASER_SEGMENTS)]
        core_col = tuple(int(c * 0.45 + 255 * 0.55) for c in color)
        glow = np.zeros((hh, hw, 3), np.uint8)
        core = np.zeros((hh, hw, 3), np.uint8)
        L = 3 * max(hw, hh)
        th = max(3, hw // 80)
        for fx, fy, base, spread, n, amp, hz in emitters:
            ox, oy = fx * hw, fy * hh
            for k in range(n):
                ang = math.radians(base + (k - (n - 1) / 2) * spread
                                   + amp * math.sin(2 * math.pi * hz * t + k * 0.5))
                p1 = (int(ox), int(oy))
                p2 = (int(ox + math.cos(ang) * L), int(oy + math.sin(ang) * L))
                cv2.line(glow, p1, p2, color, th, cv2.LINE_AA)
                cv2.line(core, p1, p2, core_col, max(1, th // 3), cv2.LINE_AA)
            cv2.circle(glow, (int(ox), int(oy)), hw // 14, color, -1, cv2.LINE_AA)
        glow1 = cv2.GaussianBlur(glow, (0, 0), hw / 90)
        q = cv2.resize(glow, (hw // 4, hh // 4), interpolation=cv2.INTER_AREA)   # pendar lebar, dihitung kecil
        glow2 = cv2.resize(cv2.GaussianBlur(q, (0, 0), hw / 72), (hw, hh))
        beams = cv2.add(cv2.add(glow1, core), cv2.convertScaleAbs(glow2, alpha=1.6))
        mask = ctx.get("mask")
        if mask is not None:                                  # laser lewat di belakang badan
            keep = cv2.resize(1 - 0.96 * mask, (hw, hh))
            keep = cv2.cvtColor((keep * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            beams = cv2.multiply(beams, keep, scale=1 / 255)
        beams = cv2.resize(beams, (W, H))
        # ruangan digelapkan + sedikit warna laser
        dark = cv2.add(cv2.convertScaleAbs(frame, alpha=0.42), tuple(float(c) * 0.07 for c in color) + (0.0,))
        out = cv2.add(dark, beams)
        return cv2.addWeighted(frame, 1 - a, out, a, 0)


# ================================================================== mesin utama
class Engine:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.tracker = HandTracker()
        self.segmenter = None
        self.gate = GestureGate()
        self.effects = []
        self.last = {"hands": [], "gesture": None, "labels": []}
        heart_sprite(64)          # siapkan gambar hati & awan di awal biar tidak patah-patah saat muncul
        Rain(W, H, 0.0)

    def trigger(self, name, now, origin=None):
        for e in self.effects:
            e.kill(now)
        if name == "rain":
            self.effects.append(Rain(self.W, self.H, now))
        elif name == "hearts":
            self.effects.append(Hearts(self.W, self.H, now, origin))
        elif name == "lasers":
            if self.segmenter is None:
                self.segmenter = PersonSegmenter()
            self.effects.append(Lasers(self.W, self.H, now))

    def process(self, frame, now, dt):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = self.tracker.detect(rgb, now * 1000)
        gesture, center, labels = classify(hands)
        fired = self.gate.update(gesture, dt)
        if fired:
            self.trigger(fired, now, center)
        ctx = {}
        if any(e.needs_mask for e in self.effects) and self.segmenter is not None:
            ctx["mask"] = self.segmenter.mask(frame, now * 1000, (self.W, self.H))
        out = frame
        for e in self.effects:
            out = e.render(out, now - e.t0, ctx)
        self.effects = [e for e in self.effects if not e.done(now)]
        self.last = {"hands": hands, "gesture": gesture, "labels": labels}
        return out

    def close(self):
        self.tracker.close()
        if self.segmenter:
            self.segmenter.close()


def to_portrait(frame, w=OUT_W, h=OUT_H):
    """Potong tengah jadi 9:16 lalu ubah ukuran."""
    fh, fw = frame.shape[:2]
    target = w / h
    if fw / fh > target:
        cw = int(fh * target)
        x0 = (fw - cw) // 2
        frame = frame[:, x0:x0 + cw]
    else:
        ch = int(fw / target)
        y0 = (fh - ch) // 2
        frame = frame[y0:y0 + ch]
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)


# ================================================================== tampilan
def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_hud(disp, engine, scale, rec_secs, countdown, debug):
    h, w = disp.shape[:2]
    if debug:
        for p, lab in zip(engine.last["hands"], engine.last["labels"] + [""] * 2):
            q = (p[:, :2] * scale).astype(int)
            for i, j in HAND_EDGES:
                cv2.line(disp, tuple(q[i]), tuple(q[j]), (0, 255, 255), 1, cv2.LINE_AA)
            for pt in q:
                cv2.circle(disp, tuple(pt), 2, (0, 140, 255), -1)
            put_text(disp, lab, (int(q[0][0]) - 20, int(q[0][1]) + 18), 0.5, (0, 255, 255))
    # status gesture + bar tahan
    y = h - 52
    g = max(engine.gate.score, key=engine.gate.score.get)
    sc = engine.gate.score[g]
    if sc > 0:
        put_text(disp, GESTURE_LABEL[g], (10, y), 0.55, (120, 255, 120))
        cv2.rectangle(disp, (10, y + 6), (10 + int(min(1, sc / HOLD_TIME) * 150), y + 12), (120, 255, 120), -1)
    put_text(disp, "R rekam | 1 hujan 2 hati 3 laser | D tangan | Q keluar", (10, h - 14), 0.42)
    if rec_secs is not None:
        cv2.circle(disp, (20, 22), 8, (0, 0, 255), -1)
        put_text(disp, f"REC {int(rec_secs) // 60:02d}:{int(rec_secs) % 60:02d}", (34, 29), 0.6, (80, 80, 255), 2)
    if countdown is not None:
        txt = str(countdown)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 4, 8)
        put_text(disp, txt, ((w - tw) // 2, (h + th) // 2), 4, (255, 255, 255), 8)
    return disp


class TimedWriter:
    """Tulis video dengan kecepatan asli walaupun FPS laptop naik-turun."""

    def __init__(self, path, size, fps=30):
        self.path = path
        self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.fps, self.start, self.n = fps, None, 0

    def write(self, frame, now):
        if self.start is None:
            self.start = now
        target = int((now - self.start) * self.fps) + 1
        while self.n < target:
            self.w.write(frame)
            self.n += 1

    def close(self):
        self.w.release()
        return self.n / self.fps


# ================================================================== mode webcam
def run_webcam(args):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.kamera, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        sys.exit(f"Webcam {args.kamera} tidak bisa dibuka. Coba --kamera 1, atau tutup aplikasi lain yang pakai kamera.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ok, frame = cap.read()
    if not ok:
        sys.exit("Webcam terbuka tapi tidak mengirim gambar.")
    portrait = not args.landscape
    if portrait:
        W, H = OUT_W, OUT_H
    else:
        H0, W0 = frame.shape[:2]
        W, H = W0 // 2 * 2, H0 // 2 * 2

    print("Menyiapkan deteksi tangan...")
    engine = Engine(W, H)
    disp_h = 720
    scale = disp_h / H
    disp_w = int(W * scale)
    win = "Efek Reaksi (Q = keluar)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, disp_w, disp_h)

    writer, countdown_end, debug = None, None, False
    t_start = prev = time.perf_counter()
    print("Siap! Tekan R untuk mulai rekam. Q untuk keluar.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            dt, prev = now - prev, now
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            frame = to_portrait(frame, W, H) if portrait else cv2.resize(frame, (W, H))
            out = engine.process(frame, now - t_start, dt)

            countdown = None
            if countdown_end is not None:
                left = countdown_end - now
                if left > 0:
                    countdown = int(math.ceil(left))
                else:
                    countdown_end = None
                    os.makedirs(args.folder, exist_ok=True)
                    path = os.path.join(args.folder, datetime.now().strftime("efek_%Y%m%d_%H%M%S.mp4"))
                    writer = TimedWriter(path, (W, H))
                    print(f"Merekam -> {path}")
            if writer:
                writer.write(out, now)

            disp = cv2.resize(out, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
            rec_secs = (now - writer.start) if writer and writer.start else None
            cv2.imshow(win, draw_hud(disp, engine, scale, rec_secs, countdown, debug))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                if writer:
                    secs = writer.close()
                    print(f"Tersimpan: {writer.path} ({secs:.1f} detik)")
                    writer = None
                elif countdown_end is None:
                    countdown_end = now + 3
                else:
                    countdown_end = None
            elif key == ord("1"):
                engine.trigger("rain", now - t_start)
            elif key == ord("2"):
                engine.trigger("hearts", now - t_start)
            elif key == ord("3"):
                engine.trigger("lasers", now - t_start)
            elif key in (ord("d"), ord("D")):
                debug = not debug
    except KeyboardInterrupt:
        pass
    finally:  # rekaman tetap tersimpan rapi walau program ditutup paksa
        if writer:
            secs = writer.close()
            print(f"Tersimpan: {writer.path} ({secs:.1f} detik)")
        cap.release()
        cv2.destroyAllWindows()
        engine.close()


# ================================================================== mode file video
def run_video(args):
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Video tidak bisa dibuka: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    ok, frame = cap.read()
    if not ok:
        sys.exit("Video kosong.")
    fh, fw = frame.shape[:2]
    portrait_src = fh >= fw
    if portrait_src or args.landscape:
        k = min(1.0, 1920 / max(fw, fh))
        W, H = int(fw * k) // 2 * 2, int(fh * k) // 2 * 2
        prep = lambda f: cv2.resize(f, (W, H)) if (f.shape[1], f.shape[0]) != (W, H) else f  # noqa: E731
    else:
        W, H = OUT_W, OUT_H
        prep = lambda f: to_portrait(f, W, H)  # noqa: E731

    base = os.path.splitext(args.video)[0]
    out_path = args.output or base + "_efek.mp4"
    ffmpeg = shutil.which("ffmpeg")
    tmp_path = out_path + ".tmp.mp4" if ffmpeg else out_path
    vw = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    print("Menyiapkan deteksi tangan...")
    engine = Engine(W, H)
    i = 0
    while ok:
        if args.mirror:
            frame = cv2.flip(frame, 1)
        out = engine.process(prep(frame), i / fps, 1 / fps)
        vw.write(out)
        i += 1
        if i % 15 == 0:
            pct = f"{100 * i / total:.0f}%" if total else f"{i} frame"
            print(f"\rMemproses... {pct}", end="", flush=True)
        ok, frame = cap.read()
    print()
    vw.release()
    cap.release()
    engine.close()

    if ffmpeg:  # gabungkan lagi suara asli + kompres H.264 biar aman diupload
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", tmp_path, "-i", args.video,
               "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out_path]
        if subprocess.run(cmd).returncode == 0:
            os.remove(tmp_path)
        else:
            os.replace(tmp_path, out_path)
            print("[info] ffmpeg gagal, video disimpan tanpa suara.")
    print(f"Selesai: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Efek reaksi ala iPhone (hujan, hati, laser) pakai gesture tangan.")
    ap.add_argument("--video", help="tempel efek ke file video ini (kalau kosong: pakai webcam)")
    ap.add_argument("--output", help="nama file hasil (mode --video)")
    ap.add_argument("--kamera", type=int, default=0, help="nomor webcam (default 0)")
    ap.add_argument("--folder", default=os.path.join(HERE, "rekaman"), help="folder hasil rekaman webcam")
    ap.add_argument("--landscape", action="store_true", help="jangan dipotong 9:16")
    ap.add_argument("--no-mirror", action="store_true", help="webcam tidak dicerminkan")
    ap.add_argument("--mirror", action="store_true", help="cerminkan video input (mode --video)")
    args = ap.parse_args()
    try:
        run_video(args) if args.video else run_webcam(args)
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()

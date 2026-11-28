# -*- coding: utf-8 -*-
"""
MEGA-APP (27 режимов) — версия с заставкой «раскрывающийся цветок».

Что нового по сравнению с исходником:
  * Запуск начинается с анимации: цветок раскрывается и вращается, пока в фоне
    грузятся камера и модели (прогресс-бар настоящий, не «для вида»).
  * Тяжёлые библиотеки (mediapipe, ultralytics/torch, face_recognition ...) больше
    не импортируются при старте — окно появляется мгновенно, модели грузятся
    лениво, только когда нужны выбранному режиму (с той же анимацией загрузки).
  * Руки считаются только в режимах, где они нужны; YOLO и распознавание лиц
    работают не на каждом кадре (настраивается), камера читается в отдельном потоке.
  * Всё настраивается в словаре CONFIG ниже (цвета, длительность заставки,
    камера, модель YOLO, частота детекции и т.д.).
  * Исправлены ошибки: режим 23 (Призрак) падал из-за типа массива, звук
    теремина генерировался в медленном цикле, Beep блокировал кадр, подсказка
    про F11 не работала (теперь F11 или клавиша F), Cyrillic-пути и т.п.

Зависимости те же, что и раньше. Для заставки ничего нового ставить не нужно
(только numpy и opencv).   Запуск:  python mega_app.py   (--no-intro  — без заставки)
"""
import os
import sys
import io
import math
import time
import wave
import colorsys
import threading
import traceback
import types

import cv2
import numpy as np

# ======================================================================
#  НАСТРОЙКИ  (меняй под себя)
# ======================================================================
CONFIG = {
    "title": "MEGA-APP",
    "intro": True,                 # заставка с цветком
    "intro_min_seconds": 4.2,      # минимум времени на раскрытие цветка
    "intro_hold": 0.7,             # пауза на раскрытом цветке перед меню
    "load_min_seconds": 1.8,       # анимация при ленивой загрузке модели
    "flower_hue": 322,             # цвет цветка: 0-360 (322 розовый, 280 фиолетовый, 200 голубой)
    "flower_seed": 11,             # другой номер — другая форма цветка
    "intro_detail": 2,             # 0 / 1 / 2 — детализация цветка на заставке
    "menu_flower": True,           # вращающийся цветок в меню
    "menu_flower_detail": 1,
    "camera_index": 0,
    "camera_w": 640, "camera_h": 480,
    "mirror": True,                # зеркалить картинку с камеры
    "yolo_model": "yolov8n.pt",
    "yolo_imgsz": 416,             # меньше — быстрее (320/416/640)
    "yolo_every": 2,               # YOLO каждый N-й кадр
    "face_every": 3,               # распознавание лиц (режим 8) каждый N-й кадр
    "hands_complexity": 1,         # 0 быстрее, 1 точнее
    "preload": [],                 # что грузить в фоне после старта: "pose","face_det","face_mesh","seg","yolo","extras"
    "tesseract_path": r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    "theme": {                     # цвета интерфейса (HEX)
        "bg1": "#0a0510", "bg2": "#3a1442", "panel": "#241230", "panel_hi": "#3d2152",
        "accent1": "#ff86c0", "accent2": "#9b6bff", "text": "#f6eaf7", "muted": "#a58fb3",
        "danger": "#ff5a78", "dark": "#2a0a24",
    },
}

MENU_W, MENU_H = 1000, 750
MODE_W, MODE_H = 1280, 720
WIN = "Menu"


def _bgr(hexs):
    h = hexs.lstrip('#')
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


T = {k: _bgr(v) for k, v in CONFIG["theme"].items()}


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


try:
    import ctypes
    _u32 = ctypes.windll.user32
    SCREEN_W, SCREEN_H = _u32.GetSystemMetrics(0), _u32.GetSystemMetrics(1)
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080

# Тяжёлое грузится лениво: здесь будут mediapipe, pynput, winsound и т.п.
LIB = types.SimpleNamespace(mp=None, Key=None, Button=None, keyboard=None, mouse=None, winsound=None,
                            FACE_REC_OK=False, face_recognition=None, OCR_OK=False, pytesseract=None,
                            TTS_OK=False, pyttsx3=None)

# ======================================================================
#  РИСОВАНИЕ: фон, текст, кнопки, боке
# ======================================================================
def make_bg(w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w * .5) / (w * .62)) ** 2 + ((yy - h * .42) / (h * .55)) ** 2)
    k = np.clip(1 - d, 0, 1) ** 1.7
    base = np.array(T["bg1"], np.float32)
    glow = np.array(T["bg2"], np.float32)
    img = base[None, None, :] + k[..., None] * (glow - base)
    vig = np.clip(1.08 - ((xx / w - .5) ** 2 + (yy / h - .5) ** 2) * 1.2, .55, 1)
    return np.clip(img * vig[..., None], 0, 255).astype(np.uint8)


def put_grad_text(img, text, org, scale, thick, c1, c2, glow=True, font=cv2.FONT_HERSHEY_SCRIPT_COMPLEX):
    """Текст с градиентом и мягким свечением."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.putText(mask, text, org, font, scale, 255, thick, cv2.LINE_AA)
    cols = np.where(mask.any(0))[0]
    if len(cols) == 0:
        return
    x0, x1 = cols[0], cols[-1]
    t = np.clip((np.arange(w, dtype=np.float32) - x0) / max(1, x1 - x0), 0, 1)[None, :, None]
    color = np.array(c1, np.float32) + (np.array(c2, np.float32) - np.array(c1, np.float32)) * t
    color = np.broadcast_to(color, (h, w, 3))
    m = (mask.astype(np.float32) / 255.0)[..., None]
    out = img.astype(np.float32)
    if glow:
        g = cv2.GaussianBlur(mask, (0, 0), 9).astype(np.float32)[..., None] / 255.0
        out += color * g * .55
    out = out * (1 - m) + color * m
    img[:] = np.clip(out, 0, 255).astype(np.uint8)


def put_c(img, text, cx, cy, scale, color, thick=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(img, text, (int(cx - tw / 2), int(cy + th / 2)), font, scale, color, thick, cv2.LINE_AA)


def put_spaced(img, text, cx, y, scale, color, gap=6, thick=1):
    widths = [cv2.getTextSize(c, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] for c in text]
    total = sum(widths) + gap * (len(text) - 1)
    x = cx - total / 2
    for c, w_ in zip(text, widths):
        cv2.putText(img, c, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
        x += w_ + gap


def rrect(img, x, y, w, h, r, color, thick=-1):
    r = int(min(r, h // 2, w // 2))
    if thick < 0:
        cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
        cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
        for cx_, cy_ in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
            cv2.circle(img, (cx_, cy_), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x + r, y), (x + w - r, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y + r), (x, y + h - r), color, thick, cv2.LINE_AA)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thick, cv2.LINE_AA)
        for (cx_, cy_), a0 in (((x + r, y + r), 180), ((x + w - r, y + r), 270),
                               ((x + w - r, y + h - r), 0), ((x + r, y + h - r), 90)):
            cv2.ellipse(img, (cx_, cy_), (r, r), 0, a0, a0 + 90, color, thick, cv2.LINE_AA)


def add_sprite(frame, sprite, cx, cy):
    sh, sw = sprite.shape[:2]
    x0, y0 = int(cx - sw // 2), int(cy - sh // 2)
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(frame.shape[1], x0 + sw), min(frame.shape[0], y0 + sh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    roi = frame[fy0:fy1, fx0:fx1]
    cv2.add(roi, sprite[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0], dst=roi)


def radial_sprite(r, color):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    k = np.clip(1 - np.sqrt(xx * xx + yy * yy) / r, 0, 1) ** 2
    return (k[..., None] * np.array(color, np.float32)).astype(np.uint8)


class Bokeh:
    """Лёгкие плавающие огоньки на фоне (дёшево: только маленькие спрайты)."""

    def __init__(self, w, h, n=16, seed=3):
        rs = np.random.RandomState(seed)
        self.w, self.h = w, h
        self.p = [(rs.rand() * w, rs.rand() * (h + 80), int(6 + rs.rand() * 20), 8 + rs.rand() * 22,
                   rs.rand() * 6.28, rs.rand()) for _ in range(n)]
        self.cache = {}

    def draw(self, frame, t, strength=1.0):
        for x, y0, r, spd, ph, c in self.p:
            y = (y0 - spd * t) % (self.h + 80) - 40
            a = .18 + .22 * (.5 + .5 * math.sin(ph + t * .9))
            key = (r, int(a * 40 * strength))
            sp = self.cache.get(key)
            if sp is None:
                col = _mix(T["accent1"], T["accent2"], c)
                sp = radial_sprite(r, [v * a * strength for v in col])
                self.cache[key] = sp
            add_sprite(frame, sp, x + 12 * math.sin(ph + t * .4), y)


# ======================================================================
#  КАМЕРА (отдельный поток — меньше задержка) и МОДЕЛИ (ленивая загрузка)
# ======================================================================
class Camera:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.seq = 0
        self.run = False
        self.lock = threading.Lock()
        self.ev = threading.Event()

    def open(self):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(CONFIG["camera_index"], backend)
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["camera_w"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["camera_h"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap, self.run = cap, True
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = f
                    self.seq += 1
                self.ev.set()
            else:
                time.sleep(0.01)

    def read(self, timeout=1.0):
        if not self.ev.wait(timeout):
            return False, None
        self.ev.clear()
        with self.lock:
            f = self.frame
        return (f is not None), f

    def release(self):
        self.run = False
        time.sleep(0.05)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass


def load_libs():
    """Тяжёлые импорты — выполняются в фоне, пока крутится заставка."""
    import mediapipe as mp
    LIB.mp = mp
    try:
        from pynput.keyboard import Controller as KC, Key
        from pynput.mouse import Controller as MC, Button
        LIB.Key, LIB.Button, LIB.keyboard, LIB.mouse = Key, Button, KC(), MC()
    except Exception as e:
        print("pynput недоступен:", e)
    try:
        import winsound
        LIB.winsound = winsound
    except Exception:
        LIB.winsound = None


def _f_hands():
    return LIB.mp.solutions.hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7,
                                        max_num_hands=2, model_complexity=CONFIG["hands_complexity"])


def _f_extras():
    try:
        import face_recognition
        LIB.face_recognition, LIB.FACE_REC_OK = face_recognition, True
    except Exception:
        LIB.FACE_REC_OK = False
    try:
        import pytesseract
        if os.path.exists(CONFIG["tesseract_path"]):
            pytesseract.pytesseract.tesseract_cmd = CONFIG["tesseract_path"]
        LIB.pytesseract, LIB.OCR_OK = pytesseract, True
    except Exception:
        LIB.OCR_OK = False
    try:
        import pyttsx3
        LIB.pyttsx3, LIB.TTS_OK = pyttsx3, True
    except Exception:
        LIB.TTS_OK = False
    return True


def _f_yolo():
    from ultralytics import YOLO
    return YOLO(CONFIG["yolo_model"])


FACTORY = {
    "hands": _f_hands,
    "pose": lambda: LIB.mp.solutions.pose.Pose(min_detection_confidence=0.5, model_complexity=0),
    "face_det": lambda: LIB.mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5),
    "face_mesh": lambda: LIB.mp.solutions.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5),
    "seg": lambda: LIB.mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0),
    "yolo": _f_yolo,
    "extras": _f_extras,
}
LABELS = {"hands": "hand tracking", "pose": "body pose", "face_det": "face detector", "face_mesh": "face mesh",
          "seg": "segmentation", "yolo": "YOLO objects", "extras": "face-id / OCR / voice"}


class Models:
    def __init__(self):
        self.o = {}
        self.lock = threading.Lock()

    def loaded(self, n):
        return n in self.o

    def get(self, n):
        if n in self.o:
            return self.o[n]
        with self.lock:
            if n not in self.o:
                self.o[n] = FACTORY[n]()
        return self.o[n]


models = Models()


class Progress:
    """Прогресс фоновой загрузки. begin() задаёт отрезок [a, b], внутри которого
    заставка плавно «подползает» к b, пока задача реально не завершится."""

    def __init__(self):
        self.frac, self.step, self.t_mark = 0.0, 0.0, time.time()
        self.label, self.err = "", None
        self.done = threading.Event()

    def begin(self, label, a, b):
        self.label, self.frac, self.step, self.t_mark = label, a, b, time.time()

    def finish(self, b):
        self.frac = self.step = b
        self.t_mark = time.time()

    def estimate(self):
        if self.step <= self.frac:
            return self.frac
        return self.frac + (self.step - self.frac) * .9 * (1 - math.exp(-(time.time() - self.t_mark) / 1.6))
# ======================================================================
#  ЦВЕТОК (программный 3D-рендер на numpy + cv2, без доп. библиотек)
# ======================================================================
def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _hsl_bgr(h, s, l):
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, float(np.clip(l, 0, 1)), float(np.clip(s, 0, 1)))
    return np.array([b, g, r], np.float32)


class Flower3D:
    # n, L, W, thC, thO, cC, cO, delay, span, Rb, r0, cup
    LAYERS = [
        (6, 1.00, .50, .30, 1.28, -.30, .38, .00, .62, .34, .10, .30),
        (7, .92, .48, .24, 1.10, -.32, .36, .07, .62, .29, .09, .32),
        (9, .82, .44, .18, .90, -.35, .32, .14, .62, .24, .08, .34),
        (10, .70, .40, .12, .70, -.38, .30, .21, .62, .19, .07, .36),
        (11, .58, .36, .08, .50, -.40, .26, .28, .62, .14, .06, .38),
        (8, .42, .32, .04, .28, -.40, .20, .36, .60, .09, .04, .40),
    ]
    LIGHT = np.array([-.4, .75, .55], np.float32) / np.linalg.norm([-.4, .75, .55])
    LIGHT2 = np.array([.65, .1, .5], np.float32) / np.linalg.norm([.65, .1, .5])

    def __init__(self, seed=7, hue=322.0, sat=1.0, detail=1):
        self.NU, self.NV = (13, 8) if detail >= 2 else (9, 5) if detail == 1 else (6, 4)
        NU, NV = self.NU, self.NV
        rs = np.random.RandomState(seed)
        pl = []
        for li, (n, L, W, thC, thO, cC, cO, dl, sp, Rb, r0, cup) in enumerate(self.LAYERS):
            off = li * 2.399
            for i in range(n):
                pl.append(dict(layer=li, phi=off + 2 * np.pi * i / n + (rs.rand() - .5) * .16,
                               L=L * (.95 + rs.rand() * .1), W=W * (.93 + rs.rand() * .14),
                               thC=thC + (rs.rand() - .5) * .05, thO=thO + (rs.rand() - .5) * .14,
                               cC=cC, cO=cO + (rs.rand() - .5) * .12, dl=dl + rs.rand() * .03, sp=sp,
                               Rb=Rb * (1 + (i % 2) * .035 + rs.rand() * .015), r0=r0, y0=li * .022,
                               cup=cup, aMax=np.pi / n * 1.3, ruf=rs.rand() * .8 + .2, ph=rs.rand() * 6,
                               green=0, nowrap=0))
        for k in range(5):  # чашелистики
            pl.append(dict(layer=0, phi=2 * np.pi * k / 5 + .3 + (rs.rand() - .5) * .1, L=.5, W=.2,
                           thC=.55, thO=1.95, cC=.1, cO=.3, dl=.04, sp=.85, Rb=.3, r0=.07, y0=-.03,
                           cup=.2, aMax=.5, ruf=0., ph=0., green=1, nowrap=1))
        self.P = len(pl)
        a = lambda k: np.array([p[k] for p in pl], np.float32)
        self.phi, self.L, self.W = a('phi'), a('L'), a('W')
        self.thC, self.thO, self.cC, self.cO = a('thC'), a('thO'), a('cC'), a('cO')
        self.dl, self.sp, self.Rb, self.r0, self.y0 = a('dl'), a('sp'), a('Rb'), a('r0'), a('y0')
        self.cup, self.aMax, self.ruf, self.ph = a('cup'), a('aMax'), a('ruf'), a('ph')
        self.layer, self.green, self.nowrap = a('layer'), a('green'), a('nowrap')

        self.u = np.linspace(0, 1, NU).astype(np.float32)
        self.v = np.linspace(-1, 1, NV).astype(np.float32)
        u = self.u
        self.SH = np.where(u < .62, .2 + .8 * np.sin(u / .62 * np.pi / 2),
                           np.sqrt(np.maximum(0, 1 - ((u - .62) / .38) ** 2))).astype(np.float32)
        self.ao_u = (.55 + .45 * _smooth(u / .55)).astype(np.float32)

        # цвета (BGR, 0..1) и прожилки
        uu = np.broadcast_to(u[:, None], (NU, NV))
        vv = np.broadcast_to(self.v[None, :], (NU, NV))
        lerp = lambda A, B, t: A + (B - A) * t[..., None]
        col = np.zeros((self.P, NU, NV, 3), np.float32)
        vein = np.ones((self.P, NU, NV), np.float32)
        lift = (1 - sat) * .22
        for i, p in enumerate(pl):
            if p['green']:
                col[i] = lerp(_hsl_bgr(112, .38, .26), _hsl_bgr(100, .42, .42), uu)
                continue
            ld = p['layer'] * .012
            pale = _hsl_bgr(hue + 10, .50 * sat, .95 + lift * .2 - ld)
            mdc = _hsl_bgr(hue, .56 * sat, .76 + lift - ld)
            deep = _hsl_bgr(hue - 6, .62 * sat, .58 + lift * 1.1 - ld * 2)
            c = np.where((uu < .28)[..., None], lerp(pale, mdc, _smooth(uu / .28)),
                         lerp(mdc, deep, _smooth((uu - .28) / .72) * .85))
            edge = np.abs(vv) ** 4 * .16 + _smooth((uu - .88) / .12) * .14
            col[i] = np.clip(c + (1 - c) * edge[..., None], 0, 1)
            vein[i] = 1 - .07 * np.sin(vv * 26) * (1 - uu)
        self.col, self.vein = col, vein

        # тычинки
        n = 26 if detail >= 1 else 14
        self.st_phi = rs.rand(n).astype(np.float32) * 2 * np.pi
        self.st_tilt = (.15 + rs.rand(n) * .75).astype(np.float32)
        self.st_len = (.26 + rs.rand(n) * .2).astype(np.float32)
        self.st_bend = (rs.rand(n) * .1).astype(np.float32)
        self.st_y0 = (.02 + rs.rand(n) * .03).astype(np.float32)

    # --- форма цветка при раскрытии b (0..1) ---
    def pose(self, b):
        NU, NV = self.NU, self.NV
        u, V = self.u, self.v[None, None, :]
        bk = _smooth((b - self.dl) / self.sp)
        t = np.where(self.nowrap > 0, 1.0, bk).astype(np.float32)
        th0 = self.thC + (self.thO - self.thC) * bk
        cv = self.cC + (self.cO - self.cC) * bk
        th = th0[:, None] + cv[:, None] * u[None, :] ** 1.6
        thm = .5 * (th[:, 1:] + th[:, :-1])
        du = 1.0 / (NU - 1)
        z = np.zeros((self.P, 1), np.float32)
        cr = self.r0[:, None] + np.concatenate([z, np.cumsum(np.sin(thm) * self.L[:, None] * du, 1)], 1)
        cy = self.y0[:, None] + np.concatenate([z, np.cumsum(np.cos(thm) * self.L[:, None] * du, 1)], 1)
        w = (self.W * self.L)[:, None] * self.SH[None, :]
        cup = self.cup[:, None, None] * w[:, :, None] * V ** 2 * (1 - .3 * bk)[:, None, None]
        ruf = (self.ruf[:, None, None] * np.sin(V * 3.1 + self.ph[:, None, None]) *
               (u ** 3)[None, :, None] * .07 * bk[:, None, None])
        off = cup + ruf
        R = cr[:, :, None] - off * np.cos(th)[:, :, None]
        Y = cy[:, :, None] + off * np.sin(th)[:, :, None]
        lat = V * w[:, :, None]
        cph, sph = np.cos(self.phi)[:, None, None], np.sin(self.phi)[:, None, None]
        ox, oz, oy = R * cph - lat * sph, R * sph + lat * cph, Y
        Rc = self.Rb[:, None] * (.25 + .75 * np.sin(np.pi * u ** .8))[None, :]
        yc = (self.y0[:, None] + u[None, :] * (self.L * .93)[:, None])[:, :, None]
        al = self.phi[:, None, None] + V * self.aMax[:, None, None] * self.SH[None, :, None]
        cx, cz = Rc[:, :, None] * np.cos(al), Rc[:, :, None] * np.sin(al)
        tt = t[:, None, None]
        return np.stack([cx + (ox - cx) * tt, yc + (oy - yc) * tt, cz + (oz - cz) * tt], -1), bk

    def _stamens(self, b):
        ts = float(_smooth((b - .25) / .7))
        tilt = .05 + (self.st_tilt - .05) * ts
        ln = self.st_len * (.7 + .3 * ts)
        r = np.sin(tilt) * ln + self.st_bend * ts
        tip = np.stack([r * np.cos(self.st_phi), self.st_y0 + np.cos(tilt) * ln * .98 + .01,
                        r * np.sin(self.st_phi)], -1)
        base = np.stack([np.zeros_like(r), self.st_y0, np.zeros_like(r)], -1)
        return base, tip

    # --- отрисовка в кадр (frame — BGR uint8), центр cx,cy, квадрат size×size ---
    def render(self, frame, cx, cy, size, bloom, spin, tilt=None, ss=2, smooth_px=1.4):
        bloom = float(np.clip(bloom, 0, 1))
        e2 = float(_smooth(bloom))
        if tilt is None:
            tilt = .10 + .82 * e2
        cyc = .44 - .28 * e2
        D = 3.7 + .9 * e2
        tf = 1.0 / np.tan(.55 / 2)
        S = int(size * ss)
        half = S / 2.0
        x0, y0 = int(cx - size // 2), int(cy - size // 2)
        H, W = frame.shape[:2]
        if x0 < 0 or y0 < 0 or x0 + size > W or y0 + size > H:
            return
        canvas = cv2.resize(frame[y0:y0 + size, x0:x0 + size], (S, S), interpolation=cv2.INTER_LINEAR)

        cs, sn, ct, st = np.cos(spin), np.sin(spin), np.cos(tilt), np.sin(tilt)
        M = (np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], np.float32) @
             np.array([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]], np.float32))
        off = np.array([0, cyc, 0], np.float32)
        P3, bk = self.pose(bloom)
        Pv = (P3 - off) @ M.T
        zc = D - Pv[..., 2]
        px = half + half * tf * Pv[..., 0] / zc
        py = half - half * tf * Pv[..., 1] / zc

        # нормали: по квадам -> в вершины
        a, b_, c, d = Pv[:, :-1, :-1], Pv[:, 1:, :-1], Pv[:, 1:, 1:], Pv[:, :-1, 1:]
        nq = np.cross(c - a, d - b_)
        N = np.zeros_like(Pv)
        N[:, :-1, :-1] += nq
        N[:, 1:, :-1] += nq
        N[:, :-1, 1:] += nq
        N[:, 1:, 1:] += nq
        N /= (np.linalg.norm(N, axis=-1, keepdims=True) + 1e-6)
        N *= np.where(N[..., 2:3] < 0, -1.0, 1.0)

        L1, L2 = self.LIGHT, self.LIGHT2
        nl = N @ L1
        diff = (np.clip(nl * .5 + .5, 0, 1)) ** 2
        tr = np.clip(-nl, 0, 1) ** 1.2
        ao = (self.ao_u[None, :, None] * np.where(self.green > 0, 1.0, 1 - .38 * (self.layer / 5.0) * (1 - bk))[:, None, None])
        ao = np.where((self.green > 0)[:, None, None], 1.0, ao)
        col = self.col * self.vein[..., None]
        out = col * ((.30 + .95 * diff) * ao)[..., None]
        out += col * np.array([.62, .55, 1.0], np.float32) * (tr * .35)[..., None]
        Hh = (L1 + np.array([0, 0, 1], np.float32))
        Hh /= np.linalg.norm(Hh)
        sp_ = np.clip(N @ Hh, 0, 1) ** 38 * .22 * (1 - self.green[:, None, None] * .5)
        fr = (1 - np.clip(N[..., 2], 0, 1)) ** 2.5
        out += sp_[..., None] + col * (fr * .35)[..., None] + (fr * .08)[..., None] * np.array([.95, .9, 1.0], np.float32)
        out += col * (np.clip(N @ L2, 0, 1) * .12)[..., None]
        out = (np.clip(out, 0, 1) ** .92) * 255.0
        qcol = ((out[:, :-1, :-1] + out[:, 1:, :-1] + out[:, 1:, 1:] + out[:, :-1, 1:]) * .25).reshape(-1, 3)
        qcol = qcol.astype(np.uint8).tolist()
        pts = np.stack([px, py], -1)
        quads = np.rint(np.stack([pts[:, :-1, :-1], pts[:, 1:, :-1], pts[:, 1:, 1:], pts[:, :-1, 1:]], axis=-2)
                        ).reshape(-1, 4, 2).astype(np.int32)
        zq = ((Pv[:, :-1, :-1, 2] + Pv[:, 1:, :-1, 2] + Pv[:, 1:, 1:, 2] + Pv[:, :-1, 1:, 2]) * .25).reshape(-1)
        Q = len(quads)

        # тычинки + пестик
        sb, stp = self._stamens(bloom)
        sbv, stv = (sb - off) @ M.T, (stp - off) @ M.T
        pist = (np.array([0, .09, 0], np.float32) - off) @ M.T
        def proj(p):
            z_ = D - p[..., 2]
            return half + half * tf * p[..., 0] / z_, half - half * tf * p[..., 1] / z_, z_
        sbx, sby, _ = proj(sbv)
        stx, sty, stz = proj(stv)
        pxx, pyy, pz = proj(pist)
        ns = len(stx)
        depth = np.concatenate([zq, stv[:, 2] + .02, [pist[2] + .02]])
        order = np.argsort(depth).tolist()
        rr = (.024 * half * tf / stz)
        rp = int(max(2, .06 * half * tf / pz))
        fill, circle, line = cv2.fillConvexPoly, cv2.circle, cv2.line
        for i in order:
            if i < Q:
                fill(canvas, quads[i], qcol[i])
            elif i < Q + ns:
                j = i - Q
                line(canvas, (int(sbx[j]), int(sby[j])), (int(stx[j]), int(sty[j])), (170, 215, 235), max(1, ss), cv2.LINE_AA)
                circle(canvas, (int(stx[j]), int(sty[j])), max(2, int(rr[j])), (24, 170, 244), -1, cv2.LINE_AA)
            else:
                circle(canvas, (int(pxx), int(pyy)), rp, (64, 191, 159), -1, cv2.LINE_AA)
        if smooth_px > 0:
            canvas = cv2.GaussianBlur(canvas, (0, 0), smooth_px * ss / 2.0)
        frame[y0:y0 + size, x0:x0 + size] = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)

# ======================================================================
#  СОСТОЯНИЕ
# ======================================================================
DANGEROUS = {"bear", "lion", "tiger", "wolf", "snake", "crocodile", "elephant"}
SAFE = {"person", "cat", "dog", "bird", "car", "bicycle", "chair"}

state = {"uploaded_face": None, "cooldown": 0, "bg_img": None}
smooth = {"x": 0, "y": 0}
alpha = 0.2
canvas = None
prev_pt = None
last_alarm_time = 0
menu_click = {"mode": None, "page": 0, "hover": None}
keyboard_text = ""
photo_mode = 0
trail_frame = None
pong_ball = {"x": 640, "y": 360, "dx": 15, "dy": 15, "score": 0}
ocr_text = ""
zoom_crop = None
pressed_keys = set()
security_state = {"is_tracking": False, "friendly_enc": None, "intruder_encs": [], "intruder_names": []}
mode_click = {"x": 0, "y": 0, "clicked": False}
current_mode_window = {"name": None, "w": MODE_W, "h": MODE_H}
det_state = {"idx": 0, "last": []}
sec_state = {"idx": 0, "faces": []}
cam = Camera()

# какие модели нужны режиму (грузятся лениво, при первом входе)
NEEDS = {1: ["hands"], 2: ["yolo"], 3: ["face_det"], 4: ["hands"], 5: ["hands"], 6: ["hands"], 7: ["pose"],
         8: ["extras"], 9: ["pose"], 10: ["face_mesh"], 11: ["hands"], 12: ["hands"], 13: ["seg"], 14: ["hands"],
         15: ["face_mesh"], 16: ["hands"], 17: ["face_mesh"], 18: ["yolo"], 19: ["hands"], 20: [], 21: ["extras"],
         22: ["hands"], 23: [], 24: ["hands"], 25: ["seg"], 26: ["face_det"], 27: ["hands"]}
HANDS_MODES = {m for m, n in NEEDS.items() if "hands" in n}


# ======================================================================
#  ХЕЛПЕРЫ
# ======================================================================
def press_key(k):
    if LIB.keyboard is not None and k not in pressed_keys:
        LIB.keyboard.press(k)
        pressed_keys.add(k)


def release_all():
    for k in list(pressed_keys):
        try:
            LIB.keyboard.release(k)
        except Exception:
            pass
    pressed_keys.clear()


def tap(key):
    try:
        LIB.keyboard.tap(key)
    except Exception:
        pass


def pick_image():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        print("tkinter недоступен — выбор файла невозможен")
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askopenfilename(parent=root, title="Choose image", filetypes=[("Images", "*.jpg *.jpeg *.png")])
    root.destroy()
    if path:
        # cv2.imread не любит кириллицу в путях — читаем через numpy
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is not None:
            if img.shape[0] > 800:
                scale = 800 / img.shape[0]
                img = cv2.resize(img, None, fx=scale, fy=scale)
            return img
    return None


_tts_lock = threading.Lock()


def speak(text):
    if not LIB.TTS_OK:
        return

    def run():
        with _tts_lock:
            try:
                eng = LIB.pyttsx3.init()
                eng.say(text)
                eng.runAndWait()
            except Exception:
                pass
    threading.Thread(target=run, daemon=True).start()


def beep(freq, dur_ms):
    """Beep в отдельном потоке — больше не подвешивает кадр."""
    ws = LIB.winsound
    if ws is None:
        return
    threading.Thread(target=lambda: ws.Beep(int(freq), int(dur_ms)), daemon=True).start()


_snd_cache = {}


def play_sound(freq, duration=0.1):
    ws = LIB.winsound
    if ws is None:
        return
    key = max(100, int(freq // 10) * 10)
    data = _snd_cache.get(key)
    if data is None:
        sr = 22050
        t = np.arange(int(sr * duration)) / sr
        wav = (np.sin(2 * np.pi * key * t) * 32767 * .6).astype('<i2')
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(wav.tobytes())
        data = _snd_cache[key] = buf.getvalue()
    try:
        ws.PlaySound(data, ws.SND_MEMORY | ws.SND_ASYNC)
    except Exception:
        pass


def fingers_up(hlm):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    f = [1 if hlm.landmark[4].x < hlm.landmark[3].x else 0]
    for tip, pip in zip(tips[1:], pips[1:]):
        f.append(1 if hlm.landmark[tip].y < hlm.landmark[pip].y else 0)
    return f


def reset_runtime():
    global canvas, prev_pt, last_alarm_time, keyboard_text, photo_mode, trail_frame, pong_ball, ocr_text, zoom_crop
    smooth["x"] = 0
    smooth["y"] = 0
    canvas = None
    prev_pt = None
    last_alarm_time = 0
    keyboard_text = ""
    photo_mode = 0
    trail_frame = None
    pong_ball = {"x": 640, "y": 360, "dx": 15, "dy": 15, "score": 0}
    ocr_text = ""
    zoom_crop = None
    state["cooldown"] = 0
    security_state["is_tracking"] = False
    mode_click["clicked"] = False
    det_state.update(idx=0, last=[])
    sec_state.update(idx=0, faces=[])
    release_all()


def load_intruders():
    encs, names = [], []
    folder = "faces"
    if not os.path.exists(folder):
        os.makedirs(folder)
        return encs, names
    fr = LIB.face_recognition
    for f in os.listdir(folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            try:
                img = fr.load_image_file(os.path.join(folder, f))
                if img.shape[0] > 800:
                    scale = 800 / img.shape[0]
                    img = cv2.resize(img, None, fx=scale, fy=scale)
                face_encs = fr.face_encodings(img)
                if face_encs:
                    encs.append(face_encs[0])
                    names.append(f)
            except Exception:
                pass
    return encs, names


def detect(small, every):
    """YOLO не на каждом кадре: результат переиспользуется между запусками."""
    det_state["idx"] += 1
    if every <= 1 or (det_state["idx"] - 1) % every == 0:
        model = models.get("yolo")
        res = model(small, verbose=False, imgsz=CONFIG["yolo_imgsz"])[0]
        out = []
        for box in res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            out.append((model.names[int(box.cls[0])], float(box.conf[0]), x1, y1, x2, y2))
        det_state["last"] = out
    return det_state["last"]


def _window_to_canvas(name, x, y, cw, ch):
    try:
        rect = cv2.getWindowImageRect(name)
        ww, wh = rect[2], rect[3]
        if ww > 0 and wh > 0:
            return int(x * cw / ww), int(y * ch / wh)
    except Exception:
        pass
    return x, y


def on_mode_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        wname = current_mode_window["name"]
        if wname:
            x, y = _window_to_canvas(wname, x, y, MODE_W, MODE_H)
        mode_click["x"], mode_click["y"], mode_click["clicked"] = x, y, True


# ======================================================================
#  РЕЖИМЫ 1-27
# ======================================================================
def m1_wasd(small, disp, hlm):
    h, w = small.shape[:2]
    cx, cy = w // 2, h // 2
    thr = 100
    sx, sy = MODE_W / w, MODE_H / h
    cv2.rectangle(disp, (int(cx * sx) - 200, int(cy * sy) - 200), (int(cx * sx) + 200, int(cy * sy) + 200), (100, 100, 100), 2)
    if hlm:
        lm = hlm.landmark[9]
        rx, ry = lm.x * w, lm.y * h
        smooth["x"] = alpha * rx + (1 - alpha) * smooth["x"] if smooth["x"] else rx
        smooth["y"] = alpha * ry + (1 - alpha) * smooth["y"] if smooth["y"] else ry
        px, py = int(smooth["x"]), int(smooth["y"])
        cv2.circle(disp, (int(px * sx), int(py * sy)), 15, (0, 255, 0), -1)
        ddx, ddy = px - cx, py - cy
        release_all()
        if abs(ddx) > thr or abs(ddy) > thr:
            if abs(ddx) > abs(ddy):
                if ddx < -thr: press_key('a')
                elif ddx > thr: press_key('d')
            else:
                if ddy < -thr: press_key('w')
                elif ddy > thr: press_key('s')
        cv2.putText(disp, " ".join(k.upper() for k in pressed_keys), (50, MODE_H - 90), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    else:
        release_all()
        smooth["x"], smooth["y"] = 0, 0


def m2_danger(small, disp):
    sx, sy = MODE_W / small.shape[1], MODE_H / small.shape[0]
    for name, conf, x1, y1, x2, y2 in detect(small, CONFIG["yolo_every"]):
        c = (0, 0, 255) if name in DANGEROUS else (0, 255, 0) if name in SAFE else (0, 255, 255)
        cv2.rectangle(disp, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), c, 3)
        cv2.putText(disp, f"{name} {conf:.2f}", (int(x1 * sx), max(int(y1 * sy) - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)


def m3_face(small, disp):
    if state["uploaded_face"] is None:
        return
    res = models.get("face_det").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if not res.detections:
        return
    h, w = small.shape[:2]
    for det in res.detections:
        b = det.location_data.relative_bounding_box
        x, y = int(b.xmin * w), int(b.ymin * h)
        bw, bh = int(b.width * w), int(b.height * h)
        off = int(bh * 0.15)
        X1, Y1, X2, Y2 = max(0, x - off), max(0, y - off), min(w, x + bw + off), min(h, y + bh + off)
        if X2 > X1 and Y2 > Y1:
            try:
                f_img = cv2.resize(state["uploaded_face"], (X2 - X1, Y2 - Y1))
                mask = np.zeros(f_img.shape[:2], np.uint8)
                cv2.ellipse(mask, ((X2 - X1) // 2, (Y2 - Y1) // 2), ((X2 - X1) // 2, (Y2 - Y1) // 2), 0, 0, 360, 255, -1)
                roi = small[Y1:Y2, X1:X2]
                small[Y1:Y2, X1:X2] = np.where(mask[..., None] == 255, f_img, roi)
            except Exception:
                pass
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m4_mouse(small, disp, hlm):
    h, w = small.shape[:2]
    sx, sy = MODE_W / w, MODE_H / h
    if hlm:
        ix, iy = int(hlm.landmark[8].x * w), int(hlm.landmark[8].y * h)
        tx, ty = int(hlm.landmark[4].x * w), int(hlm.landmark[4].y * h)
        try:
            LIB.mouse.position = (int((1 - ix / w) * SCREEN_W), int((iy / h) * SCREEN_H))
        except Exception:
            pass
        if math.hypot(tx - ix, ty - iy) < 40 and state["cooldown"] == 0:
            try:
                LIB.mouse.click(LIB.Button.left)
            except Exception:
                pass
            state["cooldown"] = 15
            cv2.circle(disp, (int(ix * sx), int(iy * sy)), 30, (0, 0, 255), -1)
        else:
            cv2.circle(disp, (int(ix * sx), int(iy * sy)), 10, (0, 255, 0), -1)


def m5_draw(small, disp, hlm):
    global canvas, prev_pt
    if canvas is None:
        canvas = np.zeros((MODE_H, MODE_W, 3), dtype=np.uint8)
    if hlm:
        f = fingers_up(hlm)
        ix, iy = int(hlm.landmark[8].x * MODE_W), int(hlm.landmark[8].y * MODE_H)
        if sum(f) == 5:
            canvas = np.zeros((MODE_H, MODE_W, 3), dtype=np.uint8)
            prev_pt = None
            cv2.putText(disp, "CLEAR!", (MODE_W // 2 - 150, MODE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        elif f == [0, 1, 0, 0, 0]:
            if prev_pt is None:
                prev_pt = (ix, iy)
            cv2.line(canvas, prev_pt, (ix, iy), (0, 255, 0), 8)
            prev_pt = (ix, iy)
        else:
            prev_pt = None
        cv2.circle(disp, (ix, iy), 10, (0, 255, 255), -1)
    disp[:] = cv2.addWeighted(disp, 1, canvas, 0.8, 0)


def m6_media(small, disp, hlm):
    h, w = small.shape[:2]
    if hlm:
        ix, iy = int(hlm.landmark[8].x * w), int(hlm.landmark[8].y * h)
        tx, ty = int(hlm.landmark[4].x * w), int(hlm.landmark[4].y * h)
        if iy < h // 3:
            cv2.putText(disp, "VOL UP", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            if state["cooldown"] == 0:
                tap(LIB.Key.media_volume_up); state["cooldown"] = 5
        elif iy > 2 * h // 3:
            cv2.putText(disp, "VOL DOWN", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            if state["cooldown"] == 0:
                tap(LIB.Key.media_volume_down); state["cooldown"] = 5
        if math.hypot(tx - ix, ty - iy) < 40 and state["cooldown"] == 0:
            cv2.putText(disp, "PAUSE/PLAY", (50, MODE_H - 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)
            tap(LIB.Key.media_play_pause)
            state["cooldown"] = 30


def m7_posture(small, disp):
    res = models.get("pose").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks:
        nose = res.pose_landmarks.landmark[0]
        ls, rs = res.pose_landmarks.landmark[11], res.pose_landmarks.landmark[12]
        if (ls.y + rs.y) / 2 - nose.y < 0.15:
            cv2.putText(disp, "SIT STRAIGHT!", (MODE_W // 2 - 250, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
            cv2.rectangle(disp, (0, 0), (MODE_W, MODE_H), (0, 0, 255), 10)
        else:
            cv2.putText(disp, "POSTURE OK", (MODE_W // 2 - 180, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m8_security(small, disp):
    global last_alarm_time
    btn_f = (50, 150, 250, 60)
    btn_s = (320, 150, 200, 60)
    cv2.rectangle(disp, (btn_f[0], btn_f[1]), (btn_f[0] + btn_f[2], btn_f[1] + btn_f[3]), (200, 150, 0), -1)
    cv2.putText(disp, "VYBRAT LICO", (btn_f[0] + 10, btn_f[1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    s_color = (0, 0, 200) if security_state["is_tracking"] else (0, 200, 0)
    cv2.rectangle(disp, (btn_s[0], btn_s[1]), (btn_s[0] + btn_s[2], btn_s[1] + btn_s[3]), s_color, -1)
    cv2.putText(disp, "STOP" if security_state["is_tracking"] else "START", (btn_s[0] + 70, btn_s[1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if security_state["friendly_enc"] is not None:
        cv2.putText(disp, "Friendly face: LOADED", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(disp, "Friendly face: NOT SELECTED", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if security_state["is_tracking"]:
        cv2.putText(disp, f"TRACKING ON (Enemies: {len(security_state['intruder_encs'])})", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if mode_click["clicked"]:
        mx, my = mode_click["x"], mode_click["y"]
        mode_click["clicked"] = False
        if btn_f[0] < mx < btn_f[0] + btn_f[2] and btn_f[1] < my < btn_f[1] + btn_f[3]:
            img = pick_image()
            if img is not None and LIB.FACE_REC_OK:
                try:
                    encs = LIB.face_recognition.face_encodings(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    if encs:
                        security_state["friendly_enc"] = encs[0]
                except Exception:
                    pass
        if btn_s[0] < mx < btn_s[0] + btn_s[2] and btn_s[1] < my < btn_s[1] + btn_s[3]:
            security_state["is_tracking"] = not security_state["is_tracking"]
            sec_state["faces"] = []
            if security_state["is_tracking"] and LIB.FACE_REC_OK:
                security_state["intruder_encs"], security_state["intruder_names"] = load_intruders()

    if not security_state["is_tracking"]:
        return
    if LIB.FACE_REC_OK:
        fr = LIB.face_recognition
        sec_state["idx"] += 1
        if (sec_state["idx"] - 1) % max(1, CONFIG["face_every"]) == 0:   # тяжёлое — не каждый кадр
            try:
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                face_locs = fr.face_locations(rgb_small, number_of_times_to_upsample=0, model="hog")
                face_encs = fr.face_encodings(rgb_small, face_locs)
                sx, sy = MODE_W / small.shape[1], MODE_H / small.shape[0]
                faces = []
                for (top, right, bottom, left), enc in zip(face_locs, face_encs):
                    name, color = "Unknown", (0, 255, 255)
                    if security_state["friendly_enc"] is not None:
                        if fr.face_distance([security_state["friendly_enc"]], enc)[0] < 0.5:
                            name, color = "FRIENDLY", (0, 255, 0)
                    if name != "FRIENDLY" and security_state["intruder_encs"]:
                        dists = fr.face_distance(security_state["intruder_encs"], enc)
                        if dists[np.argmin(dists)] < 0.5:
                            name, color = "ENEMY", (0, 0, 255)
                            if time.time() - last_alarm_time > 3:
                                last_alarm_time = time.time()
                                beep(2500, 500)
                                cv2.imwrite(f"enemy_{int(time.time())}.jpg", disp)
                    faces.append((int(left * sx), int(top * sy), int(right * sx), int(bottom * sy), name, color))
                sec_state["faces"] = faces
            except Exception:
                pass
        for X1, Y1, X2, Y2, name, color in sec_state["faces"]:
            cv2.rectangle(disp, (X1, Y1), (X2, Y2), color, 3)
            cv2.putText(disp, name, (X1, max(Y1 - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    else:
        sx, sy = MODE_W / small.shape[1], MODE_H / small.shape[0]
        for name, conf, x1, y1, x2, y2 in detect(small, CONFIG["yolo_every"]):
            if name == "person" and conf > 0.5:
                cv2.rectangle(disp, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (0, 0, 255), 3)
                cv2.putText(disp, "PERSON!", (int(x1 * sx), max(int(y1 * sy) - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def m9_fitness(small, disp):
    res = models.get("pose").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks:
        hip, knee, ankle = (res.pose_landmarks.landmark[i] for i in (23, 25, 27))
        try:
            angle = abs(math.degrees(math.atan2(ankle.y - knee.y, ankle.x - knee.x) - math.atan2(hip.y - knee.y, hip.x - knee.x)))
            if angle > 180:
                angle = 360 - angle
            cv2.putText(disp, f"Knee angle: {int(angle)}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            if angle < 90:
                cv2.putText(disp, "SQUAT!", (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
        except Exception:
            pass
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m10_emotions(small, disp):
    res = models.get("face_mesh").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        if math.hypot(lm[61].x - lm[291].x, lm[61].y - lm[291].y) > 0.08:
            cv2.putText(disp, "SMILE :)", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
        else:
            cv2.putText(disp, "SAD :(", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m11_keyboard(small, disp, hlm):
    global keyboard_text
    keys = "1234567890QWERTYUIOPASDFGHJKLZXCVBNM"
    bx, by, bw, bh = 50, 150, 70, 70
    if hlm:
        ix, iy = int(hlm.landmark[8].x * MODE_W), int(hlm.landmark[8].y * MODE_H)
        tx, ty = int(hlm.landmark[4].x * MODE_W), int(hlm.landmark[4].y * MODE_H)
        cv2.circle(disp, (ix, iy), 10, (0, 255, 255), -1)
        for i, char in enumerate(keys):
            cx = bx + (i % 11) * (bw + 5)
            cy = by + (i // 11) * (bh + 5)
            if cx < ix < cx + bw and cy < iy < cy + bh:
                cv2.rectangle(disp, (cx, cy), (cx + bw, cy + bh), (0, 255, 255), -1)
                if math.hypot(tx - ix, ty - iy) < 40 and state["cooldown"] == 0:
                    keyboard_text += char
                    state["cooldown"] = 15
            else:
                cv2.rectangle(disp, (cx, cy), (cx + bw, cy + bh), (50, 50, 50), -1)
            cv2.rectangle(disp, (cx, cy), (cx + bw, cy + bh), (255, 255, 255), 2)
            cv2.putText(disp, char, (cx + 20, cy + 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.rectangle(disp, (50, 50), (MODE_W - 50, 120), (20, 20, 20), -1)
    cv2.putText(disp, keyboard_text[-40:], (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)


def m12_ruler(small, disp, hands_lms):
    if hands_lms and len(hands_lms) == 2:
        p1, p2 = hands_lms[0].landmark[8], hands_lms[1].landmark[8]
        x1, y1, x2, y2 = int(p1.x * MODE_W), int(p1.y * MODE_H), int(p2.x * MODE_W), int(p2.y * MODE_H)
        dist = math.hypot(x2 - x1, y2 - y1)
        cv2.line(disp, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.circle(disp, (x1, y1), 10, (0, 0, 255), -1)
        cv2.circle(disp, (x2, y2), 10, (0, 0, 255), -1)
        cv2.putText(disp, f"{int(dist)} px", ((x1 + x2) // 2, (y1 + y2) // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)


def m13_blur(small, disp):
    mask = models.get("seg").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).segmentation_mask
    bg = cv2.GaussianBlur(small, (55, 55), 0)
    disp[:] = cv2.resize(np.where(mask[..., None] > 0.1, small, bg), (MODE_W, MODE_H))


def m14_photo(small, disp, hlm):
    global photo_mode
    if hlm and fingers_up(hlm) == [0, 1, 1, 0, 0]:
        cv2.putText(disp, "SNAPSHOT!", (MODE_W // 2 - 150, MODE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)
        if photo_mode == 0:
            cv2.imwrite(f"photo_{int(time.time())}.jpg", disp)
            photo_mode = 30
    if photo_mode > 0:
        photo_mode -= 1


def m15_antisleep(small, disp):
    res = models.get("face_mesh").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        try:
            v1 = math.hypot(lm[385].x - lm[380].x, lm[385].y - lm[380].y)
            v2 = math.hypot(lm[387].x - lm[373].x, lm[387].y - lm[373].y)
            h1 = math.hypot(lm[362].x - lm[263].x, lm[362].y - lm[263].y)
            ear = (v1 + v2) / (2.0 * h1) if h1 > 0 else 1
            if ear < 0.2:
                cv2.putText(disp, "WAKE UP!", (MODE_W // 2 - 200, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 6)
                if state["cooldown"] == 0:
                    beep(1500, 500)
                    state["cooldown"] = 20
        except Exception:
            pass
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m16_gamepad(small, disp, hlm):
    if hlm:
        lm = hlm.landmark[9]
        dx, dy = lm.x - 0.5, lm.y - 0.5
        release_all()
        if dx < -0.15: press_key('a')
        elif dx > 0.15: press_key('d')
        if dy < -0.15: press_key('w')
        elif dy > 0.15: press_key('s')
        cv2.putText(disp, " ".join(k.upper() for k in pressed_keys), (50, MODE_H - 90), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 5)
    else:
        release_all()


def m17_arglasses(small, disp):
    res = models.get("face_mesh").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0].landmark
        lx, ly = int(lm[33].x * MODE_W), int(lm[33].y * MODE_H)
        rx, ry = int(lm[263].x * MODE_W), int(lm[263].y * MODE_H)
        cv2.line(disp, (lx, ly), (rx, ry), (0, 0, 0), 5)
        cv2.circle(disp, (lx, ly), 20, (0, 0, 0), 3)
        cv2.circle(disp, (rx, ry), 20, (0, 0, 0), 3)


def m18_scanner(small, disp):
    counts = {}
    for name, *_ in detect(small, CONFIG["yolo_every"]):
        counts[name] = counts.get(name, 0) + 1
    y = 50
    cv2.putText(disp, "FOUND:", (50, y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    for name, count in counts.items():
        y += 40
        cv2.putText(disp, f"- {name}: {count}", (70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def m19_theremin(small, disp, hlm):
    if hlm:
        ix, iy = hlm.landmark[8].x, hlm.landmark[8].y
        tx, ty = hlm.landmark[4].x, hlm.landmark[4].y
        freq = int(200 + math.hypot(tx - ix, ty - iy) * 2000)
        if state["cooldown"] == 0:
            play_sound(freq)
            state["cooldown"] = 5
        cv2.putText(disp, f"Freq: {freq} Hz", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)


def m20_color(small, disp):
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 100), (10, 255, 255)), cv2.inRange(hsv, (160, 100, 100), (180, 255, 255)))
    disp[:] = cv2.resize(cv2.bitwise_and(small, small, mask=mask), (MODE_W, MODE_H))


def m21_ocr(small, disp):
    cv2.rectangle(disp, (MODE_W // 2 - 250, MODE_H // 2 - 150), (MODE_W // 2 + 250, MODE_H // 2 + 150), (0, 255, 0), 2)
    cv2.putText(disp, "PRESS 'O' TO SCAN", (MODE_W // 2 - 150, MODE_H // 2 - 170), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if ocr_text:
        cv2.rectangle(disp, (0, MODE_H - 120), (MODE_W, MODE_H), (0, 0, 0), -1)
        cv2.putText(disp, ocr_text[:60], (20, MODE_H - 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.putText(disp, ocr_text[60:120], (20, MODE_H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)


def m22_autozoom(small, disp, hlm):
    global zoom_crop
    if hlm:
        cx, cy = int(hlm.landmark[9].x * small.shape[1]), int(hlm.landmark[9].y * small.shape[0])
        if zoom_crop is None:
            zoom_crop = [cx, cy]
        else:
            zoom_crop[0] = int(zoom_crop[0] * 0.9 + cx * 0.1)
            zoom_crop[1] = int(zoom_crop[1] * 0.9 + cy * 0.1)
        zx, zy = zoom_crop
        crop = small[max(0, zy - 120):min(small.shape[0], zy + 120), max(0, zx - 160):min(small.shape[1], zx + 160)]
        if crop.size > 0:
            disp[:] = cv2.resize(crop, (MODE_W, MODE_H))
    else:
        cv2.putText(disp, "Show hand to zoom", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


def m23_ghost(small, disp):
    global trail_frame
    if trail_frame is None:
        trail_frame = disp.astype(np.float32)      # было uint8 -> accumulateWeighted падал
    cv2.accumulateWeighted(disp, trail_frame, 0.1)
    disp[:] = cv2.convertScaleAbs(trail_frame)


def m24_pong(small, disp, hlm):
    global pong_ball
    if hlm:
        py = int(hlm.landmark[9].y * MODE_H)
        cv2.rectangle(disp, (30, py - 60), (50, py + 60), (0, 255, 0), -1)
        if pong_ball["x"] - 15 < 50 and py - 60 < pong_ball["y"] < py + 60:
            pong_ball["dx"] = abs(pong_ball["dx"])
            pong_ball["score"] += 1
    pong_ball["x"] += pong_ball["dx"]
    pong_ball["y"] += pong_ball["dy"]
    if pong_ball["y"] < 15 or pong_ball["y"] > MODE_H - 15: pong_ball["dy"] *= -1
    if pong_ball["x"] > MODE_W - 15: pong_ball["dx"] *= -1
    if pong_ball["x"] < 0:
        pong_ball["x"], pong_ball["y"], pong_ball["score"] = MODE_W // 2, MODE_H // 2, 0
    cv2.circle(disp, (pong_ball["x"], pong_ball["y"]), 15, (0, 0, 255), -1)
    cv2.putText(disp, f"SCORE: {pong_ball['score']}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)


def m25_bg_replace(small, disp):
    mask = models.get("seg").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).segmentation_mask
    if state["bg_img"] is None:
        bg = np.zeros_like(small)
        bg[:] = (50, 20, 20)
        for i in range(0, small.shape[1], 50):
            cv2.line(bg, (i, 0), (i, small.shape[0]), (80, 40, 40), 1)
    else:
        bg = cv2.resize(state["bg_img"], (small.shape[1], small.shape[0]))
    disp[:] = cv2.resize(np.where(mask[..., None] > 0.1, small, bg), (MODE_W, MODE_H))
    if mode_click["clicked"]:
        mode_click["clicked"] = False
        if mode_click["x"] < 300 and mode_click["y"] < 80:
            img = pick_image()
            if img is not None:
                state["bg_img"] = img
    cv2.rectangle(disp, (10, 10), (300, 70), (0, 150, 0), -1)
    cv2.putText(disp, "LOAD BACKGROUND", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def m26_anonymize(small, disp):
    res = models.get("face_det").process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if res.detections:
        h, w = small.shape[:2]
        for det in res.detections:
            b = det.location_data.relative_bounding_box
            x, y = int(b.xmin * w), int(b.ymin * h)
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + int(b.width * w)), min(h, y + int(b.height * h))
            if x2 > x1 and y2 > y1:
                small[y1:y2, x1:x2] = cv2.GaussianBlur(small[y1:y2, x1:x2], (55, 55), 0)
    disp[:] = cv2.resize(small, (MODE_W, MODE_H))


def m27_pet(small, disp, hlm):
    if hlm:
        px, py = int(hlm.landmark[8].x * MODE_W), int(hlm.landmark[8].y * MODE_H)
        cv2.circle(disp, (px, py), 40, (0, 150, 255), -1)
        cv2.circle(disp, (px - 20, py - 10), 5, (0, 0, 0), -1)
        cv2.circle(disp, (px + 20, py - 10), 5, (0, 0, 0), -1)
        cv2.ellipse(disp, (px, py + 10), (15, 8), 0, 0, 180, (0, 0, 0), 2)
        cv2.circle(disp, (px - 30, py - 35), 15, (0, 150, 255), -1)
        cv2.circle(disp, (px + 30, py - 35), 15, (0, 150, 255), -1)
        cv2.putText(disp, "MEOW!", (px - 30, py - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


# ======================================================================
#  МЕНЮ
# ======================================================================
MODES = [
    "1. Upravlenie (WASD)", "2. Opasnost (YOLO)", "3. Zamena lica", "4. Vozdushnaya mysh", "5. Risovalka",
    "6. Muzyka (gesty)", "7. Osanka", "8. Ohrana (raspoznavanie)", "9. Fitnes (prisedaniya)", "10. Emocii",
    "11. Klaviatura", "12. Linejka", "13. Razmytie fona", "14. Fotobudka", "15. Anti-son",
    "16. Dzhojstik", "17. AR-ochki", "18. Skaner predmetov", "19. Termenvoks", "20. Detektor cveta",
    "21. OCR (Tekst v golos)", "22. Umnyj krop (Zum)", "23. Efekt Prizrak", "24. Igra Ping-Pong", "25. Zamena fona",
    "26. Anonimajzer lic", "27. Virtuallnyj pitomec",
]
PAGES = (len(MODES) + 4) // 5


def get_menu_buttons():
    page = menu_click["page"]
    start = page * 5
    b = {}
    for i in range(5):
        idx = start + i
        if idx < len(MODES):
            b[idx + 1] = (50, 130 + i * 95, 700, 75, MODES[idx])
    b["prev"] = (50, 630, 200, 70, "< NAZAD")
    b["next"] = (270, 630, 200, 70, "VPEREED >")
    b["exit"] = (750, 630, 200, 70, "VYHOD")
    return b


def _hit(x, y):
    for key, (bx, by, bw, bh, _) in get_menu_buttons().items():
        if bx < x < bx + bw and by < y < by + bh:
            return key
    return None


def on_menu_event(event, x, y, flags, param):
    if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
        return
    x, y = _window_to_canvas(WIN, x, y, MENU_W, MENU_H)
    key = _hit(x, y)
    if event == cv2.EVENT_MOUSEMOVE:
        menu_click["hover"] = key
        return
    if key is None:
        return
    if key == "prev":
        menu_click["page"] = max(0, menu_click["page"] - 1)
    elif key == "next":
        menu_click["page"] = min(PAGES - 1, menu_click["page"] + 1)
    elif key == "exit":
        menu_click["mode"] = 99
    else:
        menu_click["mode"] = key


_ST = {}


def _text_w(text, font, scale, thick):
    return cv2.getTextSize(text, font, scale, thick)[0][0]


def menu_bg():
    if "menu" not in _ST:
        bg = make_bg(MENU_W, MENU_H)
        put_grad_text(bg, CONFIG["title"], (46, 82), 2.3, 3, T["accent1"], T["accent2"])
        cv2.putText(bg, "27 modes  -  gestures / AI / camera", (54, 112), cv2.FONT_HERSHEY_SIMPLEX, .6, T["muted"], 1, cv2.LINE_AA)
        rrect(bg, 770, 120, 205, 480, 26, T["panel"])
        rrect(bg, 770, 120, 205, 480, 26, _mix(T["panel_hi"], T["accent2"], .3), 1)
        for i, line in enumerate(("ESC  - exit", "<  >  - pages", "F    - fullscreen")):
            cv2.putText(bg, line, (790, 520 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, .5, T["muted"], 1, cv2.LINE_AA)
        _ST["menu"] = bg
    return _ST["menu"]


_menu_flower = None


def render_menu(t):
    global _menu_flower
    img = menu_bg().copy()
    if CONFIG["menu_flower"]:
        if _menu_flower is None:
            _menu_flower = Flower3D(seed=CONFIG["flower_seed"], hue=CONFIG["flower_hue"], detail=CONFIG["menu_flower_detail"])
        _menu_flower.render(img, 872, 262, 190, 1.0, t * .55)
    for i in range(PAGES):
        c = T["accent1"] if i == menu_click["page"] else _mix(T["panel_hi"], T["muted"], .35)
        cv2.circle(img, (872 + int((i - (PAGES - 1) / 2) * 22), 420), 5 if i == menu_click["page"] else 4, c, -1, cv2.LINE_AA)
    put_c(img, f"page {menu_click['page'] + 1} / {PAGES}", 872, 452, .55, T["muted"])
    hov = menu_click.get("hover")
    for key, (x, y, w, h, label) in get_menu_buttons().items():
        is_h = hov == key
        if isinstance(key, int):
            rrect(img, x, y, w, h, 20, T["panel_hi"] if is_h else T["panel"])
            rrect(img, x, y, w, h, 20, T["accent1"] if is_h else _mix(T["panel_hi"], T["accent2"], .3), 2 if is_h else 1)
            col = _mix(T["accent1"], T["accent2"], ((key - 1) % 5) / 4.0)
            cv2.circle(img, (x + 42, y + h // 2), 24, col, -1, cv2.LINE_AA)
            put_c(img, str(key), x + 42, y + h // 2, .75, T["dark"], 2)
            txt = label.split('. ', 1)[1] if '. ' in label else label
            cv2.putText(img, txt, (x + 86, y + h // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, .95, T["text"], 2, cv2.LINE_AA)
        elif key == "exit":
            rrect(img, x, y, w, h, 28, _mix(T["panel"], T["danger"], .65 if is_h else .4))
            put_c(img, label, x + w // 2, y + h // 2, .8, T["text"], 2)
        else:
            rrect(img, x, y, w, h, 28, T["panel_hi"] if is_h else T["panel"])
            rrect(img, x, y, w, h, 28, T["accent1"] if is_h else _mix(T["panel_hi"], T["accent2"], .3), 1)
            put_c(img, label, x + w // 2, y + h // 2, .8, T["text"], 2)
    return img


# ======================================================================
#  ЗАСТАВКА (цветок раскрывается и вращается, пока идёт реальная загрузка)
# ======================================================================
def splash_bg():
    if "splash" not in _ST:
        bg = make_bg(MENU_W, MENU_H)
        font, sc, th = cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 3.0, 4
        tw = _text_w(CONFIG["title"], font, sc, th)
        put_grad_text(bg, CONFIG["title"], ((MENU_W - tw) // 2, 135), sc, th, T["accent1"], T["accent2"])
        put_spaced(bg, "GESTURES   AI   CAMERA", MENU_W // 2, 178, .55, T["muted"], gap=7)
        _ST["splash"] = bg
        _ST["glow"] = radial_sprite(300, [c * .55 for c in T["accent1"]])
        _ST["bokeh"] = Bokeh(MENU_W, MENU_H, 18)
        _ST["flowers"] = {}
    return _ST["splash"]


def _window_closed():
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        return True


def run_splash(prog, thread, min_time, hold, detail=None):
    """Возвращает (последний_кадр, окно_закрыто)."""
    bg = splash_bg()
    detail = CONFIG["intro_detail"] if detail is None else detail
    fl = _ST["flowers"].get(detail)
    if fl is None:
        fl = _ST["flowers"][detail] = Flower3D(seed=CONFIG["flower_seed"], hue=CONFIG["flower_hue"], detail=detail)
    glow, bokeh = _ST["glow"], _ST["bokeh"]
    t0 = last = time.time()
    p, spin, hold_t, err_t, frame = 0.0, .3, None, None, bg
    while True:
        now = time.time()
        dt, last, el = min(.1, now - last), now, now - t0
        target = min(prog.estimate(), el / min_time)
        p += (target - p) * min(1.0, dt * 5.0)
        if prog.done.is_set() and not prog.err and el >= min_time and p > .985:
            p = 1.0
            hold_t = hold_t or now
        if prog.err and err_t is None:
            err_t = now
        e = 4 * p ** 3 if p < .5 else 1 - (-2 * p + 2) ** 3 / 2
        frame = bg.copy()
        add_sprite(frame, cv2.convertScaleAbs(glow, alpha=.25 + .75 * e), MENU_W // 2, 390)
        bokeh.draw(frame, el)
        fl.render(frame, MENU_W // 2, 392, 470, e, spin)
        spin += dt * .6
        bx, by, bw = (MENU_W - 360) // 2, 668, 360
        rrect(frame, bx, by, bw, 6, 3, _mix(T["bg1"], T["panel_hi"], .8))
        if p > .01:
            rrect(frame, bx, by, max(6, int(bw * p)), 6, 3, _mix(T["accent1"], T["accent2"], p))
        if prog.err:
            put_c(frame, prog.err, MENU_W // 2, 702, .65, T["danger"], 2)
        else:
            put_c(frame, "READY" if hold_t else (prog.label or "starting...").lower() + "...", MENU_W // 2, 702, .55, T["muted"], 1)
        cv2.imshow(WIN, frame)
        cv2.waitKeyEx(max(1, int(33 - (time.time() - now) * 1000)))
        if _window_closed():
            return frame, True
        if hold_t and now - hold_t >= hold:
            return frame, False
        if err_t and now - err_t > 2.5:
            return frame, False


def crossfade(a, b, frames=12):
    for i in range(1, frames + 1):
        cv2.imshow(WIN, cv2.addWeighted(a, 1 - i / frames, b, i / frames, 0))
        cv2.waitKeyEx(16)


def needs(mode):
    n = list(NEEDS.get(mode, []))
    if mode == 8 and models.loaded("extras") and not LIB.FACE_REC_OK:
        n.append("yolo")
    return n


def ensure_models(mode):
    """Подгружает нужные режиму модели; пока грузятся — та же анимация с цветком."""
    for _ in range(3):
        pend = [n for n in needs(mode) if not models.loaded(n)]
        if not pend:
            return True
        prog = Progress()

        def work(pend=pend, prog=prog):
            try:
                for i, n in enumerate(pend):
                    prog.begin("loading " + LABELS[n], i / len(pend), (i + 1) / len(pend))
                    models.get(n)
                    prog.finish((i + 1) / len(pend))
            except Exception as ex:
                traceback.print_exc()
                prog.err = (str(ex) or type(ex).__name__)[:70]
            finally:
                prog.done.set()
        th = threading.Thread(target=work, daemon=True)
        th.start()
        _, closed = run_splash(prog, th, CONFIG["load_min_seconds"], .15, detail=1)
        if prog.err or closed:
            return False
    return all(models.loaded(n) for n in needs(mode))


def startup_worker(prog):
    try:
        def open_cam():
            if not cam.open():
                raise RuntimeError("Camera not found")
        tasks = [("opening camera", .15, open_cam), ("loading libraries", .45, load_libs),
                 ("hand tracking", .40, lambda: models.get("hands"))]
        acc = 0.0
        for label, w, fn in tasks:
            prog.begin(label, acc, acc + w)
            fn()
            acc += w
            prog.finish(acc)
    except Exception as ex:
        traceback.print_exc()
        prog.err = (str(ex) or type(ex).__name__)[:70]
    finally:
        prog.done.set()


# ======================================================================
#  ЗАПУСК РЕЖИМА
# ======================================================================
def key_of(k):
    return -1 if k == -1 else (k & 0xFF)


def run_mode(mode_num):
    global ocr_text
    reset_runtime()
    wname = f"Mode_{mode_num}"
    current_mode_window.update(name=wname, w=MODE_W, h=MODE_H)
    cv2.namedWindow(wname, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(wname, MODE_W, MODE_H)
    cv2.setMouseCallback(wname, on_mode_click)
    is_fs = False
    hands = models.get("hands") if mode_num in HANDS_MODES else None

    while True:
        try:
            if cv2.getWindowProperty(wname, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        ok, raw = cam.read()
        if not ok:
            break
        if CONFIG["mirror"]:
            raw = cv2.flip(raw, 1)
        small = raw if raw.shape[:2] == (480, 640) else cv2.resize(raw, (640, 480))
        if state["cooldown"] > 0:
            state["cooldown"] -= 1

        hlm = h_lms = None
        if hands is not None:                      # руки считаем только там, где они нужны
            hr = hands.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            h_lms = hr.multi_hand_landmarks
            hlm = h_lms[0] if h_lms else None
        disp = cv2.resize(raw, (MODE_W, MODE_H))

        try:
            if mode_num == 1: m1_wasd(small, disp, hlm)
            elif mode_num == 2: m2_danger(small, disp)
            elif mode_num == 3: m3_face(small, disp)
            elif mode_num == 4: m4_mouse(small, disp, hlm)
            elif mode_num == 5: m5_draw(small, disp, hlm)
            elif mode_num == 6: m6_media(small, disp, hlm)
            elif mode_num == 7: m7_posture(small, disp)
            elif mode_num == 8: m8_security(small, disp)
            elif mode_num == 9: m9_fitness(small, disp)
            elif mode_num == 10: m10_emotions(small, disp)
            elif mode_num == 11: m11_keyboard(small, disp, hlm)
            elif mode_num == 12: m12_ruler(small, disp, h_lms)
            elif mode_num == 13: m13_blur(small, disp)
            elif mode_num == 14: m14_photo(small, disp, hlm)
            elif mode_num == 15: m15_antisleep(small, disp)
            elif mode_num == 16: m16_gamepad(small, disp, hlm)
            elif mode_num == 17: m17_arglasses(small, disp)
            elif mode_num == 18: m18_scanner(small, disp)
            elif mode_num == 19: m19_theremin(small, disp, hlm)
            elif mode_num == 20: m20_color(small, disp)
            elif mode_num == 21: m21_ocr(small, disp)
            elif mode_num == 22: m22_autozoom(small, disp, hlm)
            elif mode_num == 23: m23_ghost(small, disp)
            elif mode_num == 24: m24_pong(small, disp, hlm)
            elif mode_num == 25: m25_bg_replace(small, disp)
            elif mode_num == 26: m26_anonymize(small, disp)
            elif mode_num == 27: m27_pet(small, disp, hlm)
        except Exception as e:
            print(f"[MODE {mode_num}] Error: {e}")

        cv2.putText(disp, "ESC - back | F11 / F - fullscreen", (20, MODE_H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
        cv2.imshow(wname, disp)

        k = cv2.waitKeyEx(1)
        kk = key_of(k)
        if kk == 27:
            break
        if k == 7667712 or kk in (ord('f'), ord('F')):      # F11 или F
            is_fs = not is_fs
            cv2.setWindowProperty(wname, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fs else cv2.WINDOW_NORMAL)
        if mode_num == 21 and kk in (ord('o'), ord('O')):
            if LIB.OCR_OK:
                x1, y1, x2, y2 = MODE_W // 2 - 250, MODE_H // 2 - 150, MODE_W // 2 + 250, MODE_H // 2 + 150
                gray = cv2.cvtColor(disp[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                try:
                    ocr_text = LIB.pytesseract.image_to_string(gray, lang='rus+eng').strip()
                    if ocr_text:
                        speak(ocr_text)
                except Exception as e:
                    print(f"OCR Error: {e}")
            else:
                print("Tesseract OCR not installed")

    release_all()
    try:
        cv2.destroyWindow(wname)
        cv2.waitKey(1)
    except Exception:
        pass
    current_mode_window["name"] = None


# ======================================================================
#  MAIN
# ======================================================================
def main():
    if "--no-intro" in sys.argv:
        CONFIG["intro"] = False
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, MENU_W, MENU_H)
    cv2.setMouseCallback(WIN, on_menu_event)

    prog = Progress()
    th = threading.Thread(target=startup_worker, args=(prog,), daemon=True)
    th.start()
    if CONFIG["intro"]:
        last_frame, closed = run_splash(prog, th, CONFIG["intro_min_seconds"], CONFIG["intro_hold"])
    else:
        last_frame, closed = splash_bg(), False
        while not prog.done.is_set():
            f = splash_bg().copy()
            put_c(f, (prog.label or "loading") + "...", MENU_W // 2, 400, .8, T["text"], 2)
            cv2.imshow(WIN, f)
            cv2.waitKey(30)
    if closed or prog.err:
        print("Exiting..." if closed else prog.err)
        cam.release()
        cv2.destroyAllWindows()
        os._exit(0 if closed else 1)

    if CONFIG["preload"]:                             # необязательная фоновая подгрузка
        def _pre():
            for n in CONFIG["preload"]:
                try:
                    models.get(n)
                except Exception as ex:
                    print("preload", n, "failed:", ex)
        threading.Thread(target=_pre, daemon=True).start()

    t_start = time.time()
    crossfade(last_frame, render_menu(0.0))
    is_fs, last_rect = False, (MENU_W, MENU_H)
    while True:
        if _window_closed():
            break
        t0 = time.time()
        cv2.imshow(WIN, render_menu(t0 - t_start))
        k = cv2.waitKeyEx(max(1, int(33 - (time.time() - t0) * 1000)))
        kk = key_of(k)
        selected = None
        if menu_click["mode"] is not None:
            selected, menu_click["mode"] = menu_click["mode"], None
        elif kk == 27:
            break
        elif k == 7667712 or kk in (ord('f'), ord('F')):
            is_fs = not is_fs
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fs else cv2.WINDOW_NORMAL)
            continue
        elif k in (2424832, 65361):
            menu_click["page"] = max(0, menu_click["page"] - 1)
        elif k in (2555904, 65363):
            menu_click["page"] = min(PAGES - 1, menu_click["page"] + 1)

        if not selected:
            continue
        if selected == 99:
            break
        try:
            rect = cv2.getWindowImageRect(WIN)
            if rect[2] > 0 and rect[3] > 0:
                last_rect = (rect[2], rect[3])
        except Exception:
            pass
        if selected == 3:
            img = pick_image()
            if img is None:
                continue
            state["uploaded_face"] = img
        if not ensure_models(selected):
            print(f"[MAIN] Mode {selected}: модель не загрузилась")
            continue
        try:
            run_mode(selected)
        except Exception as e:
            print(f"[MAIN] Mode {selected} error: {e}")
            traceback.print_exc()
        try:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if is_fs else cv2.WINDOW_NORMAL)
            if not is_fs:
                cv2.resizeWindow(WIN, last_rect[0], last_rect[1])
            cv2.setMouseCallback(WIN, on_menu_event)
        except Exception:
            pass

    print("Exiting...")
    try:
        cam.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception:
        pass
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        os._exit(1)

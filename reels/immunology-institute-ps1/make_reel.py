#!/usr/bin/env python3
"""Познавательный Reel в стиле PS1: Институт иммунологии и геномики человека АН РУз.

Свой мини-движок: low-poly 3D, привязка вершин к пикселям (дрожание), туман,
рендер 270x480 -> дизеринг 15-бит -> увеличение x4 без сглаживания.
Озвучка: Piper TTS (русский голос), музыка и звуки синтезируются кодом.

Запуск: python3 make_reel.py            -> immunology_institute_ps1.mp4
        python3 make_reel.py --no-voice -> immunology_institute_ps1_no_voice.mp4 (без озвучки)
        python3 make_reel.py --preview 5 12 30   -> контрольные кадры
"""
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
NO_VOICE = "--no-voice" in sys.argv   # версия без озвучки: текст + «бипы» печати
OUT = os.path.join(HERE, "immunology_institute_ps1_no_voice.mp4" if NO_VOICE else "immunology_institute_ps1.mp4")
WAV = os.path.join(HERE, "_audio.wav")

LW, LH = 270, 480          # «родное» разрешение 3D
UW, UH = 540, 960          # слой интерфейса
W, H, FPS, SR = 1080, 1920, 30, 44100

FD = "/usr/share/fonts/truetype/dejavu/"
_fc = {}


def font(name, size):
    if (name, size) not in _fc:
        _fc[(name, size)] = ImageFont.truetype(FD + name, size)
    return _fc[(name, size)]


SANS_B, MONO_B = "DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf"


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, s, d):
    return clamp((t - s) / d)


def ease(x):
    return 1 - (1 - x) ** 3


# ====================================================================== 3D
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Mesh:
    def __init__(self):
        self.V = np.zeros((0, 3))
        self.F = []   # кортежи индексов (наружу против часовой)
        self.C = []   # цвет грани

    def add(self, V, F, color, center=None):
        V = np.asarray(V, float)
        base = len(self.V)
        c = V.mean(0) if center is None else np.asarray(center, float)
        for f in F:
            p = V[list(f)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.dot(n, p.mean(0) - c) < 0:
                f = tuple(reversed(f))
            self.F.append(tuple(i + base for i in f))
            self.C.append(color if not callable(color) else color(len(self.C)))
        self.V = np.vstack([self.V, V])
        return self

    def merge(self, other):
        base = len(self.V)
        self.V = np.vstack([self.V, other.V])
        self.F += [tuple(i + base for i in f) for f in other.F]
        self.C += other.C
        return self


def box(m, c, size, color):
    cx, cy, cz = c
    sx, sy, sz = (s / 2 for s in size)
    V = [(cx + x * sx, cy + y * sy, cz + z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return m.add(V, F, color)


def icosa(r=1.0, c=(0, 0, 0)):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                  (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    V = V / np.linalg.norm(V[0]) * r + np.array(c)
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    return V, F


def sphere(m, c, r, color, sub=True):
    V, F = icosa(1.0)
    if sub:
        V = list(map(tuple, V))
        cache, F2 = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = (np.array(V[a]) + np.array(V[b])) / 2
                V.append(tuple(p / np.linalg.norm(p)))
                cache[k] = len(V) - 1
            return cache[k]
        for a, b, cc in F:
            ab, bc, ca = mid(a, b), mid(b, cc), mid(cc, a)
            F2 += [(a, ab, ca), (b, bc, ab), (cc, ca, bc), (ab, bc, ca)]
        V, F = np.array(V), F2
    return m.add(np.array(V) * r + np.array(c), F, color, center=c)


def cyl(m, p0, p1, r, color, seg=5):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    d = d / (np.linalg.norm(d) + 1e-9)
    a = np.array([1, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    V = []
    for p in (p0, p1):
        for k in range(seg):
            an = 2 * math.pi * k / seg
            V.append(p + r * (math.cos(an) * u + math.sin(an) * v))
    F = [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
    F += [tuple(range(seg)), tuple(range(seg, 2 * seg))]
    return m.add(V, F, color, center=(p0 + p1) / 2)


def pyramid(m, base_c, tip, r, color):
    base_c, tip = np.array(base_c, float), np.array(tip, float)
    d = tip - base_c
    d /= np.linalg.norm(d)
    a = np.array([1, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    V = [base_c + r * (math.cos(2 * math.pi * k / 3) * u + math.sin(2 * math.pi * k / 3) * v) for k in range(3)] + [tip]
    F = [(0, 1, 3), (1, 2, 3), (2, 0, 3), (0, 1, 2)]
    return m.add(V, F, color, center=(base_c * 3 + tip) / 4)


# ---- модели
def m_building():
    m = Mesh()
    box(m, (0, 0.2, 0), (4.4, 2.4, 1.6), (214, 200, 170))            # корпус
    box(m, (0, 1.5, 0), (4.8, 0.25, 1.9), (150, 120, 90))            # карниз
    box(m, (0, 1.8, 0), (1.6, 0.5, 1.2), (200, 186, 156))            # аттик
    for x in (-1.5, -0.5, 0.5, 1.5):                                  # колонны
        box(m, (x, -0.1, 0.95), (0.28, 2.1, 0.28), (235, 228, 210))
    for row in (0.6, -0.3):                                            # окна
        for x in (-1.9, -1.0, 1.0, 1.9):
            box(m, (x, row, 0.81), (0.5, 0.55, 0.05), (40, 90, 150))
    box(m, (0, -0.55, 0.82), (0.7, 0.9, 0.05), (90, 60, 40))          # дверь
    box(m, (0, -1.1, 1.3), (2.6, 0.15, 0.7), (170, 170, 170))         # ступени
    box(m, (0, -1.22, 1.6), (3.0, 0.12, 0.6), (150, 150, 150))
    return m


BASES = [(220, 60, 60), (60, 140, 230), (240, 200, 50), (70, 190, 90)]


def m_dna(n=14, h=6.0, r=1.0):
    m = Mesh()
    for i in range(n):
        y = -h / 2 + h * i / (n - 1)
        a = i * 0.62
        p1 = (r * math.cos(a), y, r * math.sin(a))
        p2 = (r * math.cos(a + math.pi), y, r * math.sin(a + math.pi))
        sphere(m, p1, 0.2, (230, 230, 240), sub=False)
        sphere(m, p2, 0.2, (230, 230, 240), sub=False)
        mid = ((p1[0] + p2[0]) / 2, y, (p1[2] + p2[2]) / 2)
        k = i % 4
        cyl(m, p1, mid, 0.09, BASES[k], seg=4)
        cyl(m, mid, p2, 0.09, BASES[(k + 1) % 4 if k % 2 == 0 else (k - 1)], seg=4)
        if i < n - 1:
            y2 = -h / 2 + h * (i + 1) / (n - 1)
            a2 = (i + 1) * 0.62
            cyl(m, p1, (r * math.cos(a2), y2, r * math.sin(a2)), 0.07, (160, 170, 200), seg=4)
            cyl(m, p2, (r * math.cos(a2 + math.pi), y2, r * math.sin(a2 + math.pi)), 0.07, (160, 170, 200), seg=4)
    return m


def m_virus():
    m = Mesh()
    sphere(m, (0, 0, 0), 1.0, lambda i: (150, 40, 160) if i % 3 else (190, 70, 190))
    V, _ = icosa(1.0)
    for v in V:
        v = v / np.linalg.norm(v)
        cyl(m, v * 0.95, v * 1.45, 0.06, (220, 120, 40), seg=4)
        sphere(m, v * 1.55, 0.14, (255, 170, 60), sub=False)
    return m


def m_antibody(col=(250, 220, 60)):
    m = Mesh()
    cyl(m, (0, -0.9, 0), (0, 0, 0), 0.13, col, seg=5)
    cyl(m, (0, 0, 0), (-0.6, 0.7, 0), 0.13, col, seg=5)
    cyl(m, (0, 0, 0), (0.6, 0.7, 0), 0.13, col, seg=5)
    cyl(m, (-0.25, 0.1, 0.05), (-0.75, 0.75, 0.05), 0.08, (255, 255, 200), seg=4)
    cyl(m, (0.25, 0.1, 0.05), (0.75, 0.75, 0.05), 0.08, (255, 255, 200), seg=4)
    return m


def m_cell():
    m = Mesh()
    sphere(m, (0, 0, 0), 1.0, lambda i: (90, 170, 230) if i % 2 else (110, 190, 240))
    for k in range(8):
        a = k * math.pi / 4
        v = np.array([math.cos(a), math.sin(a * 1.3) * 0.5, math.sin(a)])
        v /= np.linalg.norm(v)
        pyramid(m, v * 0.85, v * 1.25, 0.18, (140, 210, 255))
    return m


def m_gem():
    m = Mesh()
    V = [(0, 1.3, 0), (0, -1.3, 0)] + [(math.cos(k * math.pi / 3), 0, math.sin(k * math.pi / 3)) for k in range(6)]
    F = [(0, 2 + k, 2 + (k + 1) % 6) for k in range(6)] + [(1, 2 + (k + 1) % 6, 2 + k) for k in range(6)]
    return m.add(V, F, lambda i: (240, 200, 60) if i % 2 else (200, 150, 30))


def m_tubes():
    m = Mesh()
    box(m, (0, -0.9, 0), (3.2, 0.25, 0.9), (170, 120, 70))
    box(m, (0, 0.1, 0), (3.2, 0.12, 0.9), (170, 120, 70))
    cols = [(220, 60, 60), (240, 200, 50), (70, 190, 90), (60, 140, 230), (200, 90, 200)]
    for i, x in enumerate(np.linspace(-1.2, 1.2, 5)):
        cyl(m, (x, -0.75, 0), (x, 1.0, 0), 0.22, (220, 235, 245), seg=6)
        cyl(m, (x, -0.7, 0), (x, -0.1 + 0.25 * (i % 3), 0), 0.19, cols[i], seg=6)
        cyl(m, (x, 1.0, 0), (x, 1.25, 0), 0.25, cols[i], seg=6)
    return m


def m_floor(col1=(30, 40, 70), col2=(45, 60, 100), y=-1.6):
    m = Mesh()
    for i in range(-6, 6):
        for j in range(0, 14):
            V = [(i, y, j), (i + 1, y, j), (i + 1, y, j + 1), (i, y, j + 1)]
            m.add(V, [(0, 3, 2, 1)], col1 if (i + j) % 2 else col2, center=(i + 0.5, y - 1, j + 0.5))
    return m


MODELS = dict(building=m_building(), dna=m_dna(), virus=m_virus(), antibody=m_antibody(),
              cell=m_cell(), gem=m_gem(), tubes=m_tubes(), floor=m_floor())

LIGHT = np.array([-0.4, 0.7, -0.6])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
FOCAL = 300


class Scene3D:
    def __init__(self, fog=(10, 10, 30), fog_near=6, fog_far=16, cam=(0, 0, -7), pitch=0.0, yaw=0.0):
        self.items, self.fog, self.fn, self.ff = [], np.array(fog, float), fog_near, fog_far
        self.cam, self.pitch, self.yaw = np.array(cam, float), pitch, yaw

    def put(self, mesh, pos=(0, 0, 0), R=None, s=1.0, tint=None):
        self.items.append((mesh, np.array(pos, float), np.eye(3) if R is None else R, s, tint))

    def render(self, img, sky=None):
        d = ImageDraw.Draw(img)
        if sky is not None:  # вертикальный градиент неба
            top, bot = np.array(sky[0], float), np.array(sky[1], float)
            for y in range(0, LH, 4):  # полосы по 4 px — «бедная» палитра
                k = y / LH
                d.rectangle([0, y, LW, y + 4], fill=tuple(int(v) for v in top * (1 - k) + bot * k))
        CR = rot_x(-self.pitch) @ rot_y(-self.yaw)
        polys = []
        for mesh, pos, R, s, tint in self.items:
            Vw = (mesh.V @ R.T) * s + pos
            Vc = (Vw - self.cam) @ CR.T
            z = Vc[:, 2]
            ok = z > 0.3
            zs = np.where(ok, z, 1)
            sx = np.round(LW / 2 + FOCAL * Vc[:, 0] / zs)   # привязка к пикселю = «дрожание» PS1
            sy = np.round(LH / 2 - FOCAL * Vc[:, 1] / zs)
            for f, col in zip(mesh.F, mesh.C):
                idx = list(f)
                if not ok[idx].all():
                    continue
                xs, ys = sx[idx], sy[idx]
                area = sum(xs[k] * ys[(k + 1) % len(idx)] - xs[(k + 1) % len(idx)] * ys[k] for k in range(len(idx)))
                if area <= 0:   # отсечение задних граней
                    continue
                p = Vc[idx]
                n = np.cross(p[1] - p[0], p[2] - p[0])
                n /= np.linalg.norm(n) + 1e-9
                lw = LIGHT @ CR.T
                lit = 0.4 + 0.6 * max(0.0, float(-(n @ lw)))
                c = np.array(col, float) * lit
                if tint is not None:
                    c = c * (1 - tint[1]) + np.array(tint[0]) * tint[1]
                zm = z[idx].mean()
                fg = clamp((zm - self.fn) / (self.ff - self.fn))
                c = c * (1 - fg) + self.fog * fg
                polys.append((zm, list(zip(xs, ys)), tuple(int(v) for v in c.clip(0, 255))))
        polys.sort(key=lambda q: -q[0])
        for _, pts, c in polys:
            d.polygon(pts, fill=c)


# ====================================================================== пост-обработка PS1
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0 - 0.5)


def ps1_quantize(img):
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    b = np.tile(BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w][..., None]
    a = np.floor((a + b * 8) / 8) * 8
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


SCAN = None


def finalize(ui_img):
    global SCAN
    big = np.asarray(ui_img.resize((W, H), Image.NEAREST), dtype=np.float32)
    if SCAN is None:
        s = np.ones((H, 1, 1), np.float32)
        s[3::4] = 0.82
        SCAN = s
    return (big * SCAN).astype(np.uint8)


# ====================================================================== интерфейс
def gradient_box(d, x0, y0, x1, y1):
    for y in range(int(y0), int(y1)):
        k = (y - y0) / max(1, (y1 - y0))
        d.line([(x0, y), (x1, y)], fill=(int(20 + 10 * (1 - k)), int(30 + 30 * (1 - k)), int(150 - 90 * k)))
    d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=3)
    d.rectangle([x0 + 4, y0 + 4, x1 - 4, y1 - 4], outline=(150, 160, 190), width=1)


def ptext(d, xy, s, size=22, fill=(255, 255, 255), fname=SANS_B, anchor="la", shadow=True):
    f = font(fname, size)
    if shadow:
        d.text((xy[0] + 2, xy[1] + 2), s, font=f, fill=(0, 0, 0), anchor=anchor)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)


def wrap(s, f, maxw):
    out, cur = [], ""
    for w in s.split(" "):
        t = (cur + " " + w).strip()
        if f.getlength(t) <= maxw:
            cur = t
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def dialog(d, s, p, t, y0=640, name=None):
    """Окно диалога; p — доля напечатанного текста 0..1."""
    x0, x1 = 24, UW - 24
    f = font(SANS_B, 24)
    lines = wrap(s, f, x1 - x0 - 44)
    h = 40 + len(lines) * 32 + 10
    gradient_box(d, x0, y0, x1, y0 + h)
    if name:
        nw = font(MONO_B, 18).getlength(name) + 24
        gradient_box(d, x0 + 14, y0 - 30, x0 + 14 + nw, y0 + 2)
        ptext(d, (x0 + 26, y0 - 24), name, 18, (255, 230, 120), MONO_B)
    total = sum(len(l) for l in lines)
    n = int(total * p)
    y = y0 + 22
    for l in lines:
        k = min(len(l), max(0, n))
        if k:
            ptext(d, (x0 + 22, y), l[:k], 24)
        n -= len(l)
        y += 32
    if p >= 1 and int(t * 3) % 2 == 0:
        ptext(d, (x1 - 30, y0 + h - 30), "▼", 18, (255, 255, 255))


def hud_level(d, label, t, dur):
    ptext(d, (24, 40), label, 22, (255, 230, 120), MONO_B)
    # «счётчик времени» уровня
    ptext(d, (UW - 24, 40), f"{int(t // 60):02d}:{int(t % 60):02d}", 22, (200, 220, 255), MONO_B, anchor="ra")


def level_card(d, num, title, t):
    """Заставка уровня в первые 1.2 с."""
    if t > 1.3:
        return
    a = clamp(t / 0.15) * (1 - prog(t, 1.0, 0.3))
    if a <= 0:
        return
    y = 330
    d.rectangle([0, y - 10, UW, y + 140], fill=(0, 0, 0))
    ptext(d, (UW // 2, y + 10), num, 26, (255, 230, 120), MONO_B, anchor="ma")
    for i, l in enumerate(wrap(title, font(SANS_B, 40), UW - 60)):
        ptext(d, (UW // 2, y + 50 + i * 46), l, 40, (255, 255, 255), anchor="ma")


# ====================================================================== сценарий
# Каждая сцена: озвучка (vo), текст в окне (txt), функция 3D/интерфейса.
SCENES = [
    dict(id="boot", vo=None, min=3.2),
    dict(id="title", vo="Институт иммунологии и геномики человека Академии наук Узбекистана.", min=4.5),
    dict(id="y1985", lvl="LEVEL 1", card="1985 · НАЧАЛО",
         txt="1985 год. В Ташкенте открывается филиал Института иммунологии Минздрава СССР.",
         vo="Уровень один. Тысяча девятьсот восемьдесят пятый год. В Ташкенте открывается филиал Института иммунологии СССР."),
    dict(id="y1994", lvl="LEVEL 2", card="1994 · LEVEL UP!",
         txt="1994 год. Филиал становится самостоятельным Институтом иммунологии Академии наук.",
         vo="Тысяча девятьсот девяносто четвёртый. Филиал становится самостоятельным институтом Академии наук."),
    dict(id="immune", lvl="LEVEL 3", card="ЧТО ТАКОЕ ИММУНИТЕТ?",
         txt="Иммунитет — армия организма. Антитела находят вирусы и помечают их для уничтожения.",
         vo="Что такое иммунитет? Это армия организма. Антитела находят вирусы и помечают их для уничтожения."),
    dict(id="genome", lvl="LEVEL 4", card="ЧТО ТАКОЕ ГЕНОМ?",
         txt="Геном человека — около 3 миллиардов пар «букв» ДНК. Геномика учится читать этот код.",
         vo="А геном человека — это около трёх миллиардов пар букв ДНК. Геномика учится читать этот код."),
    dict(id="y2018", lvl="LEVEL 5", card="2018 · НОВОЕ ИМЯ",
         txt="2018 год. Институт возвращается в Академию наук и получает имя «Институт иммунологии и геномики человека».",
         vo="Две тысячи восемнадцатый. Институт возвращается в Академию наук и получает новое имя: Институт иммунологии и геномики человека."),
    dict(id="missions", lvl="LEVEL 6", card="МИССИИ УЧЁНЫХ",
         vo="Миссии учёных: ВИЧ, гепатит Цэ, устойчивость туберкулёза к лекарствам, аллергия и иммунология репродукции."),
    dict(id="bonus", lvl="BONUS", card="IMMUNOGEN TEST",
         txt="С 2006 года при институте работает научно-диагностический центр «Immunogen Test».",
         vo="Бонус-уровень. С две тысячи шестого года при институте работает диагностический центр Иммуноген Тест."),
    dict(id="save", vo="Сохрани прогресс! Подпишись на Табиий Интеллект.", min=6.0),
]
MISSIONS = ["ВИЧ", "ГЕПАТИТ C", "ТУБЕРКУЛЁЗ", "АЛЛЕРГИЯ", "ИММУНОЛОГИЯ РЕПРОДУКЦИИ"]

# ====================================================================== озвучка
MODEL_DIR = os.path.join(HERE, "..", "_models")
MODEL = os.path.join(MODEL_DIR, "ru-irinia-medium.onnx")
MODEL_URL = "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-ru-irinia-medium.tar.gz"
VSR = 22050


def ensure_model():
    if os.path.exists(MODEL):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    tgz = os.path.join(MODEL_DIR, "voice.tar.gz")
    urllib.request.urlretrieve(MODEL_URL, tgz)
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if m.name.endswith((".onnx", ".onnx.json")):
                tf.extract(m, MODEL_DIR)
    os.remove(tgz)


def tts(s):
    ensure_model()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        path = tmp.name
    subprocess.run([sys.executable, "-m", "piper", "-m", MODEL, "--length-scale", "0.86",
                    "--sentence-silence", "0.15", "-f", path], input=s.encode(), check=True, capture_output=True)
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    os.remove(path)
    idx = np.where(np.abs(x) > 0.01)[0]
    return x[max(0, idx[0] - 200): idx[-1] + 2000] if len(idx) else x


VO_DELAY = 1.0   # озвучка уровня начинается после заставки
TOTAL = 0.0


def build_timeline():
    global TOTAL
    t = 0.0
    for sc in SCENES:
        sc["start"] = t
        if sc.get("vo") and NO_VOICE:
            delay = 0.4 if sc["id"] in ("title", "save") else VO_DELAY
            sc["vstart"] = delay
            if sc.get("txt"):      # скорость печати ~17 знаков/с, потом время дочитать
                sc["vdur"] = len(sc["txt"]) / 17
                tail = 2.0
            elif sc["id"] == "missions":
                sc["vdur"], tail = 4.0, 1.6
            else:
                sc["vdur"], tail = 2.5, 0.8
            sc["dur"] = max(sc.get("min", 0), delay + sc["vdur"] + tail)
        elif sc.get("vo"):
            delay = 0.4 if sc["id"] in ("title", "save") else VO_DELAY
            sc["voice"] = tts(sc["vo"])
            sc["vstart"] = delay
            sc["vdur"] = len(sc["voice"]) / VSR
            sc["dur"] = max(sc.get("min", 0), delay + sc["vdur"] + 1.1)
        else:
            sc["dur"] = sc.get("min", 3)
        t += sc["dur"]
    TOTAL = t


# ====================================================================== отрисовка сцен
def typed(sc, t):
    """Доля напечатанного текста — синхронно с озвучкой."""
    if "vdur" not in sc:
        return 1.0
    return clamp((t - sc["vstart"]) / (sc["vdur"] * 0.92))


def draw(sc, t):
    dur = sc["dur"]
    low = Image.new("RGB", (LW, LH), (0, 0, 0))
    sid = sc["id"]
    ui_after = []

    if sid == "boot":
        s3 = Scene3D(fog=(0, 0, 0), cam=(0, 0, -5))
        a = ease(prog(t, 0.2, 1.2))
        s3.put(MODELS["gem"], (0, 0.9, 0), rot_y(t * 2.2) @ rot_x(0.3), 0.3 + 0.9 * a)
        s3.render(low)

        def ui(d):
            k = prog(t, 1.0, 0.6)
            if k > 0:
                ptext(d, (UW // 2, 560), "TABIIY INTELLEKT", 40, tuple(int(c * k) for c in (255, 220, 120)), MONO_B, "ma", False)
                ptext(d, (UW // 2, 615), "представляет", 24, tuple(int(c * k) for c in (200, 200, 220)), SANS_B, "ma", False)
        ui_after.append(ui)

    elif sid == "title":
        s3 = Scene3D(fog=(5, 10, 40), fog_near=5, fog_far=14, cam=(0, 0, -8))
        s3.put(MODELS["floor"])
        s3.put(MODELS["dna"], (0, -0.9, 1), rot_y(t * 0.9) @ rot_z(0.25), 0.75)
        s3.render(low, sky=((0, 0, 20), (10, 20, 70)))

        def ui(d):
            ptext(d, (UW // 2, 120), "АКАДЕМИЯ НАУК УЗБЕКИСТАНА", 20, (180, 200, 255), MONO_B, "ma")
            for i, l in enumerate(["ИНСТИТУТ", "ИММУНОЛОГИИ", "И ГЕНОМИКИ", "ЧЕЛОВЕКА"]):
                k = ease(prog(t, 0.15 * i, 0.4))
                ptext(d, (UW // 2, 170 + i * 56 - 20 * (1 - k)), l, 48, (255, 230, 120) if i in (1, 2) else (255, 255, 255), SANS_B, "ma")
            if int(t * 2.5) % 2 == 0 and t > 1.0:
                ptext(d, (UW // 2, 800), "PRESS START", 32, (255, 255, 255), MONO_B, "ma")
            ptext(d, (UW // 2, 890), "© TABIIY INTELLEKT", 16, (140, 150, 190), MONO_B, "ma")
        ui_after.append(ui)

    elif sid in ("y1985", "y1994"):
        s3 = Scene3D(fog=(120, 150, 200) if sid == "y1985" else (200, 140, 90), fog_near=7, fog_far=17,
                     cam=(0, 0.2, -8.5), pitch=-0.08)
        s3.put(MODELS["floor"], tint=((60, 120, 60), 0.6))
        yaw = -0.6 + t * 0.15
        s3.put(MODELS["building"], (0, 0.2, 2.5), rot_y(yaw + math.pi), 1.15)
        if sid == "y1994":
            for k in range(6):  # искры «level up»
                ang = t * 2 + k * math.pi / 3
                s3.put(MODELS["gem"], (2.2 * math.cos(ang), 1.6 + 0.4 * math.sin(t * 3 + k), 3 + 2.2 * math.sin(ang)),
                       rot_y(t * 4), 0.18)
        s3.render(low, sky=((90, 140, 220), (200, 210, 230)) if sid == "y1985" else ((90, 60, 120), (240, 150, 90)))
        _sky(low, sid)

    elif sid == "immune":
        s3 = Scene3D(fog=(60, 10, 20), fog_near=4, fog_far=12, cam=(0, 0, -6.5))
        low.paste((40, 5, 15), (0, 0, LW, LH))
        hits = int(clamp((t - 2.0) / 3.0) * 6 + 0.0001)
        burst = prog(t, dur - 1.6, 0.6)
        if burst < 1:
            s3.put(MODELS["virus"], (0, 0.8, 1), rot_y(t * 0.8) @ rot_x(t * 0.5), 1.0 * (1 + 0.3 * burst),
                   tint=((255, 255, 255), 0.6 * burst) if burst > 0 else None)
        else:
            for k in range(14):
                v = np.array([math.sin(k * 2.4) * math.cos(k), math.cos(k * 2.4), math.sin(k * 1.7)])
                s3.put(MODELS["gem"], (0, 0.8, 1) + v * (t - dur + 1.0) * 4, rot_y(t * 5 + k), 0.2)
        for k in range(6):
            ang = k * math.pi / 3 + 0.3
            target = np.array([1.6 * math.cos(ang), 0.8 + 1.6 * math.sin(ang), 1.0])
            start = target * 4
            st = 1.6 + k * 0.5
            p = ease(prog(t, st, 0.8))
            if p <= 0 or burst >= 1:
                continue
            pos = start + (target - start) * p
            R = rot_z(ang - math.pi / 2 + math.pi) @ rot_y(t)
            s3.put(MODELS["antibody"], pos, R, 0.6)
        s3.render(low)

        def ui(d, hits=hits, burst=burst):
            hp = 1 - hits / 6 * 0.9 - (0.1 if burst > 0 else 0)
            ptext(d, (40, 110), "ВИРУС", 18, (255, 200, 200), MONO_B)
            d.rectangle([140, 112, 500, 130], outline=(255, 255, 255), width=2)
            d.rectangle([143, 115, 143 + int(354 * max(0, hp)), 127], fill=(230, 60, 60))
        ui_after.append(ui)

    elif sid == "genome":
        s3 = Scene3D(fog=(0, 20, 30), fog_near=5, fog_far=13, cam=(0, 0, -7))
        s3.put(MODELS["dna"], (0, 0.7, 2.0), rot_y(t * 1.2) @ rot_z(0.45), 0.72)
        s3.render(low, sky=((0, 10, 20), (0, 40, 50)))

        def ui(d):
            v = int(3_000_000_000 * ease(prog(t, 1.2, 3.0)))
            ptext(d, (UW // 2, 110), f"{v:,}".replace(",", " "), 40, (120, 255, 200), MONO_B, "ma")
            ptext(d, (UW // 2, 160), "ПАР НУКЛЕОТИДОВ", 20, (180, 230, 220), MONO_B, "ma")
            for i, (ch, col) in enumerate(zip("ATGC", BASES)):
                ptext(d, (UW // 2 - 120 + i * 80, 200), ch, 36, col, MONO_B, "ma")
        ui_after.append(ui)

    elif sid == "y2018":
        s3 = Scene3D(fog=(30, 40, 90), fog_near=7, fog_far=17, cam=(0, 0.4, -8.5), pitch=-0.05)
        s3.put(MODELS["floor"], tint=((40, 60, 120), 0.4))
        s3.put(MODELS["building"], (-0.4, -0.3, 3.0), rot_y(math.pi + 0.5 - t * 0.12), 0.95)
        s3.put(MODELS["dna"], (0.2, 3.0, 2.6), rot_y(t * 1.4) @ rot_z(math.pi / 2 - 0.15), 0.42)
        s3.render(low, sky=((10, 10, 50), (60, 60, 140)))

    elif sid == "missions":
        s3 = Scene3D(fog=(10, 30, 60), fog_near=4, fog_far=12, cam=(0, 0, -6))
        s3.put(MODELS["cell"], (0, 1.9, 1.5), rot_y(t) @ rot_x(0.4), 1.0)
        s3.render(low, sky=((5, 20, 50), (20, 60, 100)))

        def ui(d):
            gradient_box(d, 24, 460, UW - 24, 880)
            ptext(d, (48, 478), "МИССИИ", 26, (255, 230, 120), MONO_B)
            n = int(clamp((t - sc["vstart"]) / sc["vdur"]) * len(MISSIONS) + 0.999) if t > sc["vstart"] else 0
            sel = max(0, n - 1)
            for i, m in enumerate(MISSIONS[:n]):
                y = 530 + i * 64
                if i == sel:
                    ptext(d, (40, y), "►", 24, (255, 255, 255))
                ptext(d, (76, y), m, 22, (255, 255, 255) if i == sel else (190, 200, 230))
                ptext(d, (UW - 50, y), "✓" if i < sel else "", 24, (120, 255, 140), anchor="ra")
        ui_after.append(ui)

    elif sid == "bonus":
        s3 = Scene3D(fog=(30, 10, 50), fog_near=5, fog_far=14, cam=(0, 0.4, -6.5), pitch=-0.1)
        s3.put(MODELS["floor"], tint=((60, 30, 90), 0.5))
        s3.put(MODELS["tubes"], (0, 0.9, 1.2), rot_y(math.sin(t * 0.8) * 0.6), 1.0)
        s3.render(low, sky=((20, 0, 40), (70, 30, 100)))

    elif sid == "save":
        s3 = Scene3D(fog=(0, 0, 0), cam=(0, 0, -5))
        s3.put(MODELS["gem"], (0, 2.1, 0), rot_y(t * 2), 0.5)
        s3.render(low)

        def ui(d):
            gradient_box(d, 40, 380, UW - 40, 760)
            ptext(d, (UW // 2, 405), "MEMORY CARD · СЛОТ 1", 22, (255, 230, 120), MONO_B, "ma")
            ptext(d, (UW // 2, 460), "Сохранить прогресс?", 30, anchor="ma")
            sel_yes = t > 1.5
            ptext(d, (90, 530), ("► " if sel_yes else "   ") + "ДА — ПОДПИСАТЬСЯ", 26)
            ptext(d, (90, 580), ("   " if sel_yes else "► ") + "НЕТ", 26, (190, 200, 230))
            if t > 2.6:
                p = prog(t, 2.6, 1.6)
                d.rectangle([90, 650, UW - 90, 678], outline=(255, 255, 255), width=2)
                d.rectangle([94, 654, 94 + int((UW - 188) * p), 674], fill=(90, 200, 255))
                ptext(d, (UW // 2, 695), "СОХРАНЕНО!" if p >= 1 else "СОХРАНЕНИЕ...", 22,
                      (120, 255, 140) if p >= 1 else (255, 255, 255), MONO_B, "ma")
            ptext(d, (UW // 2, 820), "TABIIY INTELLEKT", 30, (255, 220, 120), MONO_B, "ma")
        ui_after.append(ui)

    low = ps1_quantize(low)
    ui_img = low.resize((UW, UH), Image.NEAREST)
    d = ImageDraw.Draw(ui_img)
    d.fontmode = "1"  # без сглаживания — пиксельный шрифт
    if sc.get("lvl"):
        hud_level(d, sc["lvl"], t, dur)
    for f in ui_after:
        f(d)
    if sc.get("txt"):
        dialog(d, sc["txt"], typed(sc, t), t, y0=650 if sid != "bonus" else 650, name="ГИД")
    if sc.get("card"):
        level_card(d, sc["lvl"], sc["card"], t)
    # переход: короткое затемнение на стыке сцен
    fade = max(1 - prog(t, 0, 0.18), prog(t, dur - 0.18, 0.18))
    if sid == "save":
        fade = max(1 - prog(t, 0, 0.18), prog(t, dur - 0.6, 0.6))
    if fade > 0:
        arr = np.asarray(ui_img, dtype=np.float32) * (1 - fade)
        ui_img = Image.fromarray(arr.astype(np.uint8))
    return ui_img


def _sky(low, sid):
    """Небо — горизонтальные полосы, уже за туманом нарисовано полом; добавим солнце."""
    d = ImageDraw.Draw(low)
    col = (255, 240, 180) if sid == "y1985" else (255, 200, 120)
    d.ellipse([196, 50, 232, 86], fill=col)


def render_frame(n):
    t = n / FPS
    for sc in SCENES:
        if sc["start"] <= t < sc["start"] + sc["dur"]:
            return finalize(draw(sc, t - sc["start"]))
    return finalize(draw(SCENES[-1], SCENES[-1]["dur"] - 1e-3))


# ====================================================================== звук
def make_audio():
    n = int(TOTAL * SR) + 1
    t = np.arange(n) / SR
    mus = np.zeros(n)
    rng = np.random.default_rng(3)

    def add(buf, sig, at, g=1.0):
        i0 = int(at * SR)
        if i0 >= n or i0 < 0:
            return
        m = min(len(sig), n - i0)
        buf[i0:i0 + m] += g * sig[:m]

    def lowpass(x, k):
        return np.convolve(x, np.ones(k) / k, mode="same")

    bpm, beat = 96, 60 / 96
    music_start = SCENES[1]["start"]
    # аккорды Dm - Bb - F - C (мрачно-научное настроение)
    chords = [[146.83, 174.61, 220.0], [116.54, 146.83, 174.61], [174.61, 220.0, 261.63], [130.81, 164.81, 196.0]]
    bar = beat * 4
    ci = 0
    s = music_start
    while s < TOTAL:
        e = min(TOTAL, s + bar)
        i0, i1 = int(s * SR), int(e * SR)
        tt = t[i0:i1] - s
        env = np.minimum(1, tt / 0.3) * np.minimum(1, (e - s - tt) / 0.3)
        for fr in chords[ci % 4]:
            for det in (0.997, 1.003):  # «пила» из 4 гармоник
                ph = 2 * np.pi * fr * det * tt
                mus[i0:i1] += 0.018 * env * (np.sin(ph) + np.sin(2 * ph) / 2 + np.sin(3 * ph) / 3 + np.sin(4 * ph) / 4)
        # арпеджио
        notes = chords[ci % 4] + [chords[ci % 4][0] * 2]
        for k in range(8):
            at = s + k * beat / 2
            if at >= TOTAL:
                break
            fr = notes[k % 4] * 2
            at_t = np.arange(int(beat / 2 * SR)) / SR
            sq = np.sign(np.sin(2 * np.pi * fr * at_t)) * np.exp(-at_t * 7)
            add(mus, lowpass(sq, 6), at, 0.035)
        ci += 1
        s += bar
    kt = np.arange(int(0.3 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 + 100 * np.exp(-kt * 35)) * kt) * np.exp(-kt * 10)
    st = np.arange(int(0.2 * SR)) / SR
    snare = rng.normal(0, 1, len(st)) * np.exp(-st * 18) * 0.6 + np.sin(2 * np.pi * 190 * st) * np.exp(-st * 25)
    ht = np.arange(int(0.04 * SR)) / SR
    hat = np.diff(rng.normal(0, 1, len(ht)), prepend=0) * np.exp(-ht * 120)
    b = 0
    while music_start + b * beat < TOTAL - 1.5:
        at = music_start + b * beat
        add(mus, kick if b % 2 == 0 else snare, at, 0.25 if b % 2 == 0 else 0.12)
        add(mus, hat, at + beat / 2, 0.04)
        b += 1
    # lo-fi: удержание отсчётов (≈ 11 кГц) — «звук консоли»
    hold = 4
    mus = np.repeat(mus[::hold], hold)[:n]
    if len(mus) < n:
        mus = np.pad(mus, (0, n - len(mus)))

    sfx = np.zeros(n)
    # загрузочный аккорд
    bt = np.arange(int(3.0 * SR)) / SR
    boot = sum(np.sin(2 * np.pi * f * bt) for f in (98, 196, 293.66, 392, 587.33)) * np.minimum(1, bt / 0.8) * np.exp(-bt * 0.9)
    add(sfx, boot, 0.15, 0.18)
    sh = np.arange(int(0.6 * SR)) / SR
    shimmer = sum(np.sin(2 * np.pi * f * sh) * np.exp(-sh * 5) for f in (1567.98, 2093.0, 2637.0))
    add(sfx, shimmer, 1.0, 0.08)
    blip_t = np.arange(int(0.12 * SR)) / SR
    for sc in SCENES[1:]:
        st0 = sc["start"]
        if sc.get("card"):  # звук заставки уровня
            jt = np.arange(int(0.9 * SR)) / SR
            jingle = sum(np.sign(np.sin(2 * np.pi * f * jt)) * (jt > dt) * np.exp(-(jt - dt).clip(0) * 6)
                         for f, dt in ((523.25, 0), (659.25, 0.1), (783.99, 0.2), (1046.5, 0.3)))
            add(sfx, lowpass(jingle, 8), st0 + 0.05, 0.05)
        if NO_VOICE and sc.get("txt"):
            nch = len(sc["txt"])
            bl = np.sign(np.sin(2 * np.pi * 880 * blip_t[:int(0.03 * SR)])) * np.exp(-blip_t[:int(0.03 * SR)] * 80)
            for k in range(0, nch, 2):
                if sc["txt"][k] == " ":
                    continue
                add(sfx, lowpass(bl, 4), st0 + sc["vstart"] + sc["vdur"] * 0.92 * k / nch, 0.035)
        if sc["id"] == "missions":
            for k in range(len(MISSIONS)):
                at = st0 + sc["vstart"] + sc["vdur"] * k / len(MISSIONS)
                add(sfx, np.sign(np.sin(2 * np.pi * 1200 * blip_t)) * np.exp(-blip_t * 40), at, 0.05)
        if sc["id"] == "immune":
            for k in range(6):
                at = st0 + 1.6 + k * 0.5 + 0.8
                add(sfx, np.sin(2 * np.pi * (600 - 3000 * blip_t) * blip_t) * np.exp(-blip_t * 25), at, 0.15)
            bt2 = np.arange(int(0.8 * SR)) / SR
            add(sfx, rng.normal(0, 1, len(bt2)) * np.exp(-bt2 * 6), st0 + sc["dur"] - 1.0, 0.25)
        if sc["id"] == "save":
            jt = np.arange(int(1.2 * SR)) / SR
            jingle = sum(np.sin(2 * np.pi * f * jt) * (jt > dt) * np.exp(-(jt - dt).clip(0) * 4)
                         for f, dt in ((783.99, 0), (987.77, 0.12), (1174.66, 0.24), (1567.98, 0.36)))
            add(sfx, jingle, st0 + 4.2, 0.12)
        if sc["id"] == "title":
            add(sfx, shimmer, st0 + sc["dur"] - 0.3, 0.12)

    voice = np.zeros(n)
    for sc in SCENES:
        if "voice" in sc:
            v = sc["voice"]
            up = np.interp(np.arange(int(len(v) / VSR * SR)) / SR, np.arange(len(v)) / VSR, v)
            add(voice, up, sc["start"] + sc["vstart"])
    voice = voice / (np.abs(voice).max() + 1e-9) * 0.95
    env = (np.abs(voice) > 0.02).astype(float) * (0 if NO_VOICE else 1)
    k = int(0.25 * SR)
    env = np.convolve(np.convolve(env, np.ones(k) / k, "same"), np.ones(k) / k, "same").clip(0, 1)

    mus = mus / (np.abs(mus).max() + 1e-9) * 0.55
    out = mus * (1 - 0.6 * env) + sfx + voice
    out *= np.minimum(1, (TOTAL - t) / 0.8).clip(0, 1)
    out = out / np.abs(out).max() * 0.9
    pcm = (out * 32767).astype(np.int16)
    with wave.open(WAV, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.stack([pcm, pcm], 1).tobytes())


def main():
    make_audio()
    nf = int(round(TOTAL * FPS))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", WAV, "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(nf):
        p.stdin.write(render_frame(i).tobytes())
        if i % 300 == 0:
            print(f"кадр {i}/{nf}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(WAV)
    print("готово:", OUT)


if __name__ == "__main__":
    build_timeline()
    print(f"длительность: {TOTAL:.1f} с", flush=True)
    args = [a for a in sys.argv[1:] if a != "--no-voice"]
    if args and args[0] == "--preview":
        for s in args[1:]:
            Image.fromarray(render_frame(int(float(s) * FPS))).save(os.path.join(HERE, f"_preview_{s}.png"))
    else:
        main()

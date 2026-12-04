#!/usr/bin/env python3
"""Reel-викторина «Угадай учёного» (1080x1920, 30 fps, со звуком).

Запуск:  python3 make_reel.py   ->  uzbek_scientists_quiz.mp4 рядом со скриптом.
Нужны: Python 3, Pillow, numpy, ffmpeg, piper-tts (pip install piper-tts).
Русский голос Piper (Irina) скачивается с GitHub при первом запуске в папку _models/.
"""
import math
import os
import subprocess
import tarfile
import tempfile
import urllib.request
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "uzbek_scientists_quiz.mp4")
WAV = os.path.join(HERE, "_audio.wav")

W, H, FPS = 1080, 1920, 30
SR = 44100

# Бренд Tabiiy Intellekt + бирюза самаркандских изразцов
NAVY = (30, 58, 95)
NAVY_DEEP = (8, 20, 42)
GOLD = (212, 175, 55)
GOLD_LIGHT = (244, 208, 63)
TURQ = (38, 198, 218)
WHITE = (255, 255, 255)
CREAM = (250, 248, 245)
SOFT = (190, 204, 224)

FD = "/usr/share/fonts/truetype/dejavu/"
_fc = {}


def font(name, size):
    k = (name, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FD + name, size)
    return _fc[k]


BOLD, REG, SERIF_B = "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSerif-Bold.ttf"

# ---------------------------------------------------------------- контент
COUNTDOWN = 2.4  # три цифры по 0.8 с

SCENES = [
    dict(q="От чьего имени произошло слово «алгоритм»?",
         name="Аль-Хорезми", sub="ок. 783–850 · Хорезм",
         fact="Его трактат «Аль-джабр» дал миру слово «алгебра»",
         vis="algebra",
         vq="От чьего имени произошло слово «алгоритм»?",
         va="Аль-Хорезми! Его трактат «Аль-джабр» дал нам слово «алгебра»."),
    dict(q="Кого в средневековой Европе называли Альфраганус?",
         name="Ахмад аль-Фергани", sub="IX век · Фергана",
         fact="Его «Элементы астрономии» перевели на латынь, а в Каире он построил ниломер (861 г.)",
         vis="orbits",
         vq="Кого в Европе называли Альфраганус?",
         va="Ахмад аль-Фергани! Его книгу по астрономии перевели на латынь."),
    dict(q="Кто в XI веке измерил радиус Земли с ошибкой меньше 1%?",
         name="Абу Райхан Беруни", sub="973–1048 · Кят, Хорезм",
         fact="Современное значение — 6 371 км. Ошибка Беруни — около 0,5%",
         vis="globe",
         vq="Кто в одиннадцатом веке измерил радиус Земли почти без ошибки?",
         va="Беруни! Около шести тысяч трёхсот сорока километров. Почти как сегодня."),
    dict(q="Чей «Канон врачебной науки» веками был учебником медицины в Европе?",
         name="Ибн Сина (Авиценна)", sub="980–1037 · Афшана, близ Бухары",
         fact="5 книг «Канона» — энциклопедия медицины своего времени",
         vis="books",
         vq="Чей «Канон врачебной науки» веками учил врачей Европы?",
         va="Ибн Сина, он же Авиценна! Пять книг — целая энциклопедия медицины."),
    dict(q="Кто в XV веке вычислил длину года с ошибкой меньше минуты?",
         name="Мирзо Улугбек", sub="1394–1449 · Самарканд",
         fact="Длина года по Улугбеку: 365 дней 6 ч 10 мин 8 с",
         vis="stars",
         vq="Кто в пятнадцатом веке вычислил длину года с ошибкой меньше минуты?",
         va="Мирзо Улугбек! И составил каталог из тысячи восемнадцати звёзд."),
]
VOICE_INTRO = "Угадай учёного! Пять гениев Узбекистана. У тебя три секунды!"
VOICE_OUTRO = "Сколько угадал? Пиши счёт в комментариях!"

# ---------------------------------------------------------------- озвучка (Piper TTS)
MODEL_DIR = os.path.join(HERE, "..", "_models")
MODEL = os.path.join(MODEL_DIR, "ru-irinia-medium.onnx")
MODEL_URL = "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-ru-irinia-medium.tar.gz"
VOICE_SR = 22050


def ensure_model():
    if os.path.exists(MODEL):
        return
    os.makedirs(MODEL_DIR, exist_ok=True)
    tgz = os.path.join(MODEL_DIR, "voice.tar.gz")
    print("скачиваю голос Piper…", flush=True)
    urllib.request.urlretrieve(MODEL_URL, tgz)
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if m.name.endswith((".onnx", ".onnx.json")) and "/" not in m.name.strip("./"):
                tf.extract(m, MODEL_DIR)
    os.remove(tgz)


def tts(textline):
    """Синтез одной реплики -> float32 массив (VOICE_SR)."""
    ensure_model()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        path = tmp.name
    subprocess.run(["python3", "-m", "piper", "-m", MODEL, "--length-scale", "0.85",
                    "--sentence-silence", "0.15", "-f", path],
                   input=textline.encode(), check=True, capture_output=True)
    with wave.open(path) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    os.remove(path)
    # обрезаем тишину по краям
    idx = np.where(np.abs(data) > 0.01)[0]
    if len(idx):
        data = data[max(0, idx[0] - 200): idx[-1] + 2000]
    return data


def vdur(sig):
    return len(sig) / VOICE_SR


VOICE = {}  # ключ -> (время старта, сигнал)


def build_timeline():
    """Длительности сцен считаются по длине озвучки."""
    global INTRO, OUTRO, TOTAL, NFRAMES, SCENES_END
    vi = tts(VOICE_INTRO)
    INTRO = max(3.5, 0.3 + vdur(vi) + 0.5)
    VOICE["intro"] = (0.3, vi)
    t0 = INTRO
    for i, sc in enumerate(SCENES):
        q, a = tts(sc["vq"]), tts(sc["va"])
        sc["start"] = t0
        sc["cd"] = max(1.2, 0.35 + vdur(q) + 0.25)      # старт таймера после вопроса
        sc["reveal"] = sc["cd"] + COUNTDOWN
        sc["dur"] = sc["reveal"] + max(4.0, 0.25 + vdur(a) + 0.7)
        VOICE[f"q{i}"] = (t0 + 0.35, q)
        VOICE[f"a{i}"] = (t0 + sc["reveal"] + 0.25, a)
        t0 += sc["dur"]
    SCENES_END = t0
    vo = tts(VOICE_OUTRO)
    VOICE["outro"] = (SCENES_END + 0.3, vo)
    OUTRO = max(4.5, 0.3 + vdur(vo) + 1.3)
    TOTAL = SCENES_END + OUTRO
    NFRAMES = int(round(TOTAL * FPS))


# ---------------------------------------------------------------- утилиты
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, start, dur):
    return clamp((t - start) / dur)


def ease_out(x):
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def back_out(x):
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def wrap(text, f, maxw):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if f.getlength(test) <= maxw:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


_tc = {}


def text_img(s, fname, size, fill):
    k = (s, fname, size, fill)
    if k not in _tc:
        f = font(fname, size)
        l, t, r, b = f.getbbox(s)
        im = Image.new("RGBA", (r - l + 8, b - t + 8), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((4 - l, 4 - t), s, font=f, fill=fill + (255,))
        _tc[k] = im
    return _tc[k]


def paste_alpha(base, im, x, y, alpha):
    if alpha <= 0.01:
        return
    if alpha < 0.99:
        im = im.copy()
        a = im.getchannel("A").point(lambda v: int(v * alpha))
        im.putalpha(a)
    base.alpha_composite(im, (int(x), int(y)))


def text(base, s, fname, size, fill, cx, y, alpha=1.0, scale=1.0):
    """Текст по центру cx, верх на y."""
    im = text_img(s, fname, size, fill)
    if abs(scale - 1) > 0.01:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    paste_alpha(base, im, cx - im.width / 2, y, alpha)
    return im.height


def para(base, s, fname, size, fill, cx, y, maxw, alpha=1.0, lh=1.25):
    lines = wrap(s, font(fname, size), maxw)
    for i, ln in enumerate(lines):
        text(base, ln, fname, size, fill, cx, y + i * size * lh, alpha)
    return len(lines) * size * lh


def layer():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def comp(base, lay, alpha=1.0):
    if alpha < 0.99:
        lay.putalpha(lay.getchannel("A").point(lambda v: int(v * alpha)))
    base.alpha_composite(lay)


# ---------------------------------------------------------------- фон
def make_background():
    # вертикальный градиент
    g = np.linspace(0, 1, H)[:, None]
    top, bot = np.array(NAVY, float), np.array(NAVY_DEEP, float)
    arr = (top * (1 - g) + bot * g)[:, None, :].repeat(W, axis=1)
    # мягкое свечение сверху
    yy, xx = np.mgrid[0:H, 0:W]
    glow = np.exp(-(((xx - W / 2) / 700) ** 2 + ((yy - 300) / 600) ** 2))
    arr += glow[..., None] * np.array([30, 40, 60])
    bg = Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGBA")

    # узор гирих (8-конечные звёзды), рисуем x2 и уменьшаем — сглаживание
    S = 2
    PW, PH = W * S, (H + 400) * S
    pat = Image.new("RGBA", (PW, PH), (0, 0, 0, 0))
    d = ImageDraw.Draw(pat)
    step = 180 * S
    r = 62 * S
    col = GOLD + (34,)
    for j in range(-1, PH // step + 2):
        for i in range(-1, PW // step + 2):
            cx, cy = i * step + (step // 2 if j % 2 else 0), j * step
            for rot in (0, 45):
                pts = [(cx + r * math.cos(math.radians(rot + 45 + 90 * k)),
                        cy + r * math.sin(math.radians(rot + 45 + 90 * k))) for k in range(4)]
                d.polygon(pts, outline=col, width=2 * S)
            d.ellipse([cx - 10 * S, cy - 10 * S, cx + 10 * S, cy + 10 * S], outline=TURQ + (40,), width=2 * S)
    pat = pat.resize((W, H + 400), Image.LANCZOS)

    # виньетка
    vig = np.clip(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2, 0, 1)
    vig_img = Image.fromarray((vig * 170).astype(np.uint8))
    vig_layer = Image.new("RGBA", (W, H), (0, 0, 0, 255))
    vig_layer.putalpha(vig_img)
    return bg, pat, vig_layer


BG, PATTERN, VIGNETTE = make_background()


def background(t):
    f = BG.copy()
    off = int((t * 14) % 360)  # медленный дрейф узора
    f.alpha_composite(PATTERN.crop((0, off, W, off + H)))
    f.alpha_composite(VIGNETTE)
    return f


# ---------------------------------------------------------------- общие элементы
def progress_bar(base, idx, local):
    d = ImageDraw.Draw(base)
    n, x0, x1, y = len(SCENES), 90, W - 90, 150
    gap = 14
    seg = (x1 - x0 - gap * (n - 1)) / n
    for i in range(n):
        a = x0 + i * (seg + gap)
        d.rounded_rectangle([a, y, a + seg, y + 10], 5, fill=(255, 255, 255, 60))
        p = 1 if i < idx else (local / SCENES[i]["dur"] if i == idx else 0)
        if p > 0:
            d.rounded_rectangle([a, y, a + seg * p, y + 10], 5, fill=GOLD + (255,))


def chip(base, s, cy, alpha, color=GOLD):
    im = text_img(s, BOLD, 34, NAVY_DEEP)
    pw, ph = im.width + 56, im.height + 26
    lay = layer()
    d = ImageDraw.Draw(lay)
    x = W / 2 - pw / 2
    d.rounded_rectangle([x, cy, x + pw, cy + ph], ph // 2, fill=color + (255,))
    lay.alpha_composite(im, (int(x + 28), int(cy + 13)))
    comp(base, lay, alpha)


def countdown(base, t, cx, cy):
    """t: 0..2.4 (три цифры по 0.8 с)."""
    if t < 0 or t > 2.4:
        return
    lay = layer()
    d = ImageDraw.Draw(lay)
    R = 160
    d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(255, 255, 255, 50), width=14)
    frac = 1 - t / 2.4
    d.arc([cx - R, cy - R, cx + R, cy + R], -90, -90 + 360 * frac, fill=TURQ + (255,), width=14)
    comp(base, lay, 1.0)
    k = int(t // 0.8)
    lt = (t % 0.8) / 0.8
    n = str(3 - k)
    sc = 1.35 - 0.35 * ease_out(clamp(lt * 3))
    im = text_img(n, BOLD, 190, WHITE)
    im2 = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    paste_alpha(base, im2, cx - im2.width / 2, cy - im2.height / 2 - 8, 1.0 - 0.3 * lt)


# ---------------------------------------------------------------- визуалы ответов
def vis_algebra(base, t, cy):
    s = "x² + 10x = 39"
    n = int(clamp(t / 1.2) * len(s) + 0.999)
    shown = s[:n]
    full = text_img(s, BOLD, 104, CREAM)
    x0 = W / 2 - full.width / 2
    if shown:
        im = text_img(shown, BOLD, 104, CREAM)
        paste_alpha(base, im, x0, cy - 110, 1)
    if t > 1.5:
        a = ease_out(prog(t, 1.5, 0.5))
        text(base, "x = 3", BOLD, 120, GOLD_LIGHT, W / 2, cy + 40 + 30 * (1 - a), a)
    lay = layer()
    d = ImageDraw.Draw(lay)
    w = full.width * ease_out(prog(t, 1.2, 0.4))
    d.line([W / 2 - w / 2, cy + 15, W / 2 + w / 2, cy + 15], fill=GOLD + (200,), width=4)
    comp(base, lay)


def vis_orbits(base, t, cy):
    S = 2
    size = 760
    lay = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size * S / 2
    a = ease_out(prog(t, 0, 0.6))
    d.ellipse([c - 52 * S, c - 52 * S, c + 52 * S, c + 52 * S], fill=GOLD_LIGHT + (255,))
    d.ellipse([c - 80 * S, c - 80 * S, c + 80 * S, c + 80 * S], outline=GOLD + (90,), width=3 * S)
    for i, (rx, sp, col, pr) in enumerate([(150, 1.6, TURQ, 14), (240, 1.0, CREAM, 18), (340, 0.6, GOLD, 22)]):
        rx2, ry2 = rx * a * S, rx * 0.42 * a * S
        d.ellipse([c - rx2, c - ry2, c + rx2, c + ry2], outline=(255, 255, 255, 80), width=2 * S)
        ang = t * sp * 2 + i * 2.1
        px, py = c + rx2 * math.cos(ang), c + ry2 * math.sin(ang)
        d.ellipse([px - pr * S, py - pr * S, px + pr * S, py + pr * S], fill=col + (255,))
    lay = lay.resize((size, size), Image.LANCZOS)
    paste_alpha(base, lay, W / 2 - size / 2, cy - size / 2, a)


def vis_globe(base, t, cy):
    S = 2
    R = 230
    size = (R + 20) * 2
    lay = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size * S / 2
    r = R * S
    a = ease_out(prog(t, 0, 0.5))
    d.ellipse([c - r, c - r, c + r, c + r], fill=(20, 60, 110, 255), outline=TURQ + (255,), width=4 * S)
    for k in range(1, 4):  # параллели
        yk = r * k / 4
        hw = math.sqrt(r * r - yk * yk)
        for sgn in (-1, 1):
            d.ellipse([c - hw, c + sgn * yk - hw * 0.12, c + hw, c + sgn * yk + hw * 0.12], outline=TURQ + (110,), width=2 * S)
    for k in range(6):  # меридианы вращаются
        ph = (t * 0.6 + k * math.pi / 6) % math.pi
        wx = abs(r * math.cos(ph))
        d.ellipse([c - wx, c - r, c + wx, c + r], outline=TURQ + (110,), width=2 * S)
    # гора и луч (метод Беруни)
    ga = ease_out(prog(t, 0.6, 0.6))
    top = (c, c - r - 18 * S * ga)
    d.polygon([(c - 26 * S, c - r + 6 * S), top, (c + 26 * S, c - r + 6 * S)], fill=GOLD_LIGHT + (255,))
    if ga > 0:
        d.line([top, (c + r * 0.95 * ga, c - r * 0.3 * ga)], fill=GOLD_LIGHT + (220,), width=3 * S)
        d.line([(c, c), (c, c - r)], fill=(255, 255, 255, 140), width=2 * S)
    lay = lay.resize((size, size), Image.LANCZOS)
    paste_alpha(base, lay, W / 2 - size / 2, cy - size / 2 - 60, a)
    # счётчик
    v = 6340 * ease_out(prog(t, 0.6, 1.6))
    if t > 0.6:
        s = f"{int(v):,}".replace(",", " ") + " км"
        text(base, s, BOLD, 84, GOLD_LIGHT, W / 2, cy + R - 20, 1)


def vis_books(base, t, cy):
    lay = layer()
    d = ImageDraw.Draw(lay)
    cols = [TURQ, GOLD, (180, 60, 70), (70, 130, 90), CREAM]
    bw, bh, gap = 108, 330, 22
    total = 5 * bw + 4 * gap
    x0 = W / 2 - total / 2
    roman = ["I", "II", "III", "IV", "V"]
    for i in range(5):
        p = back_out(prog(t, 0.15 * i, 0.5))
        if p <= 0:
            continue
        x = x0 + i * (bw + gap)
        ytop = cy - bh / 2 + (1 - p) * 260
        d.rounded_rectangle([x, ytop, x + bw, ytop + bh], 10, fill=cols[i] + (255,))
        d.rectangle([x, ytop + 40, x + bw, ytop + 52], fill=NAVY_DEEP + (140,))
        d.rectangle([x, ytop + bh - 52, x + bw, ytop + bh - 40], fill=NAVY_DEEP + (140,))
        im = text_img(roman[i], SERIF_B, 54, NAVY_DEEP)
        lay.alpha_composite(im, (int(x + bw / 2 - im.width / 2), int(ytop + bh / 2 - im.height / 2)))
    d.rounded_rectangle([x0 - 30, cy + bh / 2 + 4, x0 + total + 30, cy + bh / 2 + 20], 6, fill=GOLD + (200,))
    comp(base, lay)


def vis_stars(base, t, cy):
    lay = layer()
    d = ImageDraw.Draw(lay)
    rng = np.random.default_rng(7)
    a = ease_out(prog(t, 0, 0.5))
    for i in range(90):
        x = rng.uniform(120, W - 120)
        y = rng.uniform(cy - 300, cy + 220)
        ph = rng.uniform(0, 6.28)
        r = rng.uniform(1.5, 4.5)
        tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 4 + ph))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, int(255 * tw * a)))
    # дуга секстанта (обсерватория Улугбека)
    R = 300
    cx, cyy = W / 2, cy + 150
    sw = 180 * ease_out(prog(t, 0.2, 1.0))
    d.arc([cx - R, cyy - R, cx + R, cyy + R], 180, 180 + sw, fill=GOLD_LIGHT + (255,), width=10)
    for k in range(0, 19):
        ang = math.radians(180 + k * 10)
        if k * 10 > sw:
            break
        r1, r2 = R - 6, R - (34 if k % 3 == 0 else 20)
        d.line([cx + r1 * math.cos(ang), cyy + r1 * math.sin(ang), cx + r2 * math.cos(ang), cyy + r2 * math.sin(ang)],
               fill=GOLD + (230,), width=4)
    comp(base, lay)
    v = int(1018 * ease_out(prog(t, 0.4, 1.6)))
    if t > 0.4:
        text(base, f"{v} звёзд", BOLD, 84, GOLD_LIGHT, W / 2, cy + 185, 1)


VIS = dict(algebra=vis_algebra, orbits=vis_orbits, globe=vis_globe, books=vis_books, stars=vis_stars)


# ---------------------------------------------------------------- сцены
def draw_intro(f, t):
    a_out = 1 - prog(t, INTRO - 0.35, 0.35)
    a1 = ease_out(prog(t, 0.1, 0.6))
    chip(f, "ВИКТОРИНА", 520 - 40 * (1 - a1), a1 * a_out, TURQ)
    a2 = back_out(prog(t, 0.35, 0.6))
    text(f, "УГАДАЙ", BOLD, 150, WHITE, W / 2, 650, clamp(a2) * a_out, scale=0.6 + 0.4 * a2)
    text(f, "УЧЁНОГО", BOLD, 150, GOLD_LIGHT, W / 2, 820, clamp(a2) * a_out, scale=0.6 + 0.4 * a2)
    a3 = ease_out(prog(t, 0.9, 0.6))
    para(f, "5 гениев с земли Узбекистана", REG, 52, CREAM, W / 2, 1040 + 30 * (1 - a3), 860, a3 * a_out)
    a4 = ease_out(prog(t, 1.6, 0.5))
    pulse = 1 + 0.04 * math.sin(t * 8)
    text(f, "Успей ответить за 3 секунды!", BOLD, 44, TURQ, W / 2, 1220, a4 * a_out, scale=pulse)


def draw_scene(f, i, t):
    sc = SCENES[i]
    progress_bar(f, i, t)
    REVEAL = sc["reveal"]
    a_out = 1 - prog(t, sc["dur"] - 0.35, 0.35)
    if t < REVEAL:
        q_out = 1 - prog(t, REVEAL - 0.25, 0.25)
        a = ease_out(prog(t, 0, 0.4))
        chip(f, f"ВОПРОС {i + 1} / {len(SCENES)}", 300 - 30 * (1 - a), a * q_out)
        b = ease_out(prog(t, 0.2, 0.5))
        h = para(f, sc["q"], BOLD, 68, WHITE, W / 2, 440 + 40 * (1 - b), 880, b * q_out, lh=1.22)
        c = ease_out(prog(t, 0.8, 0.4))
        text(f, "Кто это?", REG, 46, TURQ, W / 2, 470 + h, c * q_out)
        countdown(f, t - sc["cd"], W / 2, 1180)
    else:
        rt = t - REVEAL
        # вспышка
        fl = 1 - prog(rt, 0, 0.35)
        if fl > 0:
            lay = Image.new("RGBA", (W, H), GOLD_LIGHT + (int(110 * fl),))
            f.alpha_composite(lay)
        a = ease_out(prog(rt, 0, 0.3))
        chip(f, "ОТВЕТ", 300, a * a_out, TURQ)
        b = back_out(prog(rt, 0.05, 0.5))
        size = 92
        while font(SERIF_B, size).getlength(sc["name"]) > 860:
            size -= 2
        text(f, sc["name"], SERIF_B, size, GOLD_LIGHT, W / 2, 410, clamp(b) * a_out, scale=0.7 + 0.3 * b)
        c = ease_out(prog(rt, 0.25, 0.4))
        text(f, sc["sub"], REG, 42, SOFT, W / 2, 535 + 20 * (1 - c), c * a_out)
        # визуал
        vis_layer = layer()
        VIS[sc["vis"]](vis_layer, rt, 930)
        comp(f, vis_layer, a_out)
        d = ease_out(prog(rt, 1.0, 0.5))
        para(f, sc["fact"], REG, 48, CREAM, W / 2, 1330 + 30 * (1 - d), 860, d * a_out, lh=1.3)


def draw_outro(f, t):
    a = back_out(prog(t, 0.0, 0.6))
    text(f, "Сколько угадал?", BOLD, 96, WHITE, W / 2, 380, clamp(a), scale=0.7 + 0.3 * a)
    names = [s["name"] for s in SCENES]
    for k, nm in enumerate(names):
        p = ease_out(prog(t, 0.4 + 0.15 * k, 0.4))
        y = 560 + k * 92
        text(f, f"{k + 1}. {nm}", REG, 48, CREAM, W / 2 + 40 * (1 - p), y, p)
    b = ease_out(prog(t, 1.4, 0.5))
    pulse = 1 + 0.05 * math.sin(t * 7)
    chip(f, "Пиши счёт в комментариях: 0–5", 1100 + 30 * (1 - b), b, GOLD)
    c = ease_out(prog(t, 1.9, 0.5))
    text(f, "Сохрани и проверь друзей", BOLD, 46, TURQ, W / 2, 1230, c, scale=pulse)
    e = ease_out(prog(t, 2.4, 0.5))
    text(f, "Tabiiy Intellekt", SERIF_B, 54, GOLD, W / 2, 1380, e)
    fo = prog(t, OUTRO - 0.5, 0.5)
    if fo > 0:
        f.alpha_composite(Image.new("RGBA", (W, H), NAVY_DEEP + (int(255 * fo),)))


def render_frame(n):
    t = n / FPS
    f = background(t)
    if t < INTRO:
        draw_intro(f, t)
    elif t < SCENES_END:
        i = max(k for k, sc in enumerate(SCENES) if sc["start"] <= t)
        draw_scene(f, i, t - SCENES[i]["start"])
    else:
        draw_outro(f, t - SCENES_END)
    return f.convert("RGB")


# ---------------------------------------------------------------- звук
def make_audio():
    n = int(TOTAL * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    bpm = 104
    beat = 60 / bpm

    # пэд: смена аккордов каждые 2 такта (Am - F - C - G)
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 261.63, 329.63], [196.0, 246.94, 293.66]]
    bar = beat * 4
    for ci in range(int(TOTAL / (bar * 2)) + 1):
        s, e = ci * bar * 2, (ci + 1) * bar * 2
        i0, i1 = int(s * SR), min(n, int(e * SR))
        if i0 >= n:
            break
        tt = t[i0:i1] - s
        env = np.minimum(1, tt / 0.4) * np.minimum(1, (e - s - tt) / 0.4)
        for fr in chords[ci % 4]:
            out[i0:i1] += 0.05 * env * (np.sin(2 * np.pi * fr * tt) + 0.3 * np.sin(2 * np.pi * fr * 2.003 * tt))

    def add(sig, at, gain=1.0):
        i0 = int(at * SR)
        if i0 >= n:
            return
        m = min(len(sig), n - i0)
        out[i0:i0 + m] += gain * sig[:m]

    # мягкая бочка и шейкер
    kt = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 90 * np.exp(-kt * 30)) * kt) * np.exp(-kt * 14)
    rng = np.random.default_rng(1)
    st = np.arange(int(0.05 * SR)) / SR
    shaker = rng.normal(0, 1, len(st)) * np.exp(-st * 90)
    shaker = np.diff(shaker, prepend=0)
    for b in range(int(TOTAL / beat)):
        at = b * beat
        if at > TOTAL - 1.2:
            break
        add(kick, at, 0.32)
        add(shaker, at + beat / 2, 0.05)

    # тики таймера и колокольчик ответа
    ct = np.arange(int(0.08 * SR)) / SR
    tick = np.sin(2 * np.pi * 1600 * ct) * np.exp(-ct * 60)
    bt = np.arange(int(1.6 * SR)) / SR
    bell = sum(a * np.sin(2 * np.pi * 880 * m * bt) * np.exp(-bt * d)
               for a, m, d in [(1, 1, 3), (0.5, 2.0, 5), (0.3, 3.01, 7), (0.2, 4.2, 9)])
    wt = np.arange(int(0.5 * SR)) / SR
    whoosh = rng.normal(0, 1, len(wt))
    whoosh = np.convolve(whoosh, np.ones(30) / 30, mode="same") * np.sin(np.pi * wt / wt[-1]) ** 2
    for sc in SCENES:
        s0 = sc["start"]
        add(whoosh, s0 - 0.25, 0.5)
        for k in range(3):
            add(tick, s0 + sc["cd"] + 0.8 * k, 0.35)
        add(bell, s0 + sc["reveal"], 0.22)
    add(whoosh, SCENES_END - 0.25, 0.5)
    add(bell, SCENES_END + 0.1, 0.18)

    # общий фейд и нормализация музыки
    out *= np.minimum(1, t / 0.5) * np.minimum(1, (TOTAL - t) / 1.0)
    out = out / np.max(np.abs(out)) * 0.6

    # голос + приглушение музыки под ним (ducking)
    voice = np.zeros(n)
    for start, sig in VOICE.values():
        x_old = np.arange(len(sig)) / VOICE_SR
        x_new = np.arange(int(len(sig) / VOICE_SR * SR)) / SR
        up = np.interp(x_new, x_old, sig)
        i0 = int(start * SR)
        m = min(len(up), n - i0)
        voice[i0:i0 + m] += up[:m]
    voice = voice / (np.max(np.abs(voice)) + 1e-9) * 0.95
    env = (np.abs(voice) > 0.02).astype(float)
    k = int(0.25 * SR)
    env = np.convolve(env, np.ones(k) / k, mode="same").clip(0, 1)
    env = np.convolve(env, np.ones(k) / k, mode="same").clip(0, 1)
    out = out * (1 - 0.65 * env) + voice
    out = out / np.max(np.abs(out)) * 0.9
    pcm = (out * 32767).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=1)
    with wave.open(WAV, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(stereo.tobytes())


def main():
    make_audio()
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", WAV,
           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-movflags", "+faststart", OUT]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(NFRAMES):
        p.stdin.write(render_frame(n).tobytes())
        if n % 150 == 0:
            print(f"кадр {n}/{NFRAMES}", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(WAV)
    print("готово:", OUT)


if __name__ == "__main__":
    import sys
    build_timeline()
    print(f"длительность: {TOTAL:.1f} с", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--preview":
        # контрольные кадры: python3 make_reel.py --preview 2 7 12 ...
        for s in sys.argv[2:]:
            render_frame(int(float(s) * FPS)).save(os.path.join(HERE, f"_preview_{s}.png"))
    else:
        main()

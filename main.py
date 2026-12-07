import asyncio
import base64
import io
import json
import logging
import os
import random
import re
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable
from urllib.parse import quote

import aiohttp
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart, CommandObject
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from google import genai
from google.genai import types
from pydantic import BaseModel

try:  # ixtiyoriy: Hugging Face Space orqali tekin video
    from gradio_client import Client as GradioClient, handle_file
except Exception:  # gradio_client o'rnatilmagan bo'lsa ham bot ishlayveradi
    GradioClient = None
    handle_file = None

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------- sozlamalar
BOT_TOKEN = os.environ["BOT_TOKEN"]
PORT = int(os.environ.get("PORT", "8080"))

# Gemini modellari. Suhbat uchun kuchliroq, "rejissyor" (rasm/chat tanlash) uchun arzonroq model.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
ROUTER_MODEL = os.environ.get("ROUTER_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite"]  # asosiysi limit/xato bersa, shularga o'tadi
MODELS = list(dict.fromkeys([MODEL] + FALLBACK_MODELS))
ROUTER_MODELS = list(dict.fromkeys([ROUTER_MODEL] + FALLBACK_MODELS[::-1]))
ENABLE_SEARCH = os.environ.get("ENABLE_SEARCH", "1") == "1"  # Google Search (internetdan qidirish)

CF_ID = os.environ.get("CF_ACCOUNT_ID", "")
CF_TOKEN = os.environ.get("CF_API_TOKEN", "")
CF_STEPS = min(int(os.environ.get("CF_STEPS", "8")), 8)  # 8 = eng yuqori sifat (Cloudflare maksimumi)
CF_LIMIT = int(os.environ.get("CF_DAILY_LIMIT", "90"))  # 8 qadamda kuniga ~100 ta rasm chiqadi
POLISH = os.environ.get("POLISH", "1") == "1"  # rasmni yengil o'tkirlash va rangini jonlantirish (ffmpeg)
ANIM_SECONDS = int(os.environ.get("ANIM_SECONDS", "6"))
AI_VIDEO = os.environ.get("ENABLE_AI_VIDEO", "0") == "1"  # AI video tugmasi (standart: o'chiq)
POLL_KEY = os.environ.get("POLLINATIONS_API_KEY", "")  # enter.pollinations.ai dan (bepul)
# Video modellari ketma-ket sinaladi (vergul bilan). Pullik model 402 bersa, keyingisiga o'tadi.
# Ro'yxatni /vmodels bilan ko'ring. Yangi akkaunt faqat "Quest" balansini sarflaydi.
VIDEO_MODELS = [
    x.strip()
    for x in os.environ.get("VIDEO_MODELS", os.environ.get("VIDEO_MODEL", "nova-reel,grok-video")).split(",")
    if x.strip()
]
VIDEO_SECONDS = os.environ.get("VIDEO_SECONDS", "5")
VIDEO_LIMIT = int(os.environ.get("VIDEO_DAILY_LIMIT", "3"))  # kuniga nechta video (kredit tejash uchun)

# Hugging Face Space (ixtiyoriy, tekin rasm->video). Ishlashi uchun HF_TOKEN va HF_SPACE kerak.
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_SPACE = os.environ.get("HF_SPACE", "")  # masalan: "owner/space-name"
HF_API_NAME = os.environ.get("HF_API_NAME", "/generate")  # Client(...).view_api() dan oling
HF_LIMIT = int(os.environ.get("HF_DAILY_LIMIT", "2"))

PUBLIC_BASE = (os.environ.get("PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL", "")).rstrip("/")
SHOW_PROVIDER = os.environ.get("SHOW_PROVIDER", "1") == "1"
# Faqat o'zingiz uchun: Telegram ID(lar). BO'SH BO'LSA BOT HECH KIMGA JAVOB BERMAYDI.
ALLOWED = {
    int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x
}

bot = Bot(BOT_TOKEN)
dp = Dispatcher()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
HISTORY: dict[int, list[types.Content]] = {}
MAX_TURNS = 40
img_sem = asyncio.Semaphore(2)
vid_sem = asyncio.Semaphore(1)
anim_sem = asyncio.Semaphore(1)  # ffmpeg xotirani ko'p oladi: bittadan


# ============================================================ GEMINI YORDAMCHILARI
def retryable(e: Exception) -> bool:
    """Limit tugagan, model topilmadi yoki vaqtincha band bo'lsa: keyingi modelga o'tamiz."""
    s = str(e)
    return any(k in s for k in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "503", "UNAVAILABLE"))


async def gen(models: list[str], **kw):
    """Modellarni ketma-ket sinaydi. Birinchisi limit/xato bersa, keyingisiga o'tadi."""
    last: Exception | None = None
    for m in models:
        try:
            return await client.aio.models.generate_content(model=m, **kw)
        except Exception as e:
            if retryable(e):
                logging.warning("Gemini '%s' ishlamadi (%s), keyingisiga o'tilmoqda", m, str(e)[:120])
                last = e
                continue
            raise
    raise last if last else RuntimeError("Gemini modeli topilmadi")


def err_text(e: Exception) -> str:
    s = str(e)
    if "429" in s or "RESOURCE_EXHAUSTED" in s:
        return "Gemini limiti tugagan. Birozdan keyin urinib ko'ring."
    return s[:300]


# ======================================================= GENERATORLAR (ROUTER)
SIZES = {"square": (1024, 1024), "landscape": (1344, 768), "portrait": (768, 1344)}
STYLES = {"photo", "anime", "art", "text", "any"}


class ProviderError(Exception):
    def __init__(self, msg: str, cooldown: int = 300):
        super().__init__(msg)
        self.cooldown = cooldown


@dataclass
class Provider:
    name: str
    call: Callable[..., Awaitable[bytes]]
    enabled: bool
    limit: int | None  # kunlik limit (None = cheklanmagan, xato bo'lsa kutish)
    styles: dict  # uslub -> ball (qaysi uslubda kuchli)
    aspect_ok: bool  # kenglik/balandlikni qo'llab-quvvatlaydimi
    used: int = 0
    day: str = ""
    cooldown_until: float = 0.0

    def _roll(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")  # limit 00:00 UTC da yangilanadi
        if self.day != today:
            self.day, self.used = today, 0

    def available(self) -> bool:
        self._roll()
        if not self.enabled or time.time() < self.cooldown_until:
            return False
        return self.limit is None or self.used < self.limit

    def status(self) -> str:
        self._roll()
        if not self.enabled:
            return "o'chiq (kalit yo'q)"
        if time.time() < self.cooldown_until:
            return f"kutmoqda ({int(self.cooldown_until - time.time())} s)"
        if self.limit is not None:
            return f"faol, {self.used}/{self.limit} ishlatilgan"
        return f"faol, bugun {self.used} ta"


def is_image(data: bytes) -> bool:
    return data[:3] == b"\xff\xd8\xff" or data[:4] == b"\x89PNG" or data[:4] == b"RIFF"


def is_mp4(data: bytes) -> bool:
    return len(data) > 12 and data[4:8] == b"ftyp"


def pollinations(model: str):
    async def run(prompt: str, aspect: str) -> bytes:
        w, h = SIZES.get(aspect, SIZES["square"])
        params = {
            "width": w, "height": h, "seed": random.randint(1, 10**6),
            "model": model, "nologo": "true", "private": "true",
        }
        headers = {}
        if POLL_KEY:  # yangi birlashgan API (kalit bilan)
            url = f"https://gen.pollinations.ai/image/{quote(prompt[:600])}"
            headers["Authorization"] = f"Bearer {POLL_KEY}"
        else:  # eski anonim API (qattiq cheklangan bo'lishi mumkin)
            url = f"https://image.pollinations.ai/prompt/{quote(prompt[:600])}"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as s:
            async with s.get(url, params=params, headers=headers) as r:
                data = await r.read()
                if r.status == 429:
                    raise ProviderError("429 (limit)", 600)
                if r.status != 200 or not is_image(data):
                    raise ProviderError(f"HTTP {r.status}", 300)
                return data

    return run


async def cloudflare_flux(prompt: str, aspect: str) -> bytes:
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{CF_ID}"
        "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as s:
        async with s.post(
            url,
            headers={"Authorization": f"Bearer {CF_TOKEN}"},
            json={"prompt": prompt[:1800], "steps": CF_STEPS},
        ) as r:
            if r.status == 429:
                raise ProviderError("429 (limit)", 600)
            if r.status in (401, 403):
                raise ProviderError(f"HTTP {r.status} (token, ruxsat yoki tarif)", 3600)
            if r.status != 200:
                raise ProviderError(f"HTTP {r.status}", 300)
            if r.headers.get("Content-Type", "").startswith("image/"):
                return await r.read()
            data = await r.json()
            b64 = (data.get("result") or {}).get("image")
            if not b64:
                raise ProviderError("bo'sh javob", 300)
            return base64.b64decode(b64)


PROVIDERS: list[Provider] = [
    Provider("Cloudflare FLUX", cloudflare_flux, bool(CF_ID and CF_TOKEN), CF_LIMIT,
             {"photo": 3, "art": 2, "anime": 1, "text": 2, "any": 2}, False),
    Provider("Pollinations FLUX", pollinations("flux"), True, None,
             {"photo": 2, "art": 3, "anime": 2, "text": 1, "any": 2}, True),
    Provider("Pollinations Turbo", pollinations("turbo"), True, None,
             {"photo": 1, "art": 1, "anime": 1, "text": 0, "any": 1}, True),
    # Yangi rasm generatori qo'shish: shu yerga yana bitta Provider(...) qo'shiladi.
]


def pick(style: str, aspect: str, exclude: set) -> Provider | None:
    cands = [p for p in PROVIDERS if p.available() and p.name not in exclude]
    if not cands:
        return None

    def score(p: Provider) -> float:
        s = p.styles.get(style, p.styles.get("any", 1))
        if aspect != "square" and not p.aspect_ok:
            s -= 3  # so'ralgan o'lchamni bilmaydigan generator kam tanlanadi
        if p.limit:
            s += (p.limit - p.used) / p.limit  # limiti ko'p qolganga ustunlik
        return s + random.random() * 0.3

    return max(cands, key=score)


async def generate_image(prompt: str, style: str, aspect: str):
    """Eng mosini tanlaydi, xato bo'lsa keyingisiga o'tadi. -> (nom, bayt, xatolar)"""
    tried: set = set()
    errors: list[str] = []
    while True:
        p = pick(style, aspect, tried)
        if p is None:
            return None, None, errors
        tried.add(p.name)
        try:
            data = await p.call(prompt, aspect)
            p.used += 1
            return p.name, data, errors
        except ProviderError as e:
            p.cooldown_until = time.time() + e.cooldown
            errors.append(f"{p.name}: {e}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            p.cooldown_until = time.time() + 120
            errors.append(f"{p.name}: {type(e).__name__}")
        except Exception as e:  # kutilmagan xato
            logging.exception("Generator xatosi: %s", p.name)
            p.cooldown_until = time.time() + 300
            errors.append(f"{p.name}: {str(e)[:80]}")


# ---------------------------------------------- VIDEO (rasm -> video) generatorlari
async def pollinations_video(image_url: str, prompt: str, aspect: str) -> bytes:
    if not POLL_KEY:
        raise ProviderError("POLLINATIONS_API_KEY kiritilmagan", 3600)
    url = f"https://gen.pollinations.ai/video/{quote(prompt[:500])}"
    headers = {"Authorization": f"Bearer {POLL_KEY}"}
    errors: list[str] = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=420)) as s:
        for model in VIDEO_MODELS:
            params = {"model": model, "duration": VIDEO_SECONDS, "image[0]": image_url}
            if aspect == "landscape":
                params["aspectRatio"] = "16:9"
            elif aspect == "portrait":
                params["aspectRatio"] = "9:16"
            async with s.get(url, params=params, headers=headers) as r:
                data = await r.read()
                if r.status == 429:
                    raise ProviderError("429 (limit)", 900)
                if r.status == 200 and is_mp4(data):
                    return data
                snippet = data[:600].decode("utf-8", "ignore").replace("\n", " ")
                errors.append(f"{model}: HTTP {r.status} {snippet[:420]}")
                if r.status in (401, 403):
                    break  # kalit muammosi: boshqa model yordam bermaydi
    # Pullik/balans muammosi (402) bo'lsa uzoqroq kutamiz, boshqa xatolarda qisqa
    cooldown = 1800 if any("HTTP 402" in e for e in errors) else 300
    raise ProviderError(" | ".join(errors) or "javob kelmadi", cooldown)


def _video_path(res) -> str | None:
    """gradio_client natijasidan video fayl yo'lini ajratib oladi."""
    if isinstance(res, (list, tuple)):
        res = res[0] if res else None
    if isinstance(res, dict):
        res = res.get("video") or res.get("path") or res.get("value")
        if isinstance(res, dict):
            res = res.get("path")
    return res if isinstance(res, str) else None


async def hf_video(image_url: str, prompt: str, aspect: str) -> bytes:
    """Hugging Face Space orqali rasm -> video (ZeroGPU kunlik kvotasi hisobidan)."""
    if GradioClient is None:
        raise ProviderError("gradio_client o'rnatilmagan", 3600)

    def run() -> bytes:
        c = GradioClient(HF_SPACE, token=HF_TOKEN)
        # Parametrlar tartibi Spacega bog'liq: c.view_api() natijasiga qarab moslang.
        res = c.predict(handle_file(image_url), prompt, api_name=HF_API_NAME)
        path = _video_path(res)
        if not path:
            raise RuntimeError("video fayl topilmadi")
        with open(path, "rb") as f:
            return f.read()

    try:
        data = await asyncio.wait_for(asyncio.to_thread(run), timeout=420)
    except Exception as e:
        raise ProviderError(str(e)[:150], 900)
    if not is_mp4(data):
        raise ProviderError("javob video emas", 900)
    return data


VIDEO_PROVIDERS: list[Provider] = [
    Provider("Pollinations Video", pollinations_video, bool(POLL_KEY), VIDEO_LIMIT, {}, True),
    Provider("HF Video", hf_video, bool(HF_TOKEN and HF_SPACE and GradioClient), HF_LIMIT, {}, True),
    # Yangi video generatori qo'shish: shu yerga yana bitta Provider(...) qo'shiladi.
]


async def generate_video(image_url: str, prompt: str, aspect: str):
    errors: list[str] = []
    for p in VIDEO_PROVIDERS:
        if not p.available():
            continue
        try:
            data = await p.call(image_url, prompt, aspect)
            p.used += 1
            return p.name, data, errors
        except ProviderError as e:
            p.cooldown_until = time.time() + e.cooldown
            errors.append(f"{p.name}: {e}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            p.cooldown_until = time.time() + 300
            errors.append(f"{p.name}: {type(e).__name__}")
        except Exception as e:
            logging.exception("Video xatosi: %s", p.name)
            p.cooldown_until = time.time() + 300
            errors.append(f"{p.name}: {str(e)[:80]}")
    return None, None, errors


# ======================================= FFMPEG: rasmni yaxshilash va tekin animatsiya
OUT_SIZES = {"square": (720, 720), "landscape": (1280, 720), "portrait": (720, 1280)}


def img_ext(data: bytes) -> str:
    return ".png" if data[:4] == b"\x89PNG" else ".webp" if data[:4] == b"RIFF" else ".jpg"


def run_ffmpeg(args: list, timeout: int = 240):
    r = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args,
        capture_output=True, timeout=timeout,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", "ignore")[-300:] or "ffmpeg xatosi")


def polish_image(data: bytes) -> bytes:
    """Yengil o'tkirlash + rang: sifat sezilarli yaxshilanadi, haddan oshirilmaydi."""
    if not POLISH:
        return data
    try:
        with tempfile.TemporaryDirectory() as d:
            src, out = os.path.join(d, "in" + img_ext(data)), os.path.join(d, "out.jpg")
            with open(src, "wb") as f:
                f.write(data)
            run_ffmpeg([
                "-i", src, "-vf",
                "unsharp=5:5:0.5:5:5:0.0,eq=contrast=1.03:saturation=1.05",
                "-q:v", "2", out,
            ], timeout=120)
            with open(out, "rb") as f:
                res = f.read()
            return res if is_image(res) else data
    except Exception:
        logging.exception("Rasmni yaxshilashda xato (asl rasm qoldirildi)")
        return data


def make_animation(data: bytes, aspect: str, seconds: int = 6) -> bytes:
    """Rasmdan tekin 'jonli' video: yengil yaqinlashish/uzoqlashish yoki yon tomonga siljish (Ken Burns)."""
    ow, oh = OUT_SIZES.get(aspect, OUT_SIZES["square"])
    # Oraliq kattalashtirish 2x emas, 1.5x: Render'ning tekin tarifida xotira kam
    sw, sh = int(ow * 1.5) // 2 * 2, int(oh * 1.5) // 2 * 2
    fps = 25
    frames = seconds * fps
    effect = random.choice(["zin", "zout", "left", "right"])
    cx, cy = "iw/2-iw/zoom/2", "ih/2-ih/zoom/2"
    if effect == "zin":
        z, x, y = f"1+0.14*on/{frames}", cx, cy
    elif effect == "zout":
        z, x, y = f"1+0.14*(1-on/{frames})", cx, cy
    elif effect == "left":
        z, x, y = "1.14", f"(iw-iw/zoom)*(1-on/{frames})", cy
    else:
        z, x, y = "1.14", f"(iw-iw/zoom)*on/{frames}", cy
    vf = (
        f"scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=lanczos,crop={sw}:{sh},"
        f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={ow}x{oh}:fps={fps},format=yuv420p"
    )
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in" + img_ext(data)), os.path.join(d, "out.mp4")
        with open(src, "wb") as f:
            f.write(data)
        run_ffmpeg([
            "-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-movflags", "+faststart", "-an", out,
        ])
        with open(out, "rb") as f:
            return f.read()


# ============================== YARATILGAN RASMLAR (tasdiqlash uchun) VA VAQTINCHALIK URL
IMAGES: dict[str, dict] = {}  # kalit -> {prompt, style, aspect, data, ts}
PUBLIC: dict[str, tuple[bytes, float]] = {}  # token -> (rasm, amal qilish muddati)


def store_image(prompt: str, style: str, aspect: str, data: bytes) -> str:
    now = time.time()
    for k in [k for k, v in IMAGES.items() if now - v["ts"] > 3600]:
        IMAGES.pop(k, None)
    while len(IMAGES) >= 30:
        IMAGES.pop(next(iter(IMAGES)))
    key = uuid.uuid4().hex[:8]
    IMAGES[key] = {"prompt": prompt, "style": style, "aspect": aspect, "data": data, "ts": now}
    return key


def image_keyboard(key: str) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(text="🎞 Animatsiya (tekin)", callback_data=f"a:{key}"),
            InlineKeyboardButton(text="🔄 Boshqa rasm", callback_data=f"r:{key}"),
        ]
    ]
    if AI_VIDEO:
        rows.append([InlineKeyboardButton(text="🎬 AI video", callback_data=f"v:{key}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


async def serve_tmp(request: web.Request) -> web.Response:
    """Video generatori rasmni shu manzildan oladi (taxmin qilib bo'lmaydigan token, qisqa muddat)."""
    token = request.match_info["name"].rsplit(".", 1)[0]
    item = PUBLIC.get(token)
    if not item or item[1] < time.time():
        return web.Response(status=404)
    data = item[0]
    ctype = "image/png" if data[:4] == b"\x89PNG" else "image/webp" if data[:4] == b"RIFF" else "image/jpeg"
    return web.Response(body=data, content_type=ctype)


# ============================================================ GEMINI: REJISSYOR + SUHBAT
# 1) Rejissyor: faqat "rasmmi yoki suhbatmi" ni hal qiladi (qisqa, arzon model).
ROUTER_SYSTEM = (
    "Siz Telegram'dagi yordamchining 'rejissyori'siz. Foydalanuvchi xabarini tahlil qilib, FAQAT JSON qaytaring.\n"
    "- Agar foydalanuvchi rasm chizish/yaratishni so'rasa (yoki oldingi rasmni o'zgartirishni so'rasa): action='image'. "
    "prompt_en — rasm uchun INGLIZCHA prompt. FLUX modeli tabiiy gaplarni yaxshi tushunadi, shuning uchun "
    "teglar ro'yxati emas, 2-4 ta aniq jumla yozing (jami 40-90 so'z): bitta asosiy subyekt va uning aniq tafsilotlari "
    "(kiyim, material, ifoda), muhit va fon, yoritish (masalan: soft golden-hour light, dramatic rim light), "
    "kompozitsiya va kamera, ranglar palitrasi. Uslubga qarab: photo uchun 'shot on a 35mm lens, shallow depth of field, "
    "realistic skin texture, natural colors'; anime uchun 'clean line art, vibrant cel shading, detailed background'; "
    "art uchun rassomlik uslubi va texnikasi; text uchun plakatdagi matnni qo'shtirnoq ichida aynan yozing. "
    "Salbiy gaplar (no, without) ishlatmang, kerakli narsani ijobiy tarzda ayting. "
    "style: photo, anime, art, text yoki any. aspect: square, landscape (gorizontal) yoki portrait (vertikal). "
    "reply — 1 qisqa jumla foydalanuvchi tilida.\n"
    "- Agar to'g'ridan-to'g'ri video so'rasa: action='image' qiling (avval rasm yaratiladi, keyin foydalanuvchi "
    "animatsiya qiladi) va reply'da shuni qisqa ayting.\n"
    "- Boshqa hamma holatda (savol, suhbat, tushuntirish, tarjima, kod va h.k.): action='chat', reply'ni BO'SH qoldiring. "
    "Javobni boshqa model yozadi.\n"
    "Zararli, zo'ravon yoki noqonuniy rasm so'ralsa: action='chat' va reply'da muloyim rad javobi."
)

# 2) Suhbat: to'liq, kuchli javob (+ ixtiyoriy Google Search).
CHAT_SYSTEM = (
    "Siz aqlli, bilimdon va foydali yordamchisiz. Foydalanuvchi qaysi tilda yozsa, shu tilda javob bering. "
    "Savolga to'liq, aniq va tushunarli javob bering; murakkab mavzuda bosqichma-bosqich tushuntiring, "
    "kerak bo'lsa misollar va kod keltiring. Javob oddiy savolda qisqa, murakkab savolda batafsil bo'lsin. "
    "Yangi yoki o'zgaruvchan ma'lumot (yangiliklar, narxlar, sana, ob-havo, so'nggi versiyalar) kerak bo'lsa, "
    "internetdan qidiring. Javobingiz Telegram'da oddiy matn sifatida ko'rinadi, shuning uchun Markdown belgilarini "
    "(**, ##, `) ishlatmang; ro'yxat kerak bo'lsa, '-' yoki raqamlardan foydalaning."
)
PLAIN_SYSTEM = (
    "Foydalanuvchi qaysi tilda yozsa, shu tilda aniq va tushunarli javob bering; kerak bo'lsa batafsil tushuntiring. "
    "Javob Telegram'da oddiy matn bo'lib ko'rinadi: Markdown belgilarini (**, ##, `) ishlatmang."
)


class Plan(BaseModel):
    action: str = "chat"
    reply: str = ""
    prompt_en: str = ""
    style: str = "any"
    aspect: str = "square"


def text_content(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])


def remember(chat_id: int, user_text: str, model_text: str):
    hist = HISTORY.setdefault(chat_id, [])
    hist += [text_content("user", user_text), text_content("model", model_text)]
    del hist[:-MAX_TURNS]
    while hist and hist[0].role != "user":
        hist.pop(0)


async def make_plan(chat_id: int, text: str) -> Plan:
    contents = HISTORY.get(chat_id, []) + [text_content("user", text)]
    resp = await gen(
        ROUTER_MODELS,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=ROUTER_SYSTEM,
            response_mime_type="application/json",
            response_schema=Plan,
        ),
    )
    raw = resp.text or ""
    try:
        data = json.loads(raw)
        plan = Plan(**{k: v for k, v in data.items() if k in Plan.model_fields})
    except Exception:
        plan = Plan(action="chat")  # JSON buzilgan: oddiy suhbat sifatida javob beriladi
    if plan.action not in ("chat", "image"):
        plan.action = "image" if plan.prompt_en else "chat"
    if plan.style not in STYLES:
        plan.style = "any"
    if plan.aspect not in SIZES:
        plan.aspect = "square"
    return plan


def resp_text(resp) -> str:
    """Javob matnini xavfsiz ajratib oladi (resp.text bo'sh bo'lsa, qismlardan yig'adi)."""
    try:
        t = resp.text
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    out: list[str] = []
    for c in (getattr(resp, "candidates", None) or []):
        content = getattr(c, "content", None)
        for part in (getattr(content, "parts", None) or []):
            if getattr(part, "text", None) and not getattr(part, "thought", False):
                out.append(part.text)
    return "".join(out).strip()


def empty_reason(resp) -> str:
    """Nega javob bo'sh kelganini qisqa ko'rsatadi (diagnostika uchun)."""
    try:
        fb = getattr(resp, "prompt_feedback", None)
        block = getattr(fb, "block_reason", None) if fb else None
        cands = getattr(resp, "candidates", None) or []
        fin = cands[0].finish_reason if cands else None
        return f"finish={fin}, block={block}, candidates={len(cands)}"
    except Exception:
        return "noma'lum"


async def chat_reply(chat_id: int, text: str) -> str:
    """Asosiy suhbat javobi: kuchli model + Google Search (bo'lsa). Bo'sh/xato javobda keyingisiga o'tadi."""
    contents = HISTORY.get(chat_id, []) + [text_content("user", text)]
    configs = []
    if ENABLE_SEARCH:
        configs.append(types.GenerateContentConfig(
            system_instruction=CHAT_SYSTEM,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        ))
    configs.append(types.GenerateContentConfig(system_instruction=CHAT_SYSTEM))

    reasons: list[str] = []
    last_err: Exception | None = None
    got_empty = False
    for cfg in configs:
        for m in MODELS:
            try:
                resp = await client.aio.models.generate_content(model=m, contents=contents, config=cfg)
            except Exception as e:
                logging.warning("Suhbat: '%s' xato berdi: %s", m, str(e)[:150])
                last_err = e
                continue
            out = resp_text(resp)
            if out:
                return out
            got_empty = True
            why = f"{m}: {empty_reason(resp)}"
            logging.warning("Suhbat: bo'sh javob (%s)", why)
            reasons.append(why)
    if last_err and not got_empty:
        raise last_err
    return "(Javob bo'sh keldi.) " + "; ".join(reasons[-2:])


async def motion_prompt(image_prompt: str) -> str:
    """Rasmni jonlantirish uchun qisqa 'harakat' prompti (Gemini yozadi)."""
    try:
        resp = await gen(
            ROUTER_MODELS,
            contents=(
                "Write one short English video prompt (max 40 words) to animate this still image: "
                "subtle camera movement and natural motion of the elements, no scene change. "
                f"Image description: {image_prompt}"
            ),
        )
        return (resp.text or "").strip()[:400] or image_prompt[:300]
    except Exception:
        logging.exception("Harakat prompti xatosi")
        return image_prompt[:300]


async def ask_gemini_plain(chat_id: int, parts: list, user_text: str) -> str:
    """Foydalanuvchi rasm/video/havola yuborganda (tushuntirish)."""
    contents = HISTORY.get(chat_id, []) + [types.Content(role="user", parts=parts)]
    resp = await gen(
        MODELS,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=PLAIN_SYSTEM),
    )
    text = resp_text(resp)
    if not text:
        return "(Javob bo'sh keldi.) " + empty_reason(resp)
    remember(chat_id, user_text, text)
    return text


# ================================================================== TELEGRAM
async def reply_long(m: Message, text: str):
    for i in range(0, len(text), 4000):
        await m.answer(text[i : i + 4000])


def allowed(uid: int) -> bool:
    return uid in ALLOWED


async def guard(m: Message) -> bool:
    if not ALLOWED:
        await m.answer(
            f"Bot hali sozlanmagan. Sizning Telegram ID: {m.from_user.id}\n"
            "Render'da ALLOWED_USERS o'zgaruvchisiga shu ID ni yozing."
        )
        return False
    if m.from_user.id not in ALLOWED:
        await m.answer("Bu bot shaxsiy foydalanish uchun.")
        return False
    return True


async def send_new_image(m: Message, name: str, data: bytes, prompt: str, style: str, aspect: str, reply: str):
    key = store_image(prompt, style, aspect, data)
    caption = (reply or "")[:200]
    if SHOW_PROVIDER:
        caption = f"🖼 {name}\n\n{prompt}"[:1000]
    await m.answer_photo(
        BufferedInputFile(data, filename="image.jpg"),
        caption=caption or None,
        reply_markup=image_keyboard(key),
    )


async def handle_text(m: Message, text: str):
    await bot.send_chat_action(m.chat.id, "typing")
    plan = await make_plan(m.chat.id, text)

    if plan.action == "image" and plan.prompt_en:
        note = await m.answer("🎨 Rasm yaratilmoqda...")
        await bot.send_chat_action(m.chat.id, "upload_photo")
        async with img_sem:
            name, data, errors = await generate_image(plan.prompt_en, plan.style, plan.aspect)
        try:
            await note.delete()
        except Exception:
            pass
        if data and is_image(data):
            data = await asyncio.to_thread(polish_image, data)
            await send_new_image(m, name, data, plan.prompt_en, plan.style, plan.aspect, plan.reply)
            remember(m.chat.id, text, f"[rasm yaratildi: {plan.prompt_en[:300]}]")
        else:
            await m.answer(
                "❌ Hozir hamma generatorlar band yoki limiti tugagan. Birozdan keyin urinib ko'ring.\n\n"
                + "\n".join(errors[-4:])
            )
    else:
        # Rejissyor rad javobi bergan bo'lsa (zararli so'rov), shuni ko'rsatamiz; aks holda kuchli suhbat modeli javob beradi
        reply = plan.reply.strip() or await chat_reply(m.chat.id, text)
        await reply_long(m, reply)
        if not reply.startswith("(Javob bo'sh keldi"):
            remember(m.chat.id, text, reply)


@dp.message(CommandStart())
async def start(m: Message):
    if await guard(m):
        await m.answer(
            "Salom! Savol yozing yoki rasm so'rang (masalan: «tunda yomg'irli Toshkent, kinematik»).\n"
            "Yangi ma'lumot kerak bo'lsa, internetdan o'zim qidiraman.\n"
            "Rasm yaratilgach, yoqsa «🎞 Animatsiya» tugmasini bosing (tekin, kamera harakati).\n"
            "Rasmni o'zgartirish uchun shunchaki yozing: «yorqinroq qil», «kechga o'zgartir».\n\n"
            "/img <tavsif> — rasm yaratish\n/limits — generatorlar holati\n"
            "/vmodels — video modellari ro'yxati\n/new — yangi suhbat\n\nOvozli xabar 🎤, video 🎞 yoki YouTube havolasi ham yuborishingiz mumkin: men tushuntirib beraman."
        )


@dp.message(Command("new"))
async def new_chat(m: Message):
    if await guard(m):
        HISTORY.pop(m.chat.id, None)
        await m.answer("Yangi suhbat boshlandi ✅")


@dp.message(Command("id"))
async def my_id(m: Message):
    await m.answer(f"Sizning Telegram ID: {m.from_user.id}")


@dp.message(Command("limits"))
async def limits(m: Message):
    if await guard(m):
        lines = ["Rasm generatorlari:"] + [f"• {p.name}: {p.status()}" for p in PROVIDERS]
        lines += ["", "Video generatorlari:"] + [f"• {p.name}: {p.status()}" for p in VIDEO_PROVIDERS]
        lines += [
            "",
            f"Gemini (suhbat): {', '.join(MODELS)}",
            f"Gemini (rejissyor): {', '.join(ROUTER_MODELS)}",
            f"Internet qidiruvi: {'yoqilgan' if ENABLE_SEARCH else 'o`chiq'}",
            f"Video modellar: {', '.join(VIDEO_MODELS)} ({VIDEO_SECONDS} s)",
            f"Ochiq manzil: {'bor' if PUBLIC_BASE else 'YO`Q (PUBLIC_URL kerak)'}",
        ]
        await m.answer("\n".join(lines))


def fmt_models(raw: str) -> str:
    """Pollinations model ro'yxatini o'qilishi oson ko'rinishga keltiradi (tuzilma noaniq bo'lsa, xomini beradi)."""
    try:
        data = json.loads(raw)
    except Exception:
        return raw[:3000]
    items = data if isinstance(data, list) else (data.get("data") or data.get("models") or []) if isinstance(data, dict) else []
    lines = []
    for it in items:
        if isinstance(it, str):
            lines.append(f"• {it}")
        elif isinstance(it, dict):
            name = it.get("name") or it.get("id") or it.get("model") or "?"
            extra = [
                f"{k}={v}" for k, v in it.items()
                if any(w in k.lower() for w in ("paid", "price", "pricing", "cost", "tier", "alias"))
            ]
            lines.append(f"• {name}" + (f"  [{'; '.join(str(e) for e in extra)[:140]}]" if extra else ""))
    return "\n".join(lines)[:3500] or raw[:3000]


@dp.message(Command("vmodels"))
async def vmodels(m: Message):
    if not await guard(m):
        return
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as s:
            async with s.get("https://gen.pollinations.ai/video/models") as r:
                raw = await r.text()
                status = r.status
        await m.answer(f"Pollinations video modellari (HTTP {status}):\n\n{fmt_models(raw)}")
    except Exception as e:
        await m.answer(f"❌ Xato: {str(e)[:300]}")


@dp.message(Command("img"))
async def img_cmd(m: Message, command: CommandObject):
    if not await guard(m):
        return
    if not command.args:
        await m.answer("Misol: /img tog'lar ustida quyosh chiqishi, realistik")
        return
    try:
        await handle_text(m, f"Rasm yarating: {command.args}")
    except Exception as e:
        logging.exception("Rasm xatosi")
        await m.answer(f"❌ Xato: {err_text(e)}")


@dp.callback_query(F.data.startswith("r:"))
async def on_regen(cb: CallbackQuery):
    if not allowed(cb.from_user.id):
        await cb.answer()
        return
    item = IMAGES.get(cb.data[2:])
    if not item:
        await cb.answer("Rasm eskirgan, qaytadan so'rang.", show_alert=True)
        return
    await cb.answer("🔄 Yangi rasm yaratilmoqda...")
    async with img_sem:
        name, data, errors = await generate_image(item["prompt"], item["style"], item["aspect"])
    if data and is_image(data):
        data = await asyncio.to_thread(polish_image, data)
        await send_new_image(cb.message, name, data, item["prompt"], item["style"], item["aspect"], "")
    else:
        await cb.message.answer("❌ Yangi rasm yaratib bo'lmadi.\n\n" + "\n".join(errors[-4:]))


@dp.callback_query(F.data.startswith("a:"))
async def on_animate(cb: CallbackQuery):
    if not allowed(cb.from_user.id):
        await cb.answer()
        return
    item = IMAGES.get(cb.data[2:])
    if not item:
        await cb.answer("Rasm eskirgan, qaytadan so'rang.", show_alert=True)
        return
    await cb.answer("🎞 Animatsiya tayyorlanmoqda...")
    note = await cb.message.answer("🎞 Animatsiya tayyorlanmoqda (10-40 soniya)...")
    try:
        async with anim_sem:
            await bot.send_chat_action(cb.message.chat.id, "upload_video")
            video = await asyncio.to_thread(make_animation, item["data"], item["aspect"], ANIM_SECONDS)
        ow, oh = OUT_SIZES.get(item["aspect"], OUT_SIZES["square"])
        await cb.message.answer_video(
            BufferedInputFile(video, filename="animation.mp4"),
            width=ow, height=oh, duration=ANIM_SECONDS, supports_streaming=True,
            caption="🎞 Tekin animatsiya (kamera harakati)",
        )
    except Exception as e:
        logging.exception("Animatsiya xatosi")
        await cb.message.answer(f"❌ Animatsiya yaratib bo'lmadi: {str(e)[:300]}")
    finally:
        try:
            await note.delete()
        except Exception:
            pass


@dp.callback_query(F.data.startswith("v:"))
async def on_video(cb: CallbackQuery):
    if not allowed(cb.from_user.id):
        await cb.answer()
        return
    item = IMAGES.get(cb.data[2:])
    if not item:
        await cb.answer("Rasm eskirgan, qaytadan so'rang.", show_alert=True)
        return
    if not PUBLIC_BASE:
        await cb.answer()
        await cb.message.answer("❌ Ochiq manzil topilmadi. Render'da PUBLIC_URL o'zgaruvchisiga xizmat manzilini yozing.")
        return
    await cb.answer("🎬 Video yaratilmoqda, 1-3 daqiqa...")
    note = await cb.message.answer("🎬 Video yaratilmoqda (1-3 daqiqa kuting)...")
    token = uuid.uuid4().hex
    try:
        async with vid_sem:
            await bot.send_chat_action(cb.message.chat.id, "upload_video")
            mp = await motion_prompt(item["prompt"])
            PUBLIC[token] = (item["data"], time.time() + 900)
            name, data, errors = await generate_video(f"{PUBLIC_BASE}/tmp/{token}.jpg", mp, item["aspect"])
    finally:
        PUBLIC.pop(token, None)
    try:
        await note.delete()
    except Exception:
        pass
    if data and len(data) <= 49 * 1024 * 1024:
        await cb.message.answer_video(
            BufferedInputFile(data, filename="video.mp4"),
            supports_streaming=True,
            caption=f"🎬 {name}\n\n{mp}"[:1000] if SHOW_PROVIDER else None,
        )
    elif data:
        await cb.message.answer("⚠️ Video 50 MB dan katta, Telegram orqali yuborib bo'lmaydi.")
    else:
        why = "\n".join(errors[-3:]) or "Video generatori o'chiq yoki bugungi limiti tugagan (/limits)."
        await cb.message.answer(f"❌ Video yaratib bo'lmadi.\n\n{why}")


@dp.message(F.photo)
async def on_photo(m: Message):
    if not await guard(m):
        return
    await bot.send_chat_action(m.chat.id, "typing")
    try:
        file = await bot.get_file(m.photo[-1].file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        question = m.caption or "Bu rasmda nima bor? Tushuntirib bering."
        parts = [
            types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"),
            types.Part.from_text(text=question),
        ]
        await reply_long(m, await ask_gemini_plain(m.chat.id, parts, f"[rasm] {question}"))
    except Exception as e:
        logging.exception("Rasm tahlili xatosi")
        await m.answer(f"❌ Xato: {err_text(e)}")


AUDIO_MIME = {
    "audio/mpeg": "audio/mp3", "audio/x-wav": "audio/wav", "audio/mp4": "audio/aac",
    "audio/x-m4a": "audio/aac", "audio/m4a": "audio/aac", "audio/x-aac": "audio/aac",
}


async def transcribe(data: bytes, mime: str) -> str:
    """Gemini ovozni matnga aylantiradi (asl tilida)."""
    resp = await gen(
        MODELS,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=data, mime_type=mime),
                    types.Part.from_text(
                        text="Transcribe this audio exactly in its original language "
                        "(Uzbek, Russian, English, etc.). Return only the transcript text, nothing else."
                    ),
                ],
            )
        ],
    )
    return (resp.text or "").strip()


async def handle_audio(m: Message, file_id: str, mime: str, duration: int | None):
    if not await guard(m):
        return
    if duration and duration > 600:
        await m.answer("⚠️ Ovozli xabar 10 daqiqadan uzun.")
        return
    await bot.send_chat_action(m.chat.id, "typing")
    try:
        file = await bot.get_file(file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        text = await transcribe(buf.getvalue(), AUDIO_MIME.get(mime, mime))
        if not text:
            await m.answer("🤷 Ovozni tushunib bo'lmadi.")
            return
        await m.answer(f"🎤 {text}"[:4000])
        await handle_text(m, text)  # matn kabi: javob yoki rasm yaratish
    except Exception as e:
        logging.exception("Ovoz xatosi")
        await m.answer(f"❌ Ovozni o'qib bo'lmadi: {err_text(e)}")


@dp.message(F.voice)
async def on_voice(m: Message):
    await handle_audio(m, m.voice.file_id, m.voice.mime_type or "audio/ogg", m.voice.duration)


@dp.message(F.audio)
async def on_audio(m: Message):
    await handle_audio(m, m.audio.file_id, m.audio.mime_type or "audio/mp3", m.audio.duration)


YT_RE = re.compile(
    r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch|shorts)\S*|youtu\.be/\S+)", re.IGNORECASE
)
VIDEO_QUESTION = "Bu videoda nima bo'layotganini va nima deyilganini qisqacha tushuntiring."


async def handle_video_file(m: Message, file_id: str, mime: str, duration: int | None, size: int | None):
    if not await guard(m):
        return
    if size and size > 19 * 1024 * 1024:
        await m.answer("⚠️ Video 20 MB dan katta: Telegram botlar bundan kattasini yuklay olmaydi.")
        return
    if duration and duration > 300:
        await m.answer("⚠️ Video 5 daqiqadan uzun. Qisqaroq qismini yuboring.")
        return
    await bot.send_chat_action(m.chat.id, "typing")
    try:
        file = await bot.get_file(file_id)
        buf = io.BytesIO()
        await bot.download_file(file.file_path, buf)
        question = m.caption or VIDEO_QUESTION
        parts = [
            types.Part.from_bytes(data=buf.getvalue(), mime_type=mime or "video/mp4"),
            types.Part.from_text(text=question),
        ]
        await reply_long(m, await ask_gemini_plain(m.chat.id, parts, f"[video] {question}"))
    except Exception as e:
        logging.exception("Video tahlili xatosi")
        await m.answer(f"❌ Videoni o'qib bo'lmadi: {err_text(e)}")


async def handle_youtube(m: Message, url: str, question: str):
    """Gemini YouTube havolasini o'zi ko'radi (yuklab olish shart emas)."""
    await bot.send_chat_action(m.chat.id, "typing")
    try:
        q = question or "Bu video nima haqida? Asosiy fikrlarini qisqacha tushuntiring."
        parts = [types.Part(file_data=types.FileData(file_uri=url)), types.Part.from_text(text=q)]
        await reply_long(m, await ask_gemini_plain(m.chat.id, parts, f"[YouTube] {q}"))
    except Exception as e:
        logging.exception("YouTube tahlili xatosi")
        await m.answer(
            "❌ YouTube videoni o'qib bo'lmadi (video yopiq, juda uzun yoki limit tugagan bo'lishi mumkin).\n\n"
            f"{err_text(e)}"
        )


@dp.message(F.video | F.video_note | F.animation)
async def on_video_msg(m: Message):
    v = m.video or m.video_note or m.animation
    await handle_video_file(m, v.file_id, getattr(v, "mime_type", None) or "video/mp4", v.duration, v.file_size)


@dp.message(F.text)
async def on_text(m: Message):
    if not await guard(m):
        return
    try:
        yt = YT_RE.search(m.text)
        if yt:
            await handle_youtube(m, yt.group(0), m.text.replace(yt.group(0), "").strip())
            return
        await handle_text(m, m.text)
    except Exception as e:
        logging.exception("Gemini xatosi")
        await m.answer(f"❌ Xato: {err_text(e)}")


async def start_web():
    app = web.Application()
    app.router.add_get("/", lambda request: web.Response(text="ok"))
    app.router.add_get("/tmp/{name}", serve_tmp)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()


async def main():
    await start_web()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import base64
import io
import json
import logging
import os
import random
import re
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

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------- sozlamalar
BOT_TOKEN = os.environ["BOT_TOKEN"]
PORT = int(os.environ.get("PORT", "8080"))
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # ishlamasa: gemini-2.5-flash
CF_ID = os.environ.get("CF_ACCOUNT_ID", "")
CF_TOKEN = os.environ.get("CF_API_TOKEN", "")
CF_STEPS = min(int(os.environ.get("CF_STEPS", "6")), 8)  # ko'p qadam = sifat yuqori, limit tez ketadi
CF_LIMIT = int(os.environ.get("CF_DAILY_LIMIT", "100"))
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
MAX_TURNS = 20
img_sem = asyncio.Semaphore(2)
vid_sem = asyncio.Semaphore(1)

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
    raise ProviderError(" | ".join(errors) or "javob kelmadi", 1800)


VIDEO_PROVIDERS: list[Provider] = [
    Provider("Pollinations Video", pollinations_video, bool(POLL_KEY), VIDEO_LIMIT, {}, True),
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
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🎬 Video yaratish", callback_data=f"v:{key}"),
                InlineKeyboardButton(text="🔄 Boshqa rasm", callback_data=f"r:{key}"),
            ]
        ]
    )


async def serve_tmp(request: web.Request) -> web.Response:
    """Video generatori rasmni shu manzildan oladi (taxmin qilib bo'lmaydigan token, qisqa muddat)."""
    token = request.match_info["name"].rsplit(".", 1)[0]
    item = PUBLIC.get(token)
    if not item or item[1] < time.time():
        return web.Response(status=404)
    data = item[0]
    ctype = "image/png" if data[:4] == b"\x89PNG" else "image/webp" if data[:4] == b"RIFF" else "image/jpeg"
    return web.Response(body=data, content_type=ctype)


# ============================================================ GEMINI "REJISSYOR"
ROUTER_SYSTEM = (
    "Siz Telegram'dagi yordamchisiz. Foydalanuvchi xabarini tahlil qilib, FAQAT JSON qaytaring.\n"
    "- Agar foydalanuvchi rasm chizish/yaratishni so'rasa: action='image'. prompt_en — rasm uchun "
    "batafsil INGLIZCHA prompt: aniq bitta asosiy g'oya, subyekt, muhit, yoritish, kompozitsiya, kamera/uslub "
    "va sifat so'zlari (masalan: highly detailed, sharp focus, natural lighting); 50-120 so'z. "
    "style: photo (realistik surat), anime, art (illyustratsiya/rassomlik), text (yozuvli plakat) yoki any. "
    "aspect: square, landscape (gorizontal) yoki portrait (vertikal). reply — 1 qisqa jumla foydalanuvchi tilida.\n"
    "- Agar to'g'ridan-to'g'ri video so'rasa: action='image' qiling (avval rasm yaratiladi, keyin foydalanuvchi "
    "tasdiqlasa video qilinadi) va reply'da shuni qisqa ayting.\n"
    "- Boshqa hamma holatda: action='chat', reply — foydalanuvchi qaysi tilda yozsa, shu tilda aniq va qisqa javob "
    "(Markdown belgilarini kam ishlating).\n"
    "Zararli, zo'ravon yoki noqonuniy rasm so'ralsa: action='chat' va reply'da muloyim rad javobi."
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
    resp = await client.aio.models.generate_content(
        model=MODEL,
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
        plan = Plan(action="chat", reply=raw.strip() or "(Javob bo'sh keldi.)")
    if plan.action not in ("chat", "image"):
        plan.action = "image" if plan.prompt_en else "chat"
    if plan.style not in STYLES:
        plan.style = "any"
    if plan.aspect not in SIZES:
        plan.aspect = "square"
    return plan


async def motion_prompt(image_prompt: str) -> str:
    """Rasmni jonlantirish uchun qisqa 'harakat' prompti (Gemini yozadi)."""
    try:
        resp = await client.aio.models.generate_content(
            model=MODEL,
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
    """Foydalanuvchi rasm yuborganda (rasmni tushuntirish)."""
    contents = HISTORY.get(chat_id, []) + [types.Content(role="user", parts=parts)]
    resp = await client.aio.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction="Foydalanuvchi tilida aniq va qisqa javob bering."
        ),
    )
    text = (resp.text or "").strip() or "(Javob bo'sh keldi.)"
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
            await send_new_image(m, name, data, plan.prompt_en, plan.style, plan.aspect, plan.reply)
            remember(m.chat.id, text, f"[rasm yaratildi: {plan.prompt_en[:300]}]")
        else:
            await m.answer(
                "❌ Hozir hamma generatorlar band yoki limiti tugagan. Birozdan keyin urinib ko'ring.\n\n"
                + "\n".join(errors[-4:])
            )
    else:
        reply = plan.reply or "(Javob bo'sh keldi.)"
        await reply_long(m, reply)
        remember(m.chat.id, text, reply)


@dp.message(CommandStart())
async def start(m: Message):
    if await guard(m):
        await m.answer(
            "Salom! Savol yozing yoki rasm so'rang (masalan: «tunda yomg'irli Toshkent, kinematik»).\n"
            "Rasm yaratilgach, yoqsa «🎬 Video yaratish» tugmasini bosing.\n\n"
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
        lines += ["", f"Video modellar: {', '.join(VIDEO_MODELS)} ({VIDEO_SECONDS} s)", f"Ochiq manzil: {'bor' if PUBLIC_BASE else 'YO`Q (PUBLIC_URL kerak)'}"]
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
        await m.answer(f"❌ Xato: {str(e)[:300]}")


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
        await send_new_image(cb.message, name, data, item["prompt"], item["style"], item["aspect"], "")
    else:
        await cb.message.answer("❌ Yangi rasm yaratib bo'lmadi.\n\n" + "\n".join(errors[-4:]))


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
        await m.answer(f"❌ Xato: {str(e)[:300]}")


AUDIO_MIME = {
    "audio/mpeg": "audio/mp3", "audio/x-wav": "audio/wav", "audio/mp4": "audio/aac",
    "audio/x-m4a": "audio/aac", "audio/m4a": "audio/aac", "audio/x-aac": "audio/aac",
}


async def transcribe(data: bytes, mime: str) -> str:
    """Gemini ovozni matnga aylantiradi (asl tilida)."""
    resp = await client.aio.models.generate_content(
        model=MODEL,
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
        await m.answer(f"❌ Ovozni o'qib bo'lmadi: {str(e)[:300]}")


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
        await m.answer(f"❌ Videoni o'qib bo'lmadi: {str(e)[:300]}")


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
            f"{str(e)[:300]}"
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
        await m.answer(f"❌ Xato: {str(e)[:300]}")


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

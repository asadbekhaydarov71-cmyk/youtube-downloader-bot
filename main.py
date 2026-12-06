import asyncio
import base64
import io
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable
from urllib.parse import quote

import aiohttp
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart, CommandObject
from aiogram.types import BufferedInputFile, Message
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
CF_LIMIT = int(os.environ.get("CF_DAILY_LIMIT", "120"))  # kuniga ~150-170 gacha chiqadi, ehtiyot uchun 120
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
    call: Callable[[str, str], Awaitable[bytes]]  # (prompt, aspect) -> rasm baytlari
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


def pollinations(model: str):
    async def run(prompt: str, aspect: str) -> bytes:
        w, h = SIZES.get(aspect, SIZES["square"])
        url = f"https://image.pollinations.ai/prompt/{quote(prompt[:600])}"
        params = {
            "width": w, "height": h, "seed": random.randint(1, 10**6),
            "model": model, "nologo": "true", "private": "true",
        }
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as s:
            async with s.get(url, params=params) as r:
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
            json={"prompt": prompt[:1800], "steps": 4},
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
    # Yangi generator qo'shish: shu yerga yana bitta Provider(...) qo'shiladi.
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


# ============================================================ GEMINI "REJISSYOR"
ROUTER_SYSTEM = (
    "Siz Telegram'dagi yordamchisiz. Foydalanuvchi xabarini tahlil qilib, FAQAT JSON qaytaring.\n"
    "- Agar foydalanuvchi rasm chizish/yaratishni so'rasa: action='image'. prompt_en — rasm uchun "
    "batafsil INGLIZCHA prompt (subyekt, muhit, yoritish, kompozitsiya, uslub; 50-120 so'z). "
    "style: photo (realistik surat), anime, art (illyustratsiya/rassomlik), text (yozuvli plakat) yoki any. "
    "aspect: square, landscape (gorizontal) yoki portrait (vertikal). reply — 1 qisqa jumla foydalanuvchi tilida.\n"
    "- Agar video yaratishni so'rasa: action='video', prompt_en — inglizcha prompt, reply — qisqa jumla.\n"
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
    if plan.action not in ("chat", "image", "video"):
        plan.action = "chat"
    if plan.style not in STYLES:
        plan.style = "any"
    if plan.aspect not in SIZES:
        plan.aspect = "square"
    return plan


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
            caption = (plan.reply or "")[:200]
            if SHOW_PROVIDER:
                caption = f"🖼 {name}\n\n{plan.prompt_en}"[:1000]
            await m.answer_photo(BufferedInputFile(data, filename="image.jpg"), caption=caption or None)
            remember(m.chat.id, text, f"[rasm yaratildi: {plan.prompt_en[:300]}]")
        else:
            await m.answer(
                "❌ Hozir hamma generatorlar band yoki limiti tugagan. Birozdan keyin urinib ko'ring.\n\n"
                + "\n".join(errors[-4:])
            )
    elif plan.action == "video":
        await m.answer(
            "🎬 Video yaratish hali ulanmagan (keyingi bosqich). "
            "Hozircha rasm yaratib beraman. Tayyor prompt:\n\n" + plan.prompt_en
        )
        remember(m.chat.id, text, f"[video so'raldi: {plan.prompt_en[:300]}]")
    else:
        reply = plan.reply or "(Javob bo'sh keldi.)"
        await reply_long(m, reply)
        remember(m.chat.id, text, reply)


@dp.message(CommandStart())
async def start(m: Message):
    if await guard(m):
        await m.answer(
            "Salom! Savol yozing yoki rasm so'rang (masalan: «tunda yomg'irli Toshkent, kinematik»).\n"
            "/img <tavsif> — rasm yaratish\n/limits — generatorlar holati\n/new — yangi suhbat"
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
        await m.answer("Generatorlar:\n" + "\n".join(f"• {p.name}: {p.status()}" for p in PROVIDERS))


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


@dp.message(F.text)
async def on_text(m: Message):
    if not await guard(m):
        return
    try:
        await handle_text(m, m.text)
    except Exception as e:
        logging.exception("Gemini xatosi")
        await m.answer(f"❌ Xato: {str(e)[:300]}")


async def start_web():
    app = web.Application()
    app.router.add_get("/", lambda request: web.Response(text="ok"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()


async def main():
    await start_web()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())

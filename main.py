import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import yt_dlp
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

logging.basicConfig(level=logging.INFO)

TOKEN = os.environ["BOT_TOKEN"]
PORT = int(os.environ.get("PORT", "8080"))
COOKIES = os.environ.get("COOKIES_FILE")  # ixtiyoriy
ALLOWED = {
    int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x
}
MAX_BYTES = 49 * 1024 * 1024
VIDEO_EXT = {".mp4", ".mov", ".webm", ".mkv"}
URL_RE = re.compile(r"https?://(?:[\w-]+\.)?(?:youtube\.com|youtu\.be)/\S+", re.IGNORECASE)
POT_HOME = os.environ.get("POT_HOME", "/root/bgutil-ytdlp-pot-provider/server")

bot = Bot(TOKEN)
dp = Dispatcher()
sem = asyncio.Semaphore(1)  # tekin xizmatda xotira kam: bittadan
PENDING: dict[str, str] = {}


def allowed(user_id: int) -> bool:
    return not ALLOWED or user_id in ALLOWED


def base_opts(folder: str) -> dict:
    opts = {
        "outtmpl": str(Path(folder) / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
        # PO Token provider (bgutil) skript rejimi
        "extractor_args": {"youtubepot-bgutilscript": {"server_home": [POT_HOME]}},
    }
    if COOKIES and os.path.exists(COOKIES):
        opts["cookiefile"] = COOKIES
    return opts


class Collector:
    """yt-dlp ogohlantirish va xatolarini yig'adi (botda ko'rsatish uchun)."""

    KEYS = re.compile(r"(?i)po.?token|pot|bgutil|runtime|deno|node|plugin|challenge|client|player")

    def __init__(self):
        self.lines: list[str] = []

    def debug(self, msg):
        if self.KEYS.search(msg):
            self.lines.append(msg[:220])

    def info(self, msg):
        pass

    def warning(self, msg):
        self.lines.append(msg[:220])

    def error(self, msg):
        self.lines.append(msg[:220])

    def report(self, limit: int = 14) -> str:
        return "\n".join(self.lines[-limit:])


def run_ydl(opts: dict, url: str):
    col = Collector()
    opts["logger"] = col
    opts["verbose"] = True
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as e:
        raise RuntimeError(f"{str(e)[:300]}\n\n--- log ---\n{col.report()}") from e


def dl_video(url: str, folder: str, height: int) -> list[Path]:
    opts = base_opts(folder)
    opts["format"] = (
        f"bv*[height<={height}][ext=mp4]+ba[ext=m4a]/"
        f"b[height<={height}][ext=mp4]/b[height<={height}]/b"
    )
    opts["merge_output_format"] = "mp4"
    run_ydl(opts, url)
    return [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in VIDEO_EXT]


def dl_audio(url: str, folder: str) -> list[Path]:
    opts = base_opts(folder)
    opts["format"] = "bestaudio/best"
    opts["postprocessors"] = [
        {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
    ]
    run_ydl(opts, url)
    return [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() == ".mp3"]


def probe_video(path: Path) -> dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30,
        )
        data = json.loads(out.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        return {
            "width": stream.get("width"),
            "height": stream.get("height"),
            "duration": int(float((data.get("format") or {}).get("duration") or 0)),
        }
    except Exception:
        return {}


def make_thumb(path: Path) -> Path | None:
    thumb = path.with_suffix(".jpg")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(path), "-ss", "0", "-vframes", "1",
             "-vf", "scale=320:-2", str(thumb)],
            capture_output=True, timeout=30,
        )
        return thumb if thumb.exists() else None
    except Exception:
        return None


def keyboard(key: str) -> InlineKeyboardMarkup:
    def b(text, choice):
        return InlineKeyboardButton(text=text, callback_data=f"y:{key}:{choice}")

    return InlineKeyboardMarkup(
        inline_keyboard=[
            [b("240p", "240"), b("360p", "360"), b("480p", "480")],
            [b("🎵 MP3", "mp3")],
        ]
    )


@dp.message(CommandStart())
async def start(m: Message):
    await m.answer("Salom! 👋 YouTube havolasini yuboring, keyin sifatni tanlang.")


@dp.message(Command("id"))
async def my_id(m: Message):
    await m.answer(f"Sizning Telegram ID: {m.from_user.id}")


@dp.message(F.text.regexp(URL_RE))
async def handle_link(m: Message):
    if not allowed(m.from_user.id):
        await m.answer("Bu bot shaxsiy foydalanish uchun.")
        return
    key = uuid.uuid4().hex[:8]
    if len(PENDING) > 200:
        PENDING.pop(next(iter(PENDING)))
    PENDING[key] = URL_RE.search(m.text).group(0)
    await m.answer("Nimani yuklaymiz?", reply_markup=keyboard(key))


@dp.callback_query(F.data.startswith("y:"))
async def on_choice(cb: CallbackQuery):
    if not allowed(cb.from_user.id):
        await cb.answer()
        return
    _, key, choice = cb.data.split(":")
    url = PENDING.get(key)
    if not url:
        await cb.answer("Havola eskirgan, qayta yuboring.", show_alert=True)
        return
    await cb.answer()
    msg = cb.message
    await msg.edit_text("⏳ Yuklanmoqda... (YouTube sekinroq bo'lishi mumkin)")
    folder = tempfile.mkdtemp(prefix="yt_")
    try:
        async with sem:
            if choice == "mp3":
                files = await asyncio.to_thread(dl_audio, url, folder)
            else:
                files = await asyncio.to_thread(dl_video, url, folder, int(choice))
        if not files:
            await msg.answer("❌ Fayl topilmadi.")
            return
        f = files[0]
        if f.stat().st_size > MAX_BYTES:
            await msg.answer("⚠️ Fayl 50 MB dan katta. Pastroq sifatni tanlang.")
            return
        if choice == "mp3":
            await msg.answer_audio(FSInputFile(f))
        else:
            info = await asyncio.to_thread(probe_video, f)
            thumb = await asyncio.to_thread(make_thumb, f)
            await msg.answer_video(
                FSInputFile(f),
                supports_streaming=True,
                duration=info.get("duration") or None,
                width=info.get("width"),
                height=info.get("height"),
                thumbnail=FSInputFile(thumb) if thumb else None,
            )
    except Exception as e:
        logging.exception("Xato: %s", url)
        await msg.answer(f"❌ Bajarib bo'lmadi.\n\n{str(e)[:1800]}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        try:
            await msg.delete()
        except Exception:
            pass


@dp.message(F.text)
async def other(m: Message):
    await m.answer("Iltimos, YouTube havolasini yuboring.")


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

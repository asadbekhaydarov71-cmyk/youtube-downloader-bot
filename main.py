import asyncio
import io
import logging
import os
import subprocess
import tempfile
from urllib.parse import quote

from aiohttp import ClientSession, web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import BufferedInputFile, FSInputFile, Message
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.environ["BOT_TOKEN"]
PORT = int(os.environ.get("PORT", "8080"))
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_IMAGE_MODEL = os.environ.get(
    "HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell"
)

ALLOWED = {
    int(x) for x in os.environ.get("ALLOWED_USERS", "").replace(" ", "").split(",") if x
}
SYSTEM = (
    "Siz Telegram'dagi foydali yordamchisiz. Foydalanuvchi qaysi tilda yozsa, shu tilda "
    "aniq va qisqa javob bering. Telegram oddiy matn ko'rsatadi, shuning uchun Markdown "
    "belgilaridan (**, #, ```) kam foydalaning."
)

bot = Bot(BOT_TOKEN)
dp = Dispatcher()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

HISTORY: dict[int, list[types.Content]] = {}
USER_MODE: dict[int, str] = {}  # chat | img1 | img2 | img3 | video
MAX_TURNS = 20

MODE_NAMES = {
    "chat": "💬 Suhbat / Rasm tahlili",
    "img1": "🎨 1-usul rasm (Tezkor / Pollinations)",
    "img2": "🖼 2-usul rasm (Hugging Face)",
    "img3": "✨ 3-usul rasm (Zaxira / Gemini)",
    "video": "🎬 Qisqa video (Rasm -> MP4)",
}


def get_mode(user_id: int) -> str:
    return USER_MODE.get(user_id, "chat")


def text_content(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])


async def ask_gemini(chat_id: int, parts: list, user_text: str) -> str:
    hist = HISTORY.setdefault(chat_id, [])
    contents = hist + [types.Content(role="user", parts=parts)]
    resp = await client.aio.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM),
    )
    text = (resp.text or "").strip()
    if not text:
        return "(Javob bo'sh keldi. Savolni boshqacha yozib ko'ring.)"
    hist += [text_content("user", user_text), text_content("model", text)]
    del hist[:-MAX_TURNS]
    while hist and hist[0].role != "user":
        hist.pop(0)
    return text


async def gen_img_1(prompt: str) -> bytes:
    """1-usul: Pollinations.ai orqali rasm olish."""
    url = f"[https://image.pollinations.ai/prompt/](https://image.pollinations.ai/prompt/){quote(prompt)}?nologo=true"
    async with ClientSession() as session:
        async with session.get(url, timeout=90) as resp:
            if resp.status != 200:
                raise RuntimeError(f"1-usul xatosi: HTTP {resp.status}")
            data = await resp.read()
            if not data:
                raise RuntimeError("1-usul bo'sh rasm qaytardi.")
            return data


async def gen_img_2(prompt: str) -> bytes:
    """2-usul: Hugging Face Inference API orqali rasm olish."""
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN Render Environment'da sozlanmagan.")
    url = f"[https://api-inference.huggingface.co/models/](https://api-inference.huggingface.co/models/){HF_IMAGE_MODEL}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    async with ClientSession() as session:
        async with session.post(
            url, headers=headers, json={"inputs": prompt}, timeout=120
        ) as resp:
            if resp.status != 200:
                err = await resp.text()
                raise RuntimeError(f"2-usul xatosi ({resp.status}): {err[:180]}")
            data = await resp.read()
            if not data:
                raise RuntimeError("2-usul bo'sh rasm qaytardi.")
            return data


async def gen_img_3(prompt: str) -> bytes:
    """3-usul: Avval 1-usulga, xato bersa 2-usulga murojaat qiluvchi zaxira usul."""
    try:
        return await gen_img_1(prompt)
    except Exception:
        return await gen_img_2(prompt)


async def generate_image_by_method(method: str, prompt: str) -> bytes:
    if method == "img1":
        return await gen_img_1(prompt)
    if method == "img2":
        return await gen_img_2(prompt)
    if method == "img3":
        return await gen_img_3(prompt)
    raise ValueError("Noma'lum rasm usuli")


def make_short_video_from_image(img_bytes: bytes, duration_sec: int = 5) -> bytes:
    """Rasm asosida ffmpeg yordamida qisqa (5 soniyalik) MP4 video yig'adi."""
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, "input.jpg")
        out_path = os.path.join(tmpdir, "out.mp4")
        with open(img_path, "wb") as f:
            f.write(img_bytes)

        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            img_path,
            "-t",
            str(duration_sec),
            "-vf",
            "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            out_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError(f"ffmpeg xatosi: {res.stderr[:200]}")
        with open(out_path, "rb") as f:
            return f.read()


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


def mode_menu_text(user_id: int) -> str:
    cur = get_mode(user_id)
    return (
        f"Joriy rejim: {MODE_NAMES.get(cur, cur)}\n\n"
        "Rejimni tanlang:\n"
        "/chat — Oddiy suhbat va rasm tahlili\n"
        "/img1 — 1-usul rasm chizish (Pollinations)\n"
        "/img2 — 2-usul rasm chizish (Hugging Face)\n"
        "/img3 — 3-usul rasm chizish (Zaxira usul)\n"
        "/video — Qisqa video yaratish (5s MP4)\n\n"
        "Yoki to'g'ridan-to'g'ri /img1 matn, /img2 matn, /img3 matn, /video matn deb yozing."
    )


@dp.message(CommandStart())
async def start(m: Message):
    if await guard(m):
        await m.answer(
            "Salom! Savol yuboring, rasm chizdiring yoki qisqa video yarating.\n"
            "/new — yangi suhbat\n"
            "/mode — rejim tanlash"
        )
        await m.answer(mode_menu_text(m.from_user.id))


@dp.message(Command("mode"))
async def cmd_mode(m: Message):
    if await guard(m):
        await m.answer(mode_menu_text(m.from_user.id))


@dp.message(Command("chat"))
async def cmd_chat(m: Message):
    if await guard(m):
        USER_MODE[m.from_user.id] = "chat"
        await m.answer(f"Rejim o'zgartirildi: {MODE_NAMES['chat']}")


@dp.message(Command("img1", "img2", "img3"))
async def cmd_img_methods(m: Message):
    if not await guard(m):
        return
    method = m.text.split()[0][1:]  # img1 | img2 | img3
    USER_MODE[m.from_user.id] = method
    parts = m.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await m.answer(
            f"Rejim o'zgartirildi: {MODE_NAMES[method]}\n"
            "Endi rasm tavsifini yuboring."
        )
        return
    await handle_image_prompt(m, method, parts[1].strip())


@dp.message(Command("video"))
async def cmd_video(m: Message):
    if not await guard(m):
        return
    USER_MODE[m.from_user.id] = "video"
    parts = m.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        await m.answer(
            f"Rejim o'zgartirildi: {MODE_NAMES['video']}\n"
            "Video uchun matn tavsifi yoki rasm yuboring."
        )
        return
    await handle_video_prompt(m, parts[1].strip())


async def handle_image_prompt(m: Message, method: str, prompt: str):
    await bot.send_chat_action(m.chat.id, "upload_photo")
    wait_msg = await m.answer(f"🎨 Rasm tayyorlanmoqda ({MODE_NAMES[method]})...")
    try:
        img_bytes = await generate_image_by_method(method, prompt)
        photo = BufferedInputFile(img_bytes, filename="image.jpg")
        await m.answer_photo(photo=photo, caption=prompt[:1000])
    except Exception as e:
        logging.exception("Rasm generatsiya xatosi")
        await m.answer(f"❌ Rasm xatosi: {str(e)[:300]}")
    finally:
        try:
            await wait_msg.delete()
        except Exception:
            pass


async def handle_video_prompt(m: Message, prompt: str):
    await bot.send_chat_action(m.chat.id, "upload_video")
    wait_msg = await m.answer("🎬 Qisqa video tayyorlanmoqda, biroz kuting...")
    try:
        img_bytes = await gen_img_3(prompt)
        mp4_bytes = await asyncio.to_thread(make_short_video_from_image, img_bytes, 5)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(mp4_bytes)
            tmp_path = tmp.name
        try:
            video_file = FSInputFile(tmp_path, filename="short_video.mp4")
            await m.answer_video(video=video_file, caption=prompt[:1000])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    except Exception as e:
        logging.exception("Video yaratish xatosi")
        await m.answer(f"❌ Video xatosi: {str(e)[:300]}")
    finally:
        try:
            await wait_msg.delete()
        except Exception:
            pass


@dp.message(Command("new"))
async def new_chat(m: Message):
    if await guard(m):
        HISTORY.pop(m.chat.id, None)
        await m.answer("Yangi suhbat boshlandi ✅")


@dp.message(Command("id"))
async def my_id(m: Message):
    await m.answer(f"Sizning Telegram ID: {m.from_user.id}")


@dp.message(F.photo)
async def on_photo(m: Message):
    if not await guard(m):
        return
    mode = get_mode(m.from_user.id)
    file = await bot.get_file(m.photo[-1].file_id)
    buf = io.BytesIO()
    await bot.download_file(file.file_path, buf)
    img_bytes = buf.getvalue()

    if mode == "video":
        await bot.send_chat_action(m.chat.id, "upload_video")
        wait_msg = await m.answer("🎬 Rasmdan qisqa video yig'ilmoqda...")
        try:
            mp4_bytes = await asyncio.to_thread(make_short_video_from_image, img_bytes, 5)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(mp4_bytes)
                tmp_path = tmp.name
            try:
                await m.answer_video(
                    video=FSInputFile(tmp_path, filename="from_photo.mp4"),
                    caption=(m.caption or "Qisqa video")[:1000],
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        except Exception as e:
            logging.exception("Rasmdan video xatosi")
            await m.answer(f"❌ Video xatosi: {str(e)[:300]}")
        finally:
            try:
                await wait_msg.delete()
            except Exception:
                pass
        return

    await bot.send_chat_action(m.chat.id, "typing")
    try:
        question = m.caption or "Bu rasmda nima bor? Tushuntirib bering."
        parts = [
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text=question),
        ]
        await reply_long(m, await ask_gemini(m.chat.id, parts, f"[rasm] {question}"))
    except Exception as e:
        logging.exception("Rasm xatosi")
        await m.answer(f"❌ Xato: {str(e)[:300]}")


@dp.message(F.text)
async def on_text(m: Message):
    if not await guard(m):
        return
    mode = get_mode(m.from_user.id)
    text = m.text.strip()

    if mode in ("img1", "img2", "img3"):
        await handle_image_prompt(m, mode, text)
        return
    if mode == "video":
        await handle_video_prompt(m, text)
        return

    await bot.send_chat_action(m.chat.id, "typing")
    try:
        parts = [types.Part.from_text(text=text)]
        await reply_long(m, await ask_gemini(m.chat.id, parts, text))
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

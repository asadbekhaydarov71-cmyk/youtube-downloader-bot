import asyncio
import io
import logging
import os

from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandStart
from aiogram.types import Message
from google import genai
from google.genai import types

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.environ["BOT_TOKEN"]
PORT = int(os.environ.get("PORT", "8080"))
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # ishlamasa: gemini-2.5-flash
# Faqat o'zingiz uchun: Telegram ID(lar), vergul bilan. BO'SH BO'LSA BOT HECH KIMGA JAVOB BERMAYDI
# (aks holda boshqalar sizning bepul limitingizni tugatib qo'yadi).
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
MAX_TURNS = 20  # oxirgi 20 ta xabar saqlanadi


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
    # tarixga faqat matn qo'shamiz (rasm o'rniga izoh)
    hist += [text_content("user", user_text), text_content("model", text)]
    del hist[:-MAX_TURNS]
    while hist and hist[0].role != "user":
        hist.pop(0)
    return text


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


@dp.message(CommandStart())
async def start(m: Message):
    if await guard(m):
        await m.answer("Salom! Savolingizni yoki rasmni yuboring. /new — yangi suhbat.")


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
        await reply_long(m, await ask_gemini(m.chat.id, parts, f"[rasm] {question}"))
    except Exception as e:
        logging.exception("Rasm xatosi")
        await m.answer(f"❌ Xato: {str(e)[:300]}")


@dp.message(F.text)
async def on_text(m: Message):
    if not await guard(m):
        return
    await bot.send_chat_action(m.chat.id, "typing")
    try:
        parts = [types.Part.from_text(text=m.text)]
        await reply_long(m, await ask_gemini(m.chat.id, parts, m.text))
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

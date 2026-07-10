import asyncio
import logging
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import aiohttp
from aiogram import Bot, Dispatcher, types
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.filters import Command
from aiogram.types import Message

from bot.config import settings

logger = logging.getLogger(__name__)

dp = Dispatcher()


async def _poll_task(task_id: str, api_key: str, timeout: int = 300) -> str:
    headers = {'X-API-Key': api_key} if api_key else {}
    start = time.monotonic()
    async with aiohttp.ClientSession(base_url=settings.WHISPER_API_URL) as session:
        while True:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                raise TimeoutError(f'Transcription timeout ({timeout}s)')
            async with session.get(f'/tasks/{task_id}', headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f'Whisper API error {resp.status}: {text[:500]}')
                data = await resp.json()
                status = data['status']
                if status == 'completed':
                    return data['result']['text']
                if status == 'failed':
                    raise RuntimeError(
                        f'Transcription failed: {data.get("error", "unknown")}'
                    )
            await asyncio.sleep(2)


async def _transcribe(file_path: str) -> str:
    api_key = settings.api_key
    headers = {'X-API-Key': api_key} if api_key else {}
    async with aiohttp.ClientSession(base_url=settings.WHISPER_API_URL) as session:
        with open(file_path, 'rb') as f:
            data = aiohttp.FormData()
            data.add_field('file', f, filename=os.path.basename(file_path))
            data.add_field('language', 'ru')
            async with session.post('/transcribe', data=data, headers=headers) as resp:
                result = await resp.json()
                if resp.status != 200:
                    raise RuntimeError(
                        f'Whisper API error {resp.status}: {result.get("detail", result)}'
                    )
                task_id = result['task_id']
        return await _poll_task(task_id, api_key, settings.API_TIMEOUT)


@dp.message(Command('start'))
async def cmd_start(message: Message):
    await message.answer(
        'Отправь голосовое сообщение или аудиофайл — я распознаю речь и верну текст.'
    )


@dp.message(lambda msg: msg.voice is not None)
async def handle_voice(message: Message, bot: Bot):
    await _process_audio(message, bot, message.voice.file_id)


@dp.message(lambda msg: msg.audio is not None)
async def handle_audio(message: Message, bot: Bot):
    await _process_audio(message, bot, message.audio.file_id)


@dp.message(
    lambda msg: (
        msg.document is not None
        and msg.document.mime_type
        and msg.document.mime_type.startswith('audio/')
    )
)
async def handle_document(message: Message, bot: Bot):
    await _process_audio(message, bot, message.document.file_id)


async def _process_audio(message: Message, bot: Bot, file_id: str):
    msg = await message.answer('Распознаю речь...')
    try:
        file = await bot.get_file(file_id)
        suffix = Path(file.file_path).suffix if file.file_path else '.oga'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            await bot.download_file(file.file_path, tmp)
            tmp_path = tmp.name

        saved = Path('tmp') / f'voice_{datetime.now():%Y%m%d_%H%M%S}{suffix}'
        saved.parent.mkdir(parents=True, exist_ok=True)
        os.rename(tmp_path, saved)
        logger.info('Saved audio to %s', saved)

        text = await _transcribe(str(saved))
        await msg.edit_text(text)
    except Exception as e:
        logger.exception('Processing failed')
        await msg.edit_text(f'Error: {e}')


async def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )
    if not settings.BOT_TOKEN:
        logger.error('BOT_TOKEN not set in environment')
        return

    if settings.PROXY_URL:
        aiohttp_session = AiohttpSession(proxy=settings.PROXY_URL)
        logger.info('Bot created with proxy')
    else:
        aiohttp_session = AiohttpSession(timeout=300)
        logger.info('Bot created without proxy')
    bot = Bot(token=settings.BOT_TOKEN, session=aiohttp_session)

    try:
        await dp.start_polling(bot)
    finally:
        await bot.session.close()


if __name__ == '__main__':
    asyncio.run(main())

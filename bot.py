import asyncio
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from bot.main import main as run_bot

if __name__ == "__main__":
    asyncio.run(run_bot())

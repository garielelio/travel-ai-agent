# check_browser.py  (run with: python check_browser.py)
import asyncio
from browser_use import Browser

async def main():
    browser = Browser(headless=False, keep_alive=True)
    await browser.start()
    input("A Chromium window should be open. Press Enter to close it...")
    await browser.kill()

asyncio.run(main())
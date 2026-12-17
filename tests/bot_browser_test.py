"""Headless check of the bot shield with real browser events: a scripted straight-line clicker vs a curved,
uneven, off-centre pointer like a person's. Serve the site on :8765 first."""
import asyncio, math, random
from playwright.async_api import async_playwright

async def human_click(pg, sel, rng):
    el = pg.locator(sel).first; await el.scroll_into_view_if_needed(); bb = await el.bounding_box()
    tx, ty = bb["x"] + bb["width"] * rng.uniform(0.3, 0.7), bb["y"] + bb["height"] * rng.uniform(0.3, 0.7)
    sx, sy = tx + rng.uniform(-260, 260), ty + rng.uniform(80, 220)
    cx, cy = (sx + tx) / 2 + rng.uniform(-90, 90), (sy + ty) / 2 + rng.uniform(-90, 90)   # curve control point
    n = rng.randint(18, 32)
    for i in range(1, n + 1):
        u = i / n; s = 10 * u**3 - 15 * u**4 + 6 * u**5                               # minimum-jerk timing
        x = (1 - s)**2 * sx + 2 * (1 - s) * s * cx + s**2 * tx + rng.gauss(0, 1.2)
        y = (1 - s)**2 * sy + 2 * (1 - s) * s * cy + s**2 * ty + rng.gauss(0, 1.2)
        await pg.mouse.move(x, y); await pg.wait_for_timeout(rng.randint(8, 24))
    await pg.wait_for_timeout(rng.randint(120, 380)); await pg.mouse.down(); await pg.wait_for_timeout(rng.randint(40, 110)); await pg.mouse.up()

async def run(mode):
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
        pg = await b.new_page(viewport={'width': 1280, 'height': 800})
        await pg.goto('http://localhost:8765/index.html'); await pg.wait_for_timeout(300)
        await pg.click('[data-tab=board]'); rng = random.Random(4)
        await pg.mouse.wheel(0, 500); await pg.wait_for_timeout(2500)
        for i in range(8):
            sel = f".pet:nth-child({[1,2,1,3,2,4,1,3][i]}) [data-act=cheer]"
            if mode == "scripted":
                await pg.locator(sel).first.click(); await pg.wait_for_timeout(400)
            else:
                await human_click(pg, sel, rng); await pg.wait_for_timeout(rng.randint(900, 4000))
        t = await pg.text_content("#shieldText"); feats = await pg.evaluate("sessionFeatures(board.events, board.scroll, board.opened).map(v => +v.toFixed(3))")
        print(mode, "->", await pg.text_content("#shieldTitle"), "|", t[:60], "\n   ", feats); await b.close()

async def main():
    await run("scripted"); await run("human-like")
asyncio.run(main())

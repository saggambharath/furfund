import asyncio, sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
        pg = await b.new_page(viewport={'width': int(sys.argv[2]) if len(sys.argv)>2 else 1200, 'height': 900})
        errs=[]; pg.on('pageerror', lambda e: errs.append(str(e))); pg.on('console', lambda m: m.type=='error' and errs.append(m.text))
        await pg.goto('file://' + __import__('os').path.abspath('index.html') + ''); await pg.wait_for_timeout(800)
        await pg.click('#samplePhoto'); await pg.wait_for_timeout(600)
        await pg.screenshot(path='/tmp/s_coach.png', full_page=True)
        await pg.click('[data-tab=listing]'); await pg.wait_for_timeout(300); await pg.screenshot(path='/tmp/s_listing.png', full_page=True)
        await pg.click('#toBoard'); await pg.wait_for_timeout(300)
        for i in range(3):
            await pg.mouse.move(100+i*50, 300); await pg.click('.pet:nth-child(2) [data-act=cheer]'); await pg.wait_for_timeout(700)
        await pg.screenshot(path='/tmp/s_board.png', full_page=True)
        await pg.click('#botDemo'); await pg.wait_for_timeout(300); t=await pg.text_content('#shieldTitle'); print('after bot:', t)
        await pg.click('.pet:nth-child(1) [data-act=sponsor]'); await pg.click('#payGo'); await pg.wait_for_timeout(300)
        await pg.click('[data-tab=coach]'); await pg.click('#buyGlow'); await pg.click('#payGo'); await pg.wait_for_timeout(500)
        await pg.screenshot(path='/tmp/s_glow.png')
        await pg.keyboard.press('Escape'); await pg.click('[data-tab=money]'); await pg.wait_for_timeout(300); await pg.screenshot(path='/tmp/s_money.png', full_page=True)
        print('errors:', errs); await b.close()
asyncio.run(main())

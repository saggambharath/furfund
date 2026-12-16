"""Headless check of the photo coach with the full ONNX model: real browser canvas resize + onnxruntime-web.
Serve the built site on :8765 with onnxruntime-web's dist folder at /ortdist/, then:
    python tests/photo_coach_test.py img1.jpg img2.jpg ..."""
import asyncio, sys, json
from playwright.async_api import async_playwright

READ = """() => ({engine: document.querySelector('#coachOut .tag').dataset.engine,
     score: document.querySelector('#coachOut .score').innerText.replace(/\\n/g, ' '),
     guide: document.querySelector('#coachOut .tag > div:nth-child(3)').innerText,
     tips: [...document.querySelectorAll('#coachOut .tips b')].map(e => e.innerText)})"""

async def main(files):
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path='/usr/bin/google-chrome', args=['--no-sandbox'])
        pg = await b.new_page(viewport={'width': 1200, 'height': 900})
        errs = []
        pg.on('pageerror', lambda e: errs.append(str(e)))
        pg.on('console', lambda m: m.type in ('error', 'warning') and errs.append(m.text))
        await pg.add_init_script("window.STAYLESS_ORT_BASE = 'http://localhost:8765/ortdist/';")
        await pg.goto('http://localhost:8765/index.html'); await pg.wait_for_timeout(500)
        for f in files:
            await pg.evaluate("document.querySelector('#coachOut').innerHTML = ''")
            await pg.set_input_files('#file', f)
            await pg.wait_for_function("document.querySelector('#coachOut .tag[data-engine=full]') !== null", timeout=90000)
            print(f.split('/')[-1], json.dumps(await pg.evaluate(READ)), flush=True)
        await pg.evaluate("document.querySelector('#coachOut').innerHTML = ''")
        await pg.click('#samplePhoto')
        await pg.wait_for_function("document.querySelector('#coachOut .tag[data-engine=full]') !== null", timeout=90000)
        print('cartoon', json.dumps(await pg.evaluate(READ)))
        await pg.screenshot(path='/tmp/coach_v2.png', full_page=True)
        await pg.click('[data-tab=money]'); await pg.wait_for_timeout(300)
        await pg.screenshot(path='/tmp/money_v2.png', full_page=True)
        print('errors:', errs); await b.close()

asyncio.run(main(sys.argv[1:]))

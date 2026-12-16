"""Records the Stayless demo walkthrough (1280x720) with captions and a visible cursor."""
import asyncio, json
from playwright.async_api import async_playwright

PAGE = "http://localhost:8765/index.html"  # served with the ONNX photo model and onnxruntime-web at /ortdist/
FONT_CSS = open("/tmp/fonts.css").read()
SHOTS = "/home/claude/ff/media"

OVERLAY = r"""
(() => {
  const st = document.createElement('style');
  st.textContent = `
  #capbar{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:1080px;width:calc(100% - 80px);
    background:rgba(31,42,68,.94);color:#fff;font:600 23px/1.35 'Nunito Sans',sans-serif;padding:14px 22px;border-radius:16px;
    z-index:99999;transition:opacity .25s;text-align:center}
  #capbar b{color:#FFC93C;font-family:Fredoka,sans-serif;font-weight:600}
  #fakecur{position:fixed;left:0;top:0;width:26px;height:26px;border-radius:50%;background:rgba(255,122,138,.55);
    border:3px solid #1F2A44;z-index:100000;pointer-events:none;transition:transform .55s cubic-bezier(.3,.7,.3,1)}
  #fakecur.tap{animation:tap .3s}
  @keyframes tap{50%{box-shadow:0 0 0 14px rgba(255,201,60,.6)}}
  #card0{position:fixed;inset:0;z-index:100001;background:#1F2A44;color:#fff;display:flex;flex-direction:column;justify-content:center;
    padding:0 110px;font-family:'Nunito Sans',sans-serif;transition:opacity .5s}
  #card0 h1{font:700 92px/1 Fredoka,sans-serif;color:#FFC93C;margin:0 0 18px}
  #card0 p{font-size:30px;margin:6px 0;max-width:none;color:#EAF4F4}
  #card0 .s{font-size:22px;color:#BFE6E3;margin-top:26px}`;
  document.head.appendChild(st);
  const c = document.createElement('div'); c.id = 'capbar'; c.style.opacity = 0; document.body.appendChild(c);
  const k = document.createElement('div'); k.id = 'fakecur'; k.style.transform = 'translate(640px,400px)'; document.body.appendChild(k);
  window.__cap = (h) => { c.innerHTML = h; c.style.opacity = h ? 1 : 0; };
  window.__card = (h) => { let d = document.getElementById('card0'); if (!h) { if (d) { d.style.opacity = 0; setTimeout(() => d.remove(), 600); } return; }
    if (!d) { d = document.createElement('div'); d.id = 'card0'; document.body.appendChild(d); } d.innerHTML = h; d.style.opacity = 1; };
  window.__move = (x, y) => { k.style.transform = `translate(${x - 13}px,${y - 13}px)`; };
  window.__tap = () => { k.classList.remove('tap'); void k.offsetWidth; k.classList.add('tap'); };
  window.__photoUrl = async (u) => { const b = await (await fetch(u)).blob(); loadFile(new File([b], 'pet.jpg', { type: 'image/jpeg' })); };
  window.__photo = async (v) => {
    const cv = document.createElement('canvas'); cv.width = 1200; cv.height = 900; const x = cv.getContext('2d');
    let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const gr = x.createLinearGradient(0, 0, 0, 900); gr.addColorStop(0, '#9ED2CF'); gr.addColorStop(1, '#E9D8B4'); x.fillStyle = gr; x.fillRect(0, 0, 1200, 900);
    for (let i = 0; i < 400; i++) { x.fillStyle = `rgba(${rnd()*255|0},${rnd()*255|0},${rnd()*255|0},.25)`; x.fillRect(rnd()*1200, rnd()*900, rnd()*30, rnd()*30); }
    drawCritter(x, 600, 470, 1.9, '#C98A4B', false);
    if (v.text) { x.fillStyle = '#fff'; x.fillRect(0, 0, 1200, 160); x.fillStyle = '#000'; x.font = 'bold 70px sans-serif'; x.fillText('ADOPT ME! CALL 012-3456789', 40, 110); }
    let out = cv; if (v.blur) { const c2 = document.createElement('canvas'); c2.width = 1200; c2.height = 900; const y = c2.getContext('2d'); y.filter = `blur(${v.blur}px)`; y.drawImage(cv, 0, 0); out = c2; }
    const b = await new Promise(r => out.toBlob(r, 'image/jpeg', 0.92)); loadFile(new File([b], 'pet.jpg', { type: 'image/jpeg' }));
  };
})();
"""

async def main():
    async with async_playwright() as p:
        br = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        ctx = await br.new_context(viewport={"width": 1280, "height": 720}, device_scale_factor=1,
                                   record_video_dir="/tmp/rec", record_video_size={"width": 1280, "height": 720})
        await ctx.route("**/fonts.googleapis.com/**", lambda r: r.fulfill(status=200, content_type="text/css", body=FONT_CSS))
        await ctx.route("**/fonts.gstatic.com/**", lambda r: r.abort())
        await ctx.add_init_script("window.STAYLESS_ORT_BASE = 'http://localhost:8765/ortdist/';")
        pg = await ctx.new_page()
        await pg.goto(PAGE); await pg.wait_for_timeout(500)
        await pg.evaluate(OVERLAY)
        W = pg.wait_for_timeout
        cap = lambda h: pg.evaluate("h => __cap(h)", h)
        async def click(sel, settle=500):
            el = pg.locator(sel).first
            await el.scroll_into_view_if_needed(); await W(350); bb = await el.bounding_box()
            x, y = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
            await pg.evaluate("([x,y]) => __move(x,y)", [x, y])
            await pg.mouse.move(x - 120, y - 60, steps=8); await pg.mouse.move(x, y, steps=14); await W(250)
            await pg.evaluate("__tap()"); await el.click(); await W(settle)
        async def scroll_to(sel):
            await pg.evaluate("s => document.querySelector(s).scrollIntoView({behavior:'smooth',block:'start'})", sel); await W(900)

        # Title card
        await pg.evaluate("h => __card(h)", "<h1>Stayless</h1><p>Shorter shelter stays, funded: AI fundraising for animal shelters and rescuers</p>"
                          "<p>Photo coach &nbsp;·&nbsp; Listing check &nbsp;·&nbsp; Sponsor board &nbsp;·&nbsp; Verified cheers</p>"
                          "<p class='s'>Every model runs in the visitor's browser: no AI API bills, no GPU servers.</p>")
        await W(6500); await pg.evaluate("__card('')"); await W(700)

        # 1. Photo coach
        await cap("<b>1 · Photo coach</b>, free for every rescuer. Drop in a listing photo; it never leaves the phone.")
        await W(3500)
        await pg.evaluate("u => __photoUrl(u)", "demo/c_blur.jpg"); await W(1500)
        await cap("A shaky shot: a DINOv2 image model, running on this device, flags blur and hidden eyes.")
        await W(5500)
        await pg.screenshot(path=f"{SHOTS}/shot1_coach.png")
        await pg.evaluate("u => __photoUrl(u)", "demo/c_far.jpg"); await W(1500)
        await cap("Pet too far away? It says so. Trained on 9,912 PetFinder.my photos; each tip is right 60%+ of the time on unseen ones.")
        await W(6000)
        await pg.evaluate("u => __photoUrl(u)", "demo/c_up.jpg"); await W(1500)
        await cap("A sharp photo: nothing to fix. Its appeal is modest, so the coach points to a strong story and sponsors.")
        await W(5500)
        await cap("Now the paid part:")
        await W(1800)
        await click("#buyGlow", 900)
        await cap("<b>Glow-Up Pack</b>: pay what you want from RM5, all to the shelter. Checkout is a sandbox in this demo.")
        await click("#amounts button:nth-child(2)", 600); await W(1500)
        await click("#payGo", 1500)
        await cap("The rescuer gets a ready-to-post adoption story and a 1080 px sponsor card with their photo.")
        await W(5000); await pg.screenshot(path=f"{SHOTS}/shot2_glowup.png")
        await click("#glowClose", 600)

        # 2. Listing check
        await cap("<b>2 · Listing check</b>: how likely is this pet to wait 100+ days for a home?")
        await click("[data-tab=listing]", 800)
        await W(4000)
        await cap("LightGBM on 14,993 past listings, validated so no rescuer is in both train and test: AUC 0.753.")
        await W(5500)
        await click("input[name=photos]", 300)
        await pg.fill("input[name=photos]", "5"); await pg.dispatch_event("input[name=photos]", "input"); await W(1500)
        await click("textarea[name=desc]", 300)
        await pg.keyboard.press("End")
        await pg.keyboard.type(" She is gentle with kids, sleeps on the sofa and walks well on a lead. Fully dewormed, waiting for her vaccines. Loves belly rubs and chicken.", delay=18)
        await cap("Add photos and a real story and the risk falls. Tips come from past listings and are shown as patterns, not promises.")
        await W(4500); await pg.screenshot(path=f"{SHOTS}/shot3_listing.png")
        await cap("<b>3 · Sponsor board</b>: pets most likely to wait longest come first, each with one costed need.")
        await click("#toBoard", 1200); await pg.evaluate("window.scrollTo(0,0)")
        await W(4500)
        await pg.evaluate("window.scrollTo({top:0,behavior:'smooth'})"); await W(900)
        await click(".pet:has-text('Boss') [data-act=sponsor]", 800)
        await click("#amounts button:nth-child(2)", 500); await click("#payGo", 1500)
        await cap("A pet lover funds Boss's skin treatment in two taps. The money goes to that pet's shelter.")
        await W(4000)
        await cap("Cheering is free. Brands pay per <b>verified</b> cheer, so Stayless checks timing, scrolling and pointer movement.")
        for i, n in enumerate([2, 3, 1, 4, 2, 5]):
            await pg.mouse.wheel(0, 120 if i % 2 == 0 else -80); await W(700)
            await click(f".pet:nth-child({n}) [data-act=cheer]", 1100 + 300 * (i % 3))
        await pg.evaluate("document.getElementById('shield').scrollIntoView({behavior:'smooth',block:'center'})"); await W(900)
        shield = await pg.text_content("#shieldTitle"); print("SHIELD:", shield)
        await cap("Six cheers in, this visit looks human, so its cheers count and the sponsor pays the shelter.")
        await W(4500); await pg.screenshot(path=f"{SHOTS}/shot4_board.png")
        await click("#botDemo", 1200)
        await cap("A scripted clicker is caught and earns nothing. On unseen human-like bots: 78% caught, 0.7% of real people blocked.")
        await W(6500)

        # 4. Money
        await cap("<b>4 · Where the money goes</b>: rescuers, pet lovers and brands pay; shelters receive it, less payment fees.")
        await pg.evaluate("window.scrollTo(0,0)"); await click("[data-tab=money]", 900)
        await W(5000)
        await scroll_to("#econTable")
        await cap("Per 1,000 monthly users: about $132 raised (P50) against about $0.80 running cost. Inference is client-side.")
        await W(6000); await pg.screenshot(path=f"{SHOTS}/shot5_money.png")
        await scroll_to("#adoptMetrics")
        await cap("Every number is out-of-fold, including the weak ones. Two notebooks on Kaggle (CPU and GPU); code on GitHub (MIT).")
        await W(6000)
        await cap("")
        await pg.evaluate("h => __card(h)", "<h1>Stayless</h1><p>Live demo: saggambharath.github.io/stayless</p>"
                          "<p>Code: github.com/saggambharath/stayless</p><p class='s'>PetFinder.my AI Fur Good hackathon on Kaggle. Payments in the demo are simulated.</p>")
        await W(6000)
        await ctx.close(); await br.close()

asyncio.run(main())

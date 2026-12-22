"""Live demo of http://localhost:8001: 4 photos -> comic one by one, then GENERATE painted portraits. Square 1080 recording."""
import glob, os
from playwright.sync_api import sync_playwright
OUT = r'D:\gans\demo\live_demo'
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(OUT + r'\*.webm'): os.remove(f)
PH = [rf'D:\gans\data\face2comics\512\A\{n}.jpg' for n in ('9116', '3360', '1822', '3510', '3707')]
with sync_playwright() as p:
    b = p.chromium.launch(channel='msedge', headless=True)
    ctx = b.new_context(viewport={'width': 1080, 'height': 1080}, record_video_dir=OUT, record_video_size={'width': 1080, 'height': 1080})
    pg = ctx.new_page(); pg.goto('http://localhost:8001')
    pg.add_style_tag(content='header{display:none!important}')  # no app name in the demo
    pg.click('[data-t=paint]'); pg.wait_for_timeout(1500)
    pg.click('[data-t=paint]'); pg.wait_for_timeout(1200)
    for ph in PH:
        pg.evaluate("document.getElementById('pb2').style.width='0'")
        pg.set_input_files('#file', ph)
        pg.wait_for_function("document.getElementById('pb2').style.width==='100%'", timeout=60000)
        pg.wait_for_timeout(2800)
    pg.click('[data-t=gen]'); pg.wait_for_timeout(1000)
    for _ in range(2):
        pg.fill('#p', ''); pg.type('#p', '> generate a painted portrait', delay=40)
        pg.click('#gbtn')
        pg.wait_for_function("document.getElementById('lab1').textContent.includes('COMPLETE')", timeout=120000)
        pg.wait_for_timeout(2500)
    ctx.close(); b.close()
print('recorded', glob.glob(OUT + r'\*.webm'))

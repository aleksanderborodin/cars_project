"""Render verified trajectory logs using the Kiln 3D scene and its car models."""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess

from playwright.async_api import async_playwright

KILN = Path.home()/'Desktop/Kiln/tools/game/render.py'
FONTS = Path.home()/'.local/share/fonts/kiln'
W, H, FPS = 1280, 720, 24

HUD = '''
function hud(gt){
  const ru = (x, n) => x.toFixed(n).replace('.', ',');
  document.getElementById('railL').textContent = 'KILN · CARRACING · SIM ROLLOUT';
  document.getElementById('railR').textContent = 'ТРАССА № 15 · СРАВНЕНИЕ КОНТРОЛЛЕРОВ';
  document.getElementById('lap').textContent = ru(Math.min(gt,20), 1) + ' с';
  document.getElementById('mainname').textContent = 'ВРЕМЯ СИМУЛЯЦИИ';
  document.getElementById('tower').innerHTML = `<div class="h"><span>Контроллер</span><span>Баллы</span></div>` + ORDER.map((k,j) => {
    const r=D.runs[k], done=gt>=r.lap, s=at(r,gt);
    const status=done ? (r.finish ? 'Финиш' : 'Без финиша') : 'В заезде';
    return `<div class="row replay-row ${k===MAINK?'hot':''}"><span>${j+1}</span><span>${r.name}<small>${status}</small></span><span>${ru(done?r.score:r.reward[s.i],2)}</span></div>`;
  }).join('');
  document.getElementById('tags').innerHTML = ORDER.map(k => {
    const c=cars[k].root, v=new THREE.Vector3(c.position.x,0.46,c.position.z).project(cam);
    return v.z>1 ? '' : `<div class="tag ${k===MAINK?'hot':''}" style="left:${(v.x+1)/2*W}px;top:${(1-v.y)/2*H}px">${TAG[k]}</div>`;
  }).join('');
}
'''


def build_page(log, work, three):
    spec = importlib.util.spec_from_file_location('kiln_render', KILN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    page = work/'race.html'
    mod.build_page(str(log), str(page), three=three.as_uri(), fonts=str(FONTS))
    s = page.read_text()
    s = s.replace('const ORDER = ["rl","evo","il","base"], TAG = {rl:"RL",evo:"EVO",il:"IL",base:"PID"};',
                  'const ORDER = ["rl","plan","evo"], TAG = {rl:"PPO",plan:"PPO+21",evo:"17"};')
    s = s.replace('const hp = D.runs.base.hits[0];', 'const hp = 50;')
    s = s.replace('const hitT = D.runs.base.t[hp];','const hitT = Infinity;')
    s = s.replace('const gameTime = t => t < hitT ? t : t < hitT + 0.08 ? hitT : t - 0.08;', 'const gameTime = t => t;')
    s = s.replace('const r = D.runs.base, age = gt - hitT, px = X(r.x[hp]), pz = Z(r.y[hp]);',
                  'const r = D.runs.evo, age = -1, px = 0, pz = 0;')
    s = s.replace('k < 900; k++', 'k < 440; k++')
    s = s.replace('D.curv[s.i] || 0', '0')
    a, b = s.index('function hud(gt){'), s.index('/* ---------------- camera')
    s = s[:a] + HUD + '\n' + s[b:]
    s = s.replace(' · lap</div>', '</div>')
    s = s.replace('</style>', '''
.tower{min-width:280px}.tower .replay-row{display:grid;grid-template-columns:18px 1fr 70px;gap:6px;align-items:center;text-align:left}
.replay-row small{display:block;font-size:11px;margin-top:2px}.replay-row span:last-child{text-align:right}
</style>''')
    page.write_text(s)
    return page


async def render(page, output):
    async with async_playwright() as api:
        browser = await api.chromium.launch(executable_path='/usr/bin/google-chrome', args=[
            '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--allow-file-access-from-files'])
        tab = await browser.new_page(viewport={'width': W, 'height': H})
        tab.on('pageerror', lambda e: print(f'Kiln page: {e}', flush=True))
        await tab.goto(page.as_uri())
        await tab.wait_for_function('window.READY === true', timeout=30000)
        await tab.evaluate('document.fonts.ready')
        cmd = ['ffmpeg','-v','error','-f','image2pipe','-framerate',str(FPS),'-vcodec','mjpeg','-i','-',
               '-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-movflags','+faststart',str(output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
            assert ff.stdin is not None
            for i in range(21*FPS):
                t = i/FPS
                mode = 'wide' if t < 2.5 or t >= 17.5 else 'follow'
                await tab.evaluate('([mode,t]) => {window.SHOT0=2.5; frame(mode,t)}',[mode,t])
                ff.stdin.write(await tab.screenshot(type='jpeg',quality=90,timeout=30000))
                if i % (5*FPS) == 0:
                    print(f'Rendered {t:.0f} s', flush=True)
            ff.stdin.close()
            if ff.wait() != 0:
                raise RuntimeError('ffmpeg encoder failed')
        await browser.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log', type=Path)
    p.add_argument('three', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    assert json.loads(args.log.read_text())['meta']['split'] == 'development'
    page = build_page(args.log, args.log.parent, args.three.resolve())
    asyncio.run(render(page, args.output))


if __name__ == '__main__':
    main()

"""Draw the two CarRacing control loops with the workstation's Kiln primitives."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from build_defense import HERE, kiln_fonts

FIGURES = HERE / 'figures'
KILN_TOOLS = Path.home() / 'Desktop' / 'Kiln' / 'tools'
W, H = 1440, 465


def drawings(K):
    def label(x, y, text, mono=False):
        return K.T(x, y, text, K.MA if mono else K.SA, 19 if mono else 22, 500, K.INK2, 'middle')

    def node(x, y, title, detail, art, hot=False, w=262, h=209):
        cx = x+w/2
        return (K.R(x, y, w, h, K.PAGE, K.E if hot else K.RULE, 3.5 if hot else 1.6, rx=13)
                + K.icon(art, x+18, y+12, w-36, h-83, quiet=True)
                + K.T(cx, y+h-51, title, K.SA, 27, 600, K.INK, 'middle')
                + label(cx, y+h-20, detail))

    xs = [21, 399, 777, 1155]
    plan = K.defs()
    for x, props in zip(xs, [('Наблюдение', 'Маска + скорости', 'environment'),
                             ('Политика PPO', 'Исходная команда', 'model'),
                             ('Прогноз и выбор', '7 / 21 × 1,6 с', 'simulator'),
                             ('Среда CarRacing', 'Исполняет первый шаг', 'car')]):
        plan += node(x, 58, *props, hot=x == xs[2])
    for i, text in enumerate(['данные', 'команда', 'действие']):
        a, b = xs[i]+276, xs[i+1]-15
        plan += K.arrow(a, 156, b, 156) + label((a+b)/2, 139, text, True)
    # The real environment feeds the next observation back into the same policy.
    plan += (K.path_arrow('M1286,283 V386 H152 V283') + label(719, 374, 'Следующее наблюдение после 4 кадров среды')
             + K.T(908, 34, 'ВЫБОР МАНЁВРА', K.MA, 18, 600, K.ED, 'middle'))

    evo = K.defs()
    xs = [38, 475, 912]
    for x, props in zip(xs, [('Агент', 'Предлагает функцию Python', 'agent'),
                             ('Оценка кандидата', '6 общих учебных трасс', 'car'),
                             ('Отбор программы', 'Максимум средней награды', 'checkpoint')]):
        evo += node(x, 58, *props, hot=x == xs[2], w=304)
    for i, text in enumerate(['код', 'награда']):
        a, b = xs[i]+318, xs[i+1]-15
        evo += K.arrow(a, 148, b, 148) + label((a+b)/2, 131, text, True)
    evo += (K.path_arrow('M1064,282 V365 H190 V282') + label(627, 351, 'Результат и лучшая версия → следующий раунд')
            + K.path_arrow('M1230,159 H1328 V285')
            + K.T(1362, 314, 'После 20 раундов', K.SA, 22, 600, K.INK, 'end')
            + K.T(1362, 342, 'Фиксация кода', K.SA, 22, 400, K.INK2, 'end')
            + K.T(1362, 370, 'Оценка на 20 трассах', K.SA, 22, 400, K.INK2, 'end')
            + K.T(1064, 34, 'ЛУЧШАЯ ВЕРСИЯ', K.MA, 18, 600, K.ED, 'middle'))
    return {'planning-loop': plan, 'evolution-loop': evo}


def build():
    sys.path.insert(0, str(KILN_TOOLS))
    import sheet as K

    FIGURES.mkdir(exist_ok=True)
    css = kiln_fonts()
    for name, art in drawings(K).items():
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
               f'<style>{css}</style>{K.R(0, 0, W, H, K.PAGE)}{art}</svg>')
        path = FIGURES/f'{name}.svg'
        path.write_text(svg, encoding='utf-8')
        with TemporaryDirectory(prefix='kiln-cars-') as profile:
            subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--disable-dev-shm-usage',
                            '--disable-background-networking', '--hide-scrollbars', '--force-device-scale-factor=1',
                            f'--user-data-dir={profile}', f'--window-size={W},{H}',
                            f'--screenshot={path.with_suffix(".png")}', path.as_uri()], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()

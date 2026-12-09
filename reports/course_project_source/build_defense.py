"""Build the self-contained course deck and report; export PDFs with Chrome if requested."""

import argparse
import base64
import html
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
MAIN = json.loads((REPORTS / 'paper_search_2026-10-30/summary.json').read_text())
AGENT = json.loads((REPORTS / 'agentic_local_2026-12-08/assessment.json').read_text())

CSS = '''
:root{color-scheme:light;--paper:#fcfcfb;--ink:#142033;--sub:#415169;--line:#d7dfe9;--wash:#eef3f8;--blue:#2a78d6;--orange:#eb6834;--night:#15233a}*{box-sizing:border-box}html{font-family:"DejaVu Sans",Arial,sans-serif;color:var(--ink);background:#e3e9f1}body{margin:0}main{margin:auto}.page{background:var(--paper);display:flex;flex-direction:column;position:relative;margin:20px auto;break-after:page}.page:last-child{break-after:auto}.deck .page{width:1280px;height:720px;padding:36px 54px 29px}.report .page{width:210mm;min-height:297mm;padding:15mm 15mm 13mm}.head,.foot{display:flex;justify-content:space-between;align-items:center;color:var(--sub);font-size:.61em;font-weight:700;letter-spacing:.09em;text-transform:uppercase}.head{border-bottom:1px solid var(--line);padding-bottom:10px;margin-bottom:17px}.foot{border-top:1px solid var(--line);padding-top:9px;margin-top:auto}.body{padding-bottom:12px}.deck{font-size:22px;line-height:1.39}.report{font-size:14px;line-height:1.5}.report .head{font-size:10px;margin-bottom:15px}.report .foot{font-size:10px}.report .body{padding-bottom:18px}
h1,h2,h3,p,ul,ol,figure{margin:0}h1,h2,h3{line-height:1.12;letter-spacing:-.026em}h1{font-size:2.43em;margin-bottom:.27em}h2{font-size:1.86em;margin-bottom:.35em}h3{font-size:1.06em;margin-bottom:.35em}p+p,p+ul,p+ol,ul+p,ol+p{margin-top:.45em}ul,ol{padding-left:1.17em}li+li{margin-top:.27em}.lead{font-size:1.02em;color:var(--sub);margin:0 0 .78em}.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.three{grid-template-columns:repeat(3,minmax(0,1fr))}.panel,.call,.formula{border:1px solid var(--line);padding:.62em .78em;border-radius:10px;background:#fff}.panel .tag{display:block;margin-bottom:.55em}.call{margin-top:.6em;background:var(--wash);border-left:4px solid #486997}.dark{background:var(--night);border-color:var(--night);color:#fff}.dark small{color:#d7e5fb}.formula{background:var(--wash);font-family:"DejaVu Sans",sans-serif;font-size:.95em;margin:.4em 0}.tag{font-weight:bold;color:#3d5373;letter-spacing:.07em;font-size:.61em;text-transform:uppercase}.small,small{font-size:.78em;color:var(--sub)}.report h2{margin:.62em 0 .42em}.report h2:first-child{margin-top:0}.report h3{margin-top:.75em}.report .panel h3{margin-top:0}.report .small{font-size:.86em}.report .call{margin:.65em 0}.space{margin-top:.65em}.tight{line-height:1.28}.stages{display:flex;gap:10px;align-items:stretch}.stages>*{flex:1}.stages .panel{padding:.55em .62em}.ref{color:#245187;text-underline-offset:2px}.tabs{display:flex;gap:8px;position:sticky;top:0;z-index:5;justify-content:center;background:var(--night);padding:8px}.tabs a{color:white;font-size:13px;text-decoration:none}.tabs a:hover,.tabs a:focus{text-decoration:underline}.notes{margin:0 0 1em}.deck .scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.86em;margin:.33em 0 .52em;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:.43em .58em;border-bottom:1px solid var(--line)}th{background:var(--wash);font-weight:700}td:not(:first-child),th:not(:first-child){text-align:right}.left td,.left th{text-align:left!important}.num{white-space:nowrap}.coverline{margin:1.15em 0}.coverline .panel{padding:.66em .8em}.hero{font-size:1.56em;font-weight:700;line-height:1.14;display:block;margin-bottom:.21em}.figure{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}.legend{font-size:.68em;color:var(--sub);display:flex;gap:15px;margin-bottom:5px}.key{display:inline-block;margin-right:5px;width:10px;height:10px;border:2px solid var(--blue);border-radius:50%}.key.search{background:var(--orange);border:0;border-radius:0;transform:rotate(45deg)}.plot{padding:0 22px 0 62px;font-size:.72em}.scale{position:relative;display:flex;justify-content:space-between;color:var(--sub);margin-top:9px;font-size:.83em}.track{position:relative;height:39px;border-bottom:1px solid var(--line);background:repeating-linear-gradient(to right,var(--line) 0 1px,transparent 1px 25%)}.track::after{content:"";position:absolute;right:0;top:0;bottom:0;border-right:1px solid var(--line)}.track strong{position:absolute;left:-61px;top:9px}.span{position:absolute;top:19px;height:2px;background:#97a6bb}.dot{position:absolute;width:13px;height:13px;top:13px;transform:translateX(-50%);z-index:2;outline-offset:5px}.dot::after{content:"";position:absolute;inset:-8px}.dot.b{background:var(--paper);border:3px solid var(--blue);border-radius:50%}.dot.s{background:var(--orange);border:1px solid var(--paper);transform:translateX(-50%) rotate(45deg)}.dot:hover,.dot:focus{z-index:3}.dot:hover::before,.dot:focus::before{content:attr(aria-label);position:absolute;left:14px;bottom:14px;white-space:nowrap;font-size:13px;background:var(--night);color:white;padding:5px 8px;transform:rotate(0deg);pointer-events:none}.dot.s:hover::before,.dot.s:focus::before{transform:rotate(-45deg);transform-origin:left bottom}.report a{overflow-wrap:anywhere}.report .body>p,.report .body>ul,.report .body>ol{margin-bottom:.58em}.report .formula{font-size:.98em}.report .panel p{margin-bottom:0}
@media screen and (max-width:1290px){.deck{min-width:1280px}}@media print{html{background:#fff}body{print-color-adjust:exact;-webkit-print-color-adjust:exact}.tabs{display:none}.page{margin:0!important}.deck .page{width:1280px;height:720px}.report .page{min-height:296.8mm}.dot::before{display:none}}
'''

LINKS = {
    'Gymnasium': 'https://gymnasium.farama.org/environments/box2d/car_racing/',
    'World Models': 'https://worldmodels.github.io/',
    'POPLIN': 'https://arxiv.org/abs/1906.08649',
    'Pezzato et al.': 'https://arxiv.org/abs/2307.09105',
    'PPO': 'https://arxiv.org/abs/1707.06347',
    'Recurrent PPO': 'https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html',
    'Chang et al.': 'https://proceedings.mlr.press/v306/chang26a.html',
}


def link(label, url=None):
    return f'<a class="ref" href="{html.escape(url or LINKS[label], quote=True)}">{html.escape(label)}</a>'


def num(value, places=2):
    return f'{value:.{places}f}'.replace('-', '−').replace('.', ',')


def table(headers, rows, left=False):
    head = ''.join(f'<th scope="col">{x}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{x}</td>' for x in row) + '</tr>' for row in rows)
    return f'<table class="{"left" if left else ""}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def panel(title, body, label='', dark=False):
    tag = f'<span class="tag">{label}</span>' if label else ''
    return f'<div class="panel{" dark" if dark else ""}">{tag}<h3>{title}</h3><p>{body}</p></div>'


def call(text):
    return f'<p class="call">{text}</p>'


def formula(text):
    return f'<p class="formula">{text}</p>'


def completion_plot():
    rows = []
    for model in range(3):
        direct = 100 * CONDITIONS[model, 'direct']['completion']
        search = 100 * CONDITIONS[model, 'search21']['completion']
        span = f'<span class="span" style="left:{direct}%;width:{search-direct}%"></span>'
        marks = []
        for variant, name, value in [('b', 'напрямую', direct), ('s', 'поиск', search)]:
            if variant == 's' and direct == search:
                continue
            tag = f'Модель {model}: {name} — {num(value, 1)}%'
            if direct == search:
                tag = f'Модель {model}: оба режима — 0%'
            marks.append(f'<span tabindex="0" class="dot {variant}" style="left:{value}%" aria-label="{tag}" title="{tag}"></span>')
        rows.append(f'<div class="track"><strong>PPO {model}</strong>{span}{"".join(marks)}</div>')
    return ('<figure aria-label="Доля финишей; точные значения в соседней таблице"><div class="legend">'
            '<span><i class="key"></i>Напрямую</span><span><i class="key search"></i>Поиск 21</span></div>'
            f'<div class="plot">{"".join(rows)}<div class="scale"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>'
            '</figure>')


TRAIN = table(['Кадры среды', 'Модель 0', 'Модель 1', 'Модель 2'], [
    ('0,2 млн', '584,86', '317,32', '−93,13'), ('0,5 млн', '734,57', '596,35', '−93,13'),
    ('<b>1 млн · выбор</b>', '<b>858,11</b>', '<b>869,23</b>', '<b>−17,89</b>'),
    ('2 млн', '779,22', '823,54', '−20,41'),
])
CONDITIONS = {(row['seed'], row['condition']): row for row in MAIN['conditions']}
CONTRAST = next(row for row in MAIN['contrasts'] if row['contrast'] == 'search21_minus_direct')


def result_cell(seed, name, counts=False):
    row = CONDITIONS[seed, name]
    completion = str(round(200 * row['completion'])) if counts else f"{num(100 * row['completion'], 1).removesuffix(',0')}%"
    return f'<span class="num">{num(row["mean_return"])} / {completion}</span>'


def delta(row, interval):
    value = num(row['mean_return_change'])
    sign = '+' if row['mean_return_change'] > 0 else ''
    low, high = map(num, row['paired_track_bootstrap95'])
    return f'{sign}{value} [{low}; {high}]' if interval else f'{sign}{value}'


def search_table(interval):
    return table(['Модель', 'Напрямую', 'Поиск 21', 'Δ [95%]' if interval else 'Δ награды'], [
        (str(seed), result_cell(seed, 'direct', counts=True), result_cell(seed, 'search21', counts=True), delta(row, interval))
        for seed, row in enumerate(CONTRAST['by_seed'])
    ])


SEARCH = search_table(interval=True)
ADJ = table(['Условие', 'Модель 0', 'Модель 1', 'Модель 2'], [
    (label, *(result_cell(seed, name) for seed in range(3)))
    for name, label in [('direct', 'Напрямую'), ('fixed', 'Постоянная поправка'), ('search7', 'Поиск по 7'), ('search21', 'Поиск по 21')]
])
AGENT_TABLE = table(['Замороженный контроллер', 'Средняя награда', 'Финиши', 'Покрытие'], [
    (label, num(AGENT['metrics'][key]['return']), f"{round(20 * AGENT['metrics'][key]['success'])} / 20", f"{num(100 * AGENT['metrics'][key]['progress'], 1)}%")
    for key, label in [('parent', 'Исходные правила'), ('grid', 'Подбор двух параметров'), ('mutator', '<b>Эволюция кода · раунд 17</b>')]
])
PENALTIES = table(['Условие · 20 трасс', 'Модель 0', 'Модель 1'], [
    ('Напрямую', '863,55', '880,05'), ('Исходный штраф', '885,70', '860,90'),
    ('¼ штрафов', '899,09', '865,47'), ('Без этих штрафов', '881,19', '821,67'),
])

STILL = base64.b64encode((HERE / 'kiln-opener-still.jpg').read_bytes()).decode('ascii')
SOURCES = [
    'Курс · 10 декабря 2026', 'Gymnasium · env/protocol.py', 'Метрики · docs/EXPERIMENT.md',
    'Литература', 'Контрольные точки · октябрь 2026',
    'Реализация · planning/policy_search.py', 'Основная серия · 31 октября 2026',
    'Разбор модели 1 · 30 октября 2026', 'Протокол эволюции · 8 декабря 2026',
    'Код победителя · раунд 17', 'Фиксированная оценка · 8 декабря 2026',
    'Заключение', 'Осн. серия · 31 октября 2026', 'Пилот · 31 октября 2026',
    'Геометрические проверки · 29 октября 2026', 'Малые серии · 28–29 октября 2026',
]


def kiln_fonts():
    folder = Path.home() / '.local/share/fonts/kiln'
    specs = [('IBM Plex Sans Condensed', 'IBMPlexSansCondensed-Regular.ttf', 400),
             ('IBM Plex Sans Condensed', 'IBMPlexSansCondensed-SemiBold.ttf', 600),
             ('IBM Plex Sans Condensed', 'IBMPlexSansCondensed-Bold.ttf', 700),
             ('IBM Plex Mono', 'IBMPlexMono-Regular.ttf', 400),
             ('IBM Plex Mono', 'IBMPlexMono-SemiBold.ttf', 700)]
    return ''.join(f'@font-face{{font-family:"{family}";font-weight:{weight};src:url(data:font/ttf;base64,{base64.b64encode((folder / file).read_bytes()).decode("ascii")}) format("truetype")}}' for family, file, weight in specs)

SLIDES = [
('Введение', 'Вождение в CarRacing', f'''<p class="lead">Поиск манёвров и оптимизация правил управления</p>
<div class="cols"><div>{panel('А · Поиск манёвра', 'Сравнение прямого управления и выбора манёвра в программном симуляторе при фиксированной политике.')}
<div class="space">{panel('Б · Эволюция кода', 'Оптимизация программы управления по результатам заездов.')}</div></div>
<figure class="footage"><span class="chip">SIM ROLLOUT</span><a href="CarRacing-Kiln-Opener.mp4"><img src="data:image/jpeg;base64,{STILL}" alt="Трёхмерная визуализация заездов CarRacing: шесть машин на одной трассе"></a><figcaption><a class="ref" href="CarRacing-Kiln-Opener.mp4">Демонстрация заездов CarRacing</a></figcaption></figure></div>
{call('<b>Цель:</b> измерить вклад моделирования и выбора действий в результат управления.')}'''),
('Среда и данные', 'Среда, наблюдения и критерии оценки', f'''<p class="lead">{link('Gymnasium')} CarRacing-v3: генератор создаёт замкнутые трассы; машина получает непрерывные команды руля, газа и тормоза.</p>
<div class="cols">{panel('Вход контроллера', 'Идеальная маска дороги и видимости в радиусе <b>30 м</b> (сетка 61 × 61), продольная и поперечная скорости, скорость вращения и предыдущее действие.')}{panel('Эпизод и метрики', 'Физика: 50 Гц; команда действует до 4 кадров (80 мс). Лимит — 1000 кадров. Среда даёт очки за впервые посещённые участки, вычитает 0,1 за кадр и штрафует выезд за границу поля.')}</div>
{call('<b>Метрики:</b> средняя официальная награда по всем заездам и доля финишей. Финиш — событие завершения круга до 1000-го кадра без выезда за границу поля.')}'''),
('Постановка задачи', 'Выбор действия при фиксированной политике', f'''<p class="lead">Дорога наблюдается частично: oₜ — локальные входы, hₜ — память LSTM, aₜ — руль, газ и тормоз.</p>
{formula('Напрямую: aₜ = πθ(oₜ, hₜ). &nbsp; С поиском: k* = argminₖ Ĵ(k), &nbsp; aₜ = aₜ⁽ᵏ*⁾.')}
<p>Политика πθ и её веса θ одинаковы. Поиск сравнивает K вариантов в реконструированном мире. Он исполняет только первую команду выбранного манёвра, затем получает новое наблюдение.</p>
{formula('R = Σ rₙ — награда среды за весь заезд. &nbsp; Δ = (1/N) Σᵢ [Rпоиск(i) − Rнапрямую(i)].')}
{call('<b>Две разные оценки:</b> Ĵ — приближённая цена манёвра в модели; R — результат в Gymnasium. Δ считается попарно на одних и тех же трассах, чтобы их трудность не смешивалась с эффектом метода.')}'''),
('Обзор', 'Предшествующие исследования', f'''<div class="cols three">{panel(link('World Models'), 'Ha и Schmidhuber, 2018. Показывает роль компактного наблюдения и памяти в CarRacing. У нас локальную геометрию даёт датчик, а LSTM хранит историю.')}{panel(link('POPLIN'), 'Wang и Ba, ICLR 2020. Политика направляет поиск. У нас одна замороженная политика предлагает базовый манёвр, а поиск сравнивает плавные поправки.')}{panel(link('Pezzato et al.', LINKS['Pezzato et al.']), 'RA-L, 2025. Физический симулятор используется для оценки действий. У нас мир реконструируется по локальным наблюдениям.')}</div>
{call(f'<b>Наш вклад:</b> контролируемое сравнение с поиском и без него на одной политике и отдельный эксперимент с переписыванием правил. {link("Chang et al.")} (ICML 2026) также показывают, почему модельный поиск может не улучшить итог.')}'''),
('А · Обучение', 'Обучение трёх рекуррентных политик PPO', f'''<p class="lead">Две свёртки кодируют маски. Признаки объединяются с 6 числами (3 сигнала движения + 3 прошлые команды); далее — признаки 128, LSTM 128 у актора, головы MLP 64 → 64.</p>
<div class="cols"><div>{TRAIN}</div>
<div>{panel('Обучение и выбор', f'{link("PPO")} ограничивает изменение политики (clip 0,2); функция потерь также содержит ошибку предсказания ценности. Контрольные точки сравниваются по средней награде без поиска на 50 трассах разработки. После отбора веса и нормализация фиксируются.')}</div></div>'''),
('А · Внутренняя симуляция', 'Цикл планирования с программной моделью', f'''<p class="lead">Планировщик формирует варианты управления и оценивает последствия их исполнения.</p>
<div class="stages">{panel('1 · Реконструкция', 'Из маски строим линию дороги. За границей видимости — продолжение по касательной. Состояние колёс оцениваем по наблюдениям.')}{panel('2 · Предложения', 'Берём исходную политику и плавные поправки к трём командам между тремя узлами. Всего 7 или 21 вариант.')}{panel('3 · Моделирование', 'Box2D и код механики Gymnasium в отдельных мирах. 20 решений × 4 кадра = 1,6 с прогноза.')}{panel('4 · Выбор', 'Минимум цены: минус продвижение плюс штрафы за край дороги, удаление от оси, скольжение и неизвестную область.')}</div>
{call('Исполняется первая команда выбранного манёвра. После нового наблюдения цикл повторяется.')}'''),
('А · Основной результат', 'Поиск повысил долю финишей у моделей 0 и 1', f'''<p class="lead">200 общих трасс разработки. В таблице указаны средняя награда и число финишей; Δ — разность наград.</p>
<div class="figure">{completion_plot()}<div>{search_table(interval=False)}</div></div>
{call('<b>+73 и +47 финишей</b> для моделей 0 и 1, но награда выросла только у модели 0. Модель 2 не финиширует. Среднее Δ по трём моделям: <b>+2,89</b> [−21,10; +23,69], описательный 95% интервал по моделям и трассам.')}'''),
('А · Разбор и проверка', 'У модели 1 снижение награды связано с меньшим покрытием', f'''<div class="cols"><div><h3>Модель 1 · отдельный режим поиска по 7</h3>
{table(['200 трасс', 'Напрямую', 'Поиск 7'], [('Число финишей', '61', '77'), ('Посещённые участки', '96,05%', '93,80%'), ('Кадры за заезд', '950,57', '951,74'), ('Средняя награда', '865,42', '842,87')])}
</div><div>
{panel('Контрольные варианты', 'Случайный выбор из тех же вариантов не дал финишей; постоянная поправка не повторила эффект поиска. Снижение штрафов не исправило проигрыш у модели 1.')}
<div class="space">{panel('Задержка планирования', 'У модели 0 p95 задержки поиска 21 — <b>362 мс</b> при интервале действия <b>80 мс</b>.')}</div></div></div>'''),
('Б · Эволюция кода', 'Агент оптимизирует программу управления между заездами', f'''<p class="lead">Исходный контроллер поддерживает заданную скорость и направляет автомобиль к точке на оси дороги.</p>
<div class="cols">{panel('Подбор параметров', 'Сетка: 5 целевых скоростей × 4 коэффициента руля. Двадцать вариантов, структура программы неизменна.')}{panel('Эволюция кода', 'Codex (GPT-6.2 Sol): одна непрерывная сессия, 20 предложений кода. После оценки агент получает результат и предлагает новый вариант; видит успешные и неудачные попытки.')}</div>
{formula('Предложить код → проверить допустимость → проехать 6 учебных трасс → оставить лидера по средней награде.')}
{call('Оба метода используют исходный контроллер, одинаковые наблюдения и частоту действий. Отбор проводится на 6 учебных трассах, оценка — на 20 трассах разработки.')}'''),
('Б · Что изменилось в коде', 'Раунд 17 изменил управление скоростью и сохранил руление', f'''<div class="cols three">{panel('1 · Геометрия', 'Ось локальной дороги даёт смещения на 7, 15 и 25 м и видимую дальность. По этим точкам оцениваем кривизну.')}{panel('2 · Целевая скорость', 'Берём наименьшее из ограничений по кривизне, видимости и верхней скорости. На хорошо видимой прямой разрешаем ехать быстрее.')}{panel('3 · Газ и тормоз', 'Газ ограничен запасом по боковой нагрузке, видимостью и скольжением. При скорости выше цели контроллер тормозит.')}</div>
{formula('vцель = min(предел сверху, предел по кривизне, предел по видимости).')}
{call('Программа раунда 17 выбрана по средней награде на учебных трассах и зафиксирована перед оценкой.')}'''),
('Б · Результат и демонстрация', 'Раунд 17 превзошёл результат подбора параметров', f'''<p class="lead">20 общих трасс разработки. Покрытие — доля посещённых участков.</p>
{AGENT_TABLE}
<div class="cols"><div>{panel('+125,62 балла к сетке', 'Рост награды на 20 из 20 трасс. Парный бутстрэп-интервал 95%: [+105,78; +145,40].')}</div><div>{panel('Демонстрация · трасса №15', 'Исходный контроллер: 857,36, без финиша. Раунд 17: 909,30, финиш. <a class="ref" href="CarRacing-Kiln-Comparison-RU.mp4">Смотреть заезды</a>.')}</div></div>'''),
('Выводы и планы', 'Результаты и направления дальнейшей работы', f'''<div class="cols three">{panel('Поиск во время заезда', 'Доля финишей выросла у моделей 0 и 1. Средняя награда изменилась на +22,06 и −20,05 балла соответственно.')}{panel('Код между заездами', 'Программа раунда 17 превзошла результат подбора по сетке на 125,62 балла в среднем.')}{panel('Следующие шаги', 'Разделить ошибку прогноза и ошибку критерия выбора, проверить более сильные базовые методы, повторить эволюцию и затем оценить зафиксированные методы на нетронутых трассах.')}</div>'''),
('Приложение А · Контроли', 'Контрольные условия основного сравнения', f'''<p class="lead">На каждый режим — одни и те же 200 трасс. В ячейке: средняя награда / доля финишей.</p>{ADJ}
<p>Для 7 и 21 вариантов добавлено по три независимых потока случайного выбора из того же семейства манёвров. На всех 18 сочетаниях «модель × случайный поток × бюджет» — 0% финишей. С учётом прямого, фиксированного и двух поисков: 30 условий, 6000 оценочных эпизодов в итоговых таблицах с учётом переиспользованных панелей.</p>
{call('Случайный выбор проверяет ценность ранжирования относительно случайного манёвра, но прямое управление остаётся главным контролем.')}'''),
('Приложение Б · Функция цены', 'Снижение штрафов не устранило падение награды модели 1', f'''<div class="cols"><div>{PENALTIES}</div><div>{panel('Протокол', 'Поиск по 7 вариантам на 20 трассах разработки. Изменяется только вес штрафов внутренней функции цены. В таблице указана средняя награда.')}</div></div>
{call('Четверть штрафов повысила средний балл относительно исходного поиска, но для модели 1 осталась на 14,58 балла ниже прямого управления. Ни один вариант не прошёл критерий улучшения над обоими контролями у обеих моделей.')}'''),
('Приложение В · Прогноз и выбор', 'Более точный прогноз не гарантирует лучшее управление', f'''<div class="cols">{panel('Одна политика · 5 трасс', 'Привилегированная подстановка реальной геометрии за пределами видимости улучшила прогноз скорости на 15 окнах записанных действий (RMSE через 1,6 с: 31,35 → 0,005 м/с), но в отдельных замкнутых заездах вариант с истинной дорогой снизил награду: 906,99 → 429,64.')}{panel('Проверка продолжения · 20 трасс', 'При той же привилегированной модели дороги замена прямого хвоста опорной линии на истинный улучшила результат: 527,60 → 813,85. Исторический локальный поиск на этой панели: 885,70. Это диагностический контекст, не равный по входам контроль.')}</div>'''),
('Приложение Г · Другие методы', 'Дополнительные эксперименты с поиском и обучением', f'''{table(['Проверка', 'Что получилось'], [('Поиск по последовательностям', 'На 20 трассах: простая выборка с коррелированным шумом 884,86 / 70%; адаптация iCEM 634,13 / 15% при равном бюджете. Исторический трёхузловой поиск: 905,94 / 85%.'), ('Пиксельный PPO · другой протокол', 'Вход 64 × 64, одно действие на кадр. Из одного обучения лучший чекпойнт на 1 млн решений: 843,82 и 19/50 финишей; на 4 млн — 645,80 и 2/50.'), ('Ранние проверки физики', 'Программная физика точнее гребневой регрессии в записанных переходах; победа над фиксированным контроллером по награде в ранней малой серии не установлена.')], left=True)}'''),
]


def document(kind, title, pages):
    size = '1280px 720px' if kind == 'deck' else 'A4'
    nav = ('<nav class="tabs"><a href="#p1">Начало</a><a href="#p7">Поиск: результаты</a>'
           '<a href="#p11">Эволюция: результаты</a><a href="#p13">Приложение</a></nav>') if kind == 'deck' else ''
    sections = []
    for i, (label, name, content) in enumerate(pages, 1):
        heading = 'h1' if i == 1 else 'h2'
        source = SOURCES[i - 1] if kind == 'deck' else 'Отчёт · результаты разработки'
        content = content.replace('href="CarRacing-Kiln-', 'href="../course_project/CarRacing-Kiln-')
        sections.append(f'<section class="page" id="p{i}"><header class="head"><span>KILN · {label}</span><span>{i:02d} / {len(pages):02d}</span></header><div class="body"><{heading}>{name}</{heading}>{content}</div><footer class="foot"><span>Александр Бородин · CarRacing</span><span>{source}</span></footer></section>')
    kiln = (HERE / 'kiln-defense.css').read_text(encoding='utf-8')
    license_text = (Path.home() / '.local/share/fonts/kiln/IBM-Plex-LICENSE.txt').read_text(encoding='utf-8')
    return (f'<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{kiln_fonts()}{CSS}{kiln}@page{{size:{size};margin:0}}</style></head><body>{nav}<main class="{kind}">'
            + ''.join(sections) + f'</main><script type="text/plain" id="font-license">{license_text}</script></body></html>\n')


REPORT = [
('Отчёт · аннотация', 'Вождение в CarRacing', f'''<p class="lead">Поиск манёвров во время заезда и эволюция правил между заездами</p>
<p>Работа посвящена управлению автомобилем при частичном наблюдении трассы в Gymnasium CarRacing-v3. Цель — измерить вклад моделирования и выбора действий в результат управления. В первом эксперименте фиксированная политика сравнивается с той же политикой, дополненной планированием. Во втором эксперименте программа управления оптимизируется по результатам заездов.</p>
<div class="cols">{panel('А · Выбираем действие', 'Замороженная рекуррентная PPO-политика предлагает базовое действие. Программный симулятор проверяет 7 или 21 вариант, выбирает по внутренней цене, исполняет первый шаг и повторяет цикл.')}{panel('Б · Меняем контроллер', 'Агент меняет правила управления между заездами. После 20 раундов лучшая программа фиксируется и оценивается без вызовов агента.')}</div>
{call('<b>Результат:</b> поиск повысил долю финишей у двух обученных водителей, но повысил награду только у одного из них. В отдельном пилоте эволюция кода обошла выбранную сетку параметров на 20 трассах разработки.')}
'''),
('Отчёт · система', '1. Среда, интерфейс и метрики', f'''<h3>Среда</h3><p>Использована стандартная механика Gymnasium CarRacing-v3: непрерывное действие <code>aₜ = (steer, gas, brake)</code>, физика 50 Гц, лимит 1000 кадров среды и порог завершения круга 0,95. Официальная награда начисляется за новые дорожные плитки и вычитает 0,1 балла за каждый кадр; выезд за границу поля учитывается отдельно.</p>
<h3>Информационный контракт локального эксперимента</h3>{table(['Компонент', 'Что получает контроллер'], [('Дорога', 'Идеальная локальная маска 30 м, 61 × 61; отдельные маски видимости и занятости'), ('Состояние', 'Продольная и поперечная скорости, угловая скорость, предыдущее действие'), ('Чего нет', 'Полной карты, идентификатора трассы и истинного состояния контакта колёс')], left=True)}
<h3>Метрики</h3><p><b>Награда за заезд</b> — сумма официальных наград за весь эпизод, включая неудачные заезды. <b>Финиш</b> — событие завершения круга до 1000-го кадра без выхода за границу. Главная метрика Δ — средняя разность наград поиска и прямого управления на одних и тех же трассах. Дополнительно измеряем покрытие дороги, время вне дороги, длительность заезда и задержку принятия решения.</p>
{call('Первые 50 из 200 трасс основной серии использовались для выбора контрольных точек PPO. Независимый итоговый тест не проводился.')}'''),
('Отчёт · система', '2. Онлайн-поиск: полный цикл', f'''<ol><li><b>Наблюдение:</b> локальные маски и сигналы движения поступают в замороженный LSTM-контроллер. Только реальное наблюдение продвигает память политики.</li><li><b>Предложения:</b> сохраняется исходное действие; к нему добавляются плавные поправки, заданные тремя узлами для руля, газа и тормоза.</li><li><b>Внутренние миры:</b> для каждого кандидата создаётся независимая реконструкция. Используются уравнения движения Gymnasium и Box2D. Контакт колёс оценивается по наблюдениям; дорога за границей видимости продолжается по касательной.</li><li><b>Прогон:</b> 20 решений по 4 кадра дают горизонт 1,6 с. Состояние памяти обновляется отдельно для каждого кандидата.</li><li><b>Выбор и действие:</b> выбирается кандидат с минимальной ценой; исполняется его первая команда. Через четыре кадра цикл повторяется.</li></ol>
{formula('Ĵ(b) = −progress + departure_cost + centre_cost + slip_cost + unknown_cost;  b* = argmin_b Ĵ(b).')}
<p>Функция цены используется для выбора манёвра, а официальная награда среды — для сравнения результатов заездов.</p>
<h3>Архитектура PPO</h3><p>Две свёртки кодируют маски дороги и видимости. К ним добавляются сигналы движения и прошлое действие, после чего получается вектор из 128 признаков. В ветке выбора действия — LSTM на 128 состояний; у веток действия и ценности — по два полносвязных слоя ширины 64. Рекуррентный PPO ограничивает изменение политики (clip 0,2), а ошибка оценки ценности входит в потери с весом 0,5. GAE λ = 0,95, γ = 0,99, начальный шаг обучения 10⁻⁴. На оценке веса и нормализация заморожены.</p>'''),
('Отчёт · система', '3. Обучение и контрольные условия', f'''<h3>Три запуска</h3>{TRAIN}<p>В каждой колонке — средняя награда без поиска на одних и тех же 50 трассах разработки. По этому критерию для каждого запуска выбрана версия примерно на миллионе кадров среды, затем веса и нормализация зафиксированы. Третий запуск не научился финишировать. Он оставлен в сравнении: компенсирует ли поиск слабую политику?</p>
<h3>Контрольные условия</h3>{table(['Условие', 'Зачем'], [('Напрямую', 'Показывает, как едет та же политика без планирования'), ('Постоянная поправка', 'Проверяет дешёвую коррекцию без симулятора'), ('Поиск по 7 или 21 варианту', 'Проверяет эффект бюджета при одной и той же политике'), ('Случайный выбор из 7 или 21', 'Отделяет пользу ранжирования от простого добавления вариаций')], left=True)}
<p>Для каждого обученного водителя контрольная точка, протокол наблюдений, частота действий и набор трасс одинаковы. Случайный контроль выбирает манёвр без оценки в симуляторе; использованы три потока случайности на каждый бюджет. Ни один случайный режим не дал финишей.</p>'''),
('Отчёт · результаты', '4. Основной результат: поиск зависит от водителя', f'''{SEARCH}
<p>В двух средних колонках: средняя награда / число финишей из 200. Поиск по 21 варианту даёт модели 0 прирост +22,06 балла и +36,5 процентного пункта по финишам. У модели 1 награда падает на 20,05 балла, хотя доля финишей растёт с 30,5% до 54%. Модель 2 по-прежнему не финиширует. Средняя разность по трём моделям составляет +2,89 балла, описательный 95% интервал [−21,10; +23,69].</p>
<h3>Разбор модели 1</h3>{table(['Показатель', 'Прямое управление', 'Поиск по 7 вариантам'], [('Финиши', '61', '77'), ('Посещённые участки', '96,05%', '93,80%'), ('Средние кадры', '950,57', '951,74'), ('Средняя награда', '865,42', '842,87')])}
<p>Число финишей выросло, но в незавершённых заездах снизилось покрытие. В этой серии не было выездов за границу поля: награда равна 1000 × доля посещённых участков − 0,1 × число кадров. Снижение покрытия объясняет основную часть потери награды.</p>
{call('Интервалы описательные: для отдельной модели повторно выбирали трассы, для общего эффекта — и трассы, и модели. Три запуска, включая одну необучившуюся модель, не устанавливают эффект для новых водителей.')}
<h3>Вычислительная цена</h3><p>У модели 0 95-й процентиль задержки для 21 варианта составил 362,11 мс при интервале действий 80 мс. Среда приостанавливается на время расчёта.</p>'''),
('Отчёт · диагностика', '5. Что проверяли после основного результата', f'''<h3>Меняли только внутренние штрафы</h3>{PENALTIES}<p>Снижение штрафов до четверти повысило среднюю награду по сравнению с исходным поиском у обеих моделей, но для модели 1 проиграло прямому управлению на 14,58 балла. Заранее требовалось обойти оба контроля у обеих моделей; ни один вариант этого не сделал. Полное снятие штрафов увеличило среднее число наблюдаемых шагов вне дороги у модели 1 с 4,65 до 62,75.</p>
<h3>Независимо подставляли два вида истинной геометрии</h3>{table(['Условие · 5 трасс', 'Награда / финиши', 'Что подставили'], [('Локальный контроль', '906,99 / 4 из 5', 'Ничего'), ('Видимая ось', '758,96 / 0 из 5', 'Точную опорную линию внутри зоны видимости'), ('Скрытая дорога', '429,64 / 0 из 5', 'Дорогу за пределами видимости'), ('Обе подстановки', '594,21 / 0 из 5', 'И опорную линию, и скрытую дорогу')], left=True)}
<p>На записанных командах истинная дорога снизила ошибку прогноза скорости через 1,6 с (RMSE: 31,35 → 0,00536 м/с). Но в новых заездах эти варианты ехали медленнее и не успевали финишировать. На 20 трассах замена прямого хвоста опорной линии на истинный дала 527,60 → 813,85 балла, ниже исторического локального поиска (885,70). Это диагностика с привилегированной информацией, не сравнение равных датчиков.</p>
<h3>Другие варианты</h3><p>На 20 трассах обычная выборка последовательностей дала 884,86 и 70% финишей, а адаптация iCEM с тем же бюджетом — 634,13 и 15%. Исторический поиск с тремя узлами: 905,94 и 85%. Программная физика предсказывала записанные переходы лучше гребневой регрессии, но в ранней серии не показала надёжного выигрыша по награде над фиксированным контроллером.</p>
<p>Отдельный пиксельный PPO (64 × 64, два серых кадра, одна команда на кадр) дал на 50 трассах 843,82 балла и 19 финишей после миллиона решений; после четырёх миллионов — 645,80 и 2 финиша. Это другой протокол наблюдений и частоты действий: его результаты не объединяем с локальным поиском.</p>'''),
('Отчёт · эволюция', '6. Как агент улучшал код управления', f'''<h3>Протокол</h3><p>20 раундов в одной непрерывной сессии Codex GPT-6.2 Sol, CLI 0.174.0. По схеме «кандидат → измерение → обратная связь» из проекта Fixplain агент предлагал одну функцию Python <code>drive</code> с арифметикой и условиями. Код проверяли перед запуском. Агенту показывали награду, финиши, скорость и команды педалей на учебных трассах; итоговую панель и скрытую геометрию не показывали. Новая версия становилась лидером только при росте средней официальной награды.</p>
<div class="cols">{panel('Отбор', 'Шесть общих учебных трасс. Двадцать предложений агента против сетки из пяти целевых скоростей и четырёх коэффициентов руля. Агент не получал баллы сетки.')}{panel('Оценка', '20 отдельных трасс разработки. Одинаковые наблюдения, реконструкция дороги и частота действий у трёх замороженных программ. Агент во время заезда не вызывается.')}</div>
{AGENT_TABLE}
<p>Против сетки: +125,62 балла, выигрыш на 20 из 20 трасс, описательный парный 95% интервал [+105,78; +145,40]. Против исходника: +242,11 балла, 12 побед и 8 поражений. Раунд 17 сохранил руление и изменил скорость, газ и тормоз с учётом кривизны, видимости и бокового скольжения.</p>
{call('Сопоставлено число попыток, а не вычисления: 296 946 кадров среды на всю серию, ноль внутренних шагов физики; 20 вызовов агента заняли суммарно 12,7 минуты. Одна линия не устанавливает общего превосходства агентов над настройкой параметров.')}
<h3>Демонстрация</h3><p><a class="ref" href="CarRacing-Kiln-Comparison-RU.mp4">Сравнение заездов на трассе №15</a>: исходный контроллер — 857,36 балла, без финиша; программа раунда 17 — 909,30 балла, с финишем.</p>'''),
('Отчёт · выводы', '7. Что следует из экспериментов', f'''<h3>Результат</h3><p>При одинаковых весах, датчиках и трассах онлайн-поиск повышал долю финишей у двух умеющих ездить моделей, но средняя награда менялась в разные стороны. Следовательно, польза ранжирования зависит от исходной политики и метрики. В независимом по устройству опыте агент нашёл локальные правила управления скоростью, которые в одной линии обошли исходный код и выбранную сетку параметров.</p>
<h3>Открытые вопросы</h3><ol><li>Раздельно менять геометрию дороги, оценку контакта колёс, семейство манёвров и функцию цены, чтобы понять причины потерь при поиске.</li><li>Проверить более сильные обученные и не требующие обученного водителя методы с одинаковыми входами и сопоставимыми бюджетами. Замерить полную задержку в контролируемых условиях.</li><li>Повторить эволюцию кода в независимых сессиях и сравнить с более сильными методами подбора.</li><li>Зафиксировать все методы и правила анализа до единственной оценки на нетронутых тестовых трассах.</li></ol>
<h3>На что опирались</h3><p>Ha и Schmidhuber, {link('World Models')} (2018), показывают, как компактное наблюдение и память используются в CarRacing. Wang и Ba, {link('POPLIN')} (ICLR 2020), используют политику для направления поиска. Pezzato и др., {link('Physics MPC', LINKS['Pezzato et al.'])} (RA-L 2025), оценивают действия физической симуляцией. Schulman и др., {link('PPO')} (2017), дают алгоритм обучения водителя. Chang и др., {link('The Surprising Difficulty of Search in Model-Based RL', LINKS['Chang et al.'])} (ICML 2026), показывают, почему поиск может не улучшить управление. Наш вклад — парное сравнение в выбранном локальном протоколе, а не воспроизведение результатов этих статей.</p>
<h3>Материалы проекта</h3><p>В репозитории: <code>docs/RESULTS_2026-10-31.md</code> — основная таблица и происхождение данных; <code>docs/AGENTIC_LOCAL_2026-12-08.md</code> — протокол эволюции; <code>reports/agentic_local_2026-12-08/results.md</code> — все 20 раундов, исходные результаты и ссылки на фиксированный код. <code>README.md</code> — полный указатель.</p>'''),
]


def export(path):
    pdf = REPORTS / 'course_project' / path.with_suffix('.pdf').name
    with tempfile.TemporaryDirectory(prefix='carracing-chrome-') as profile:
        subprocess.run(['google-chrome', '--headless', '--disable-gpu', '--disable-dev-shm-usage',
                        '--no-pdf-header-footer', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
                        f'--user-data-dir={profile}', f'--print-to-pdf={pdf}', path.as_uri()], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', action='store_true')
    args = parser.parse_args()
    for stem, kind, title, pages in [('CarRacing-Defense-RU', 'deck', 'Вождение в CarRacing — защита проекта', SLIDES),
                                      ('CarRacing-Report-RU', 'report', 'Вождение в CarRacing — отчёт о проекте', REPORT)]:
        path = HERE / f'{stem}.html'
        path.write_text(document(kind, title, pages), encoding='utf-8')
        if args.pdf:
            export(path)


if __name__ == '__main__':
    main()

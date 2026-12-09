"""Add the matched comparison to the edited deck and standalone report."""
import argparse
from pathlib import Path
import re
import subprocess

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Inches

from build_course import Deck
from build_defense import document, num, table
from expanded_report import chapters
from paired20 import HERE, LABELS, load, stat

ROOT = HERE.parent / 'course_project'
DATA = load(HERE/'paired20.json')


def cell(episodes):
    a,b=stat(episodes)
    return f'{num(a)} / {b}'


def slide_rows():
    rows=[(LABELS[k],*(cell(xs[0]) for xs in DATA['ppo'][k])) for k in ('direct','fixed','search7','search21')]
    return rows+[(DATA['other'][k]['label'],cell(DATA['raw'][k]),'—','—') for k in ('parent','grid','mutator')]


def update_deck(original, destination, video, poster):
    d=Deck(); d.p=Presentation(original)
    before=len(d.p.slides)
    assert before == 19
    demo=d.p.slides[13]
    d.start('Общее сравнение', 'Поиск по 21 варианту дал наибольший результат',
            'Одни и те же 20 трасс разработки. В ячейках: средняя награда / число финишей.',
            'Раунд 17 финишировал 9 раз, прямые PPO 0 и 1 — по 8. Но по награде прямые политики выше. Поиск 21 обошёл раунд 17 по обеим метрикам: 905,94 балла и 17 финишей у PPO 0; 882,06 и 14 у PPO 1. Поиск 7: у PPO 0 14 финишей, у PPO 1 столько же, сколько у раунда 17 — 9.',
            'Общие идентификаторы трасс · сохранённые заезды')
    d.matrix(2.44,['Метод','PPO 0 / программа','PPO 1','PPO 2'],slide_rows(),[4.34,2.49,2.49,2.49],height=.39,size=15,focus=7)
    d.strip(5.92,'Раунд 17: больше финишей, чем у прямого PPO 0 и 1, но ниже средняя награда. Поиск 21 превзошёл его по обеим метрикам.',size=18)
    ids=d.p.slides._sldIdLst
    ids.insert(13,ids[-1])
    for i,s in enumerate(d.p.slides,1):
        for shape in s.shapes:
            if shape.has_text_frame and re.fullmatch(r'\s*\d\d\s*/\s*19\s*',shape.text):
                rs=[r for p in shape.text_frame.paragraphs for r in p.runs]
                if rs:
                    rs[0].text=f'{i:02d} / 20'
                    for r in rs[1:]: r.text=''
                break
    d.s=demo
    changes={'Два контроллера на одной трассе':'Три контроллера на одной трассе',
             'Трасса № 15 · исходная программа и программа раунда 17.':'Трасса № 15 · PPO 0, PPO 0 с поиском и программа раунда 17.',
             'Исходный контроллер':'PPO 0 · прямое управление',
             '857,36 балла · без финиша':'861,24 балла · без финиша',
             '909,30 балла · финиш':'909,30 балла · финиш'}
    for shape in demo.shapes:
        if shape.has_text_frame and shape.text in changes and changes[shape.text] != shape.text:
            value=changes[shape.text]
            runs=[r for p in shape.text_frame.paragraphs for r in p.runs]
            if runs:
                runs[0].text=value
                for r in runs[1:]: r.text=''
    movie=next(s for s in demo.shapes if s.shape_type==MSO_SHAPE_TYPE.MEDIA)
    x,y,w=movie.left,movie.top,movie.width
    movie._element.getparent().remove(movie._element)
    timing=demo._element.find('{*}timing')
    if timing is not None: demo._element.remove(timing)
    demo.shapes.add_movie(str(video),x,y,w,int(w*9/16),poster_frame_image=str(poster),mime_type='video/mp4')
    d.text(7.94,6.13,4.62,.46,'PPO 0 + поиск 21: 914,60 · финиш',19,bold=True)
    demo.notes_slide.notes_text_frame.text='Покажите демонстрацию. Сравниваются три контроллера на трассе № 15. PPO 0 не финишировал (861,24). Код раунда 17 финишировал (909,30), как и PPO 0 с поиском (914,60).'
    d.p.save(destination)


def report_rows():
    rows=[]
    for k,label in LABELS.items():
        values=[]
        for streams in DATA['ppo'][k]:
            values.append(cell([e for stream in streams for e in stream]))
        rows.append((label,*values))
    for k in ('parent','grid','mutator','colored','icem','s0_scale025','s0_scale0','s1_scale025','s1_scale0'):
        row=DATA['other'][k]
        rows.append((row['label'],cell(row['results']),'—','—'))
    return rows


def update_report(destination):
    pages=chapters()
    for i,(lab,title,text) in enumerate(pages):
        if title.startswith('11.'):
            a=text.index('<h3>Демонстрация'); b=text.index('<h3>Затраты',a)
            text=text[:a]+('<h3>Демонстрация на трассе № 15</h3>'+table(['Контроллер','Награда','Кадры','Результат'],[
                ('PPO 0 напрямую','861,24','1000','Без финиша'),('Раунд 17','909,30','907','Финиш'),('PPO 0 + поиск 21','914,60','854','Финиш')])+
                '<p><a class="ref" href="CarRacing-Kiln-Comparison-RU.mp4">Смотреть заезды в Kiln</a>.</p>')+text[b:]
        pages[i]=(lab,title,text)
    pages.insert(12,('Общее сравнение','Одна таблица: результаты на тех же 20 трассах',
        '<p>Все строки сопоставлены по идентификаторам трасс. В ячейках — средняя официальная награда и число финишей. Для случайного выбора усреднены три потока на тех же 20 трассах (60 заездов на модель); все финиши равны нулю. В строках независимых программ первая числовая колонка относится к программе, а не к PPO 0.</p>'
        +table(['Метод','PPO 0 / программа','PPO 1','PPO 2'],report_rows())+
        '<p><b>Раунд 17 и прямой PPO.</b> 9 финишей против 8 у каждой из двух сильных моделей, но 855,32 балла против 863,55 и 880,05.</p>'
        '<p><b>Раунд 17 и поиск.</b> Поиск 21 у PPO 0 и 1 даёт 17 и 14 финишей и 905,94 и 882,06 балла. На этой панели оба варианта опередили раунд 17 по двум метрикам.</p>'
        '<p>В таблице 39 сопоставимых условий с локальными наблюдениями. Пиксельные и привилегированные опыты имеют другие входы и не включены.</p>'))
    src=HERE/'CarRacing-Report-RU.html'
    src.write_text(document('report','Вождение в CarRacing — отчёт о проекте',pages),encoding='utf-8')
    subprocess.run(['google-chrome','--headless','--disable-gpu','--no-pdf-header-footer',f'--print-to-pdf={destination}',src.as_uri()],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=Path)
    args=p.parse_args()
    video=args.stage/'CarRacing-Kiln-Comparison-RU.mp4'
    poster=args.stage/'poster.jpg'
    subprocess.run(['ffmpeg','-v','error','-y','-ss','20.4','-i',str(video),'-frames:v','1',str(poster)],check=True)
    update_report(args.stage/'CarRacing-Report-RU.pdf')
    update_deck(ROOT/'CarRacing-Defense-RU.pptx',args.stage/'CarRacing-Defense-RU.pptx',video,poster)

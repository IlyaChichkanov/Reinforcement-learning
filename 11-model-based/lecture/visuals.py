"""Графики и генераторы вложений лекции 11."""
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

blue,green,orange,ink='#4C72B0','#368758','#CB6525','#172D47'

def pair():
    fig,ax=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
    for a in ax:
        a.spines[['top','right']].set_visible(False)
        a.grid(alpha=.18)
        a.set_axisbelow(True)
    return ax

def prediction(truth,forecast,gap):
    a,b=pair()
    a.plot(truth[0],color=green,label='Уравнение')
    a.plot(forecast[0],'--',color=orange,label='Сеть')
    a.set(xlabel='Шаг прогноза',ylabel='Угол, рад',title='Первая последовательность')
    a.legend()
    b.plot(gap.mean(0),color=blue,label='Среднее')
    b.fill_between(range(gap.shape[1]),*np.quantile(gap,[.1,.9],axis=0),color=blue,alpha=.16,label='10–90-й процентили')
    b.set(xlabel='Шаг прогноза',ylabel='Модуль ошибки угла, рад',title='Все 128 последовательностей')
    b.legend()
    plt.show()

def report(results,methods,horizons,errors):
    def values(m,h=25,w=1,key='score'):
        return np.array([r[key] for r in results[m,h,w]])
    a,b=pair()
    a.plot(horizons,errors,'o-',color=orange)
    a.set(xlabel='Горизонт H',ylabel='Средний модуль ошибки суммы наград',title='План исполняется целиком')
    scores=np.array([values(methods[-1],h) for h in horizons])
    b.plot(horizons,scores,color=blue,alpha=.18)
    b.plot(horizons,scores.mean(1),'o-',color=blue,label='Среднее')
    b.set(xlabel='Горизонт H',ylabel='Сумма наград за 200 шагов',title='Новый план на каждом шаге')
    b.legend()
    plt.show()

def compare_methods(results, methods):
    def values(m,h=25,w=1,key='score'):
        return np.array([r[key] for r in results[m,h,w]])
    print('Метод          Масса 1   Масса 2    мс/действие при массе 1')
    for m in methods:
        print(f'{m:13} {values(m).mean():8.1f} {values(m,w=2).mean():9.1f} {values(m,key="ms").mean():12.3f}')
    a,b=pair()
    for ax,w in zip((a,b),(1,2)):
        for i,m in enumerate(methods[1:]):
            y=values(m,w=w)
            ax.scatter(i+np.linspace(-.11,.11,len(y)),y,c=blue,alpha=.48)
            ax.plot([i-.2,i+.2],[y.mean()]*2,c=orange,lw=3)
        ax.set(xticks=range(4),xticklabels=methods[1:],title=f'Масса {w}',ylabel='Сумма наград за 200 шагов')
    a.set_ylim(min(a.get_ylim()[0],b.get_ylim()[0]),10)
    b.set_ylim(a.get_ylim())
    plt.show()

def canvas(w,h):
    im=Image.new('RGB',(w,h),'#F5F8FC')
    d=ImageDraw.Draw(im)
    def label(x,y,msg,color=ink,size=15):
        font=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),size)
        d.text((x,y),msg,font=font,fill=color,anchor='mm')
    return im,d,label

def save(frames,path,ms):
    frames[0].save(path,save_all=True,append_images=frames[1:],loop=0,
                   duration=[ms]*(len(frames)-1)+[1800],optimize=True)

def race(results,methods):
    frames=[]
    for t in range(0,201,4):
        im,d,label=canvas(800,230)
        label(400,19,f'Один старт   /   шаг {t} из 200',size=17)
        for i,m in enumerate(methods):
            x,y=80+i*160,128
            row=results[m,25,1][4]
            a=row['angles'][t]
            label(x,51,m)
            d.ellipse((x-52,y-52,x+52,y+52),outline='#D7DFE8')
            d.line((x,y,x,y-54),fill=green,width=2)
            X,Y=x-51*np.sin(a),y-51*np.cos(a)
            d.line((x,y,X,Y),fill=blue,width=5)
            d.ellipse((X-7,Y-7,X+7,Y+7),fill=orange)
            d.ellipse((x-4,y-4,x+4,y+4),fill=ink)
            if t==200: label(x,208,f"Сумма {row['score']:.0f}")
        frames.append(im)
    save(frames,'race.gif',110)

def search(history):
    frames=[]
    all_y=np.concatenate([a for a,_ in history])
    low,high=all_y.min(),all_y.max()
    for i,(angles,elite) in enumerate(history):
        im,d,label=canvas(680,290)
        label(340,22,f'CEM   /   итерация {i+1} из {len(history)}',size=18)
        label(200,50,'Все прогнозы',blue)
        label(465,50,'Лучшие по сумме наград',orange)
        for tick in np.linspace(low,high,4):
            y=240-(tick-low)*165/(high-low)
            label(30,y,f'{tick:.1f}',size=13)
            d.line((58,y,650,y),fill='#DBE2EC')
        for j in [*range(len(angles)),*elite]:
            points=[(58+592*k/(angles.shape[1]-1),240-(v-low)*165/(high-low)) for k,v in enumerate(angles[j])]
            d.line(points,fill=orange if j in elite else '#91AACA',width=2 if j in elite else 1)
        label(340,269,f'Угол в радианах   /   от шага 0 до шага {angles.shape[1]-1}')
        frames.append(im)
    save(frames,'cem.gif',1100)

def twins(names, traces, filename, kick=False):
    frames=[]
    for t in range(len(traces[0])):
        im,d,label=canvas(560,257)
        label(280,20,('Возмущение после первого шага    ·    ' if kick else '')+f'Шаг {t}',size=16)
        for i,name in enumerate(names):
            x,y=140+280*i,143
            label(x,48,name,size=16)
            d.ellipse((x-72,y-72,x+72,y+72),outline='#c7d6df')
            d.line((x,y,x,y-79),fill=green,width=3)
            a=traces[i][t]
            X,Y=x-69*np.sin(a),y-69*np.cos(a)
            d.line((x,y,X,Y),fill=blue,width=5)
            d.ellipse((X-8,Y-8,X+8,Y+8),fill=orange)
            d.ellipse((x-4,y-4,x+4,y+4),fill=ink)
            err=abs(np.rad2deg(np.arctan2(np.sin(a),np.cos(a))))
            label(x,237,f'До цели {err:.1f}°')
        frames.append(im)
    save(frames,filename,125 if kick else 90)


def paths(angles, scores):
    fig,ax=plt.subplots(figsize=(7,3),layout='constrained')
    for a,s,name,c in zip(angles,scores,['u = 0','u = +2','Смена знака после 10 шагов'],[ink,green,orange]):
        ax.plot(np.rad2deg(a),label=f'{name}   ({s:.1f})',color=c,lw=2)
    ax.set(xlabel='Шаг',ylabel='Угол, °',title='Начальное положение внизу. В скобках — сумма наград')
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    plt.show()


def goals(paths):
    fig,ax=plt.subplots(figsize=(7,3),layout='constrained')
    for x,c,l in zip(paths,[blue,orange],['Цель поиска 0°','Цель поиска 15°']):
        ax.plot(x.mean(0),color=c,label=l,lw=2)
    ax.axhline(15,color=green,ls='--',label='Новая цель')
    ax.set(xlabel='Шаг',ylabel='Средний угол, °',title='Одна сеть динамики, два задания, 10 пар запусков')
    ax.legend(fontsize=9,loc='center right')
    plt.show()

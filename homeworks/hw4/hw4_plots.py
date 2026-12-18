"""Визуализация и оценка. Политика получает только наблюдения."""
from io import BytesIO
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw
from IPython.display import Image as Animation
from hw4_env import RAYS
from hw4_train import evaluate

def scene(act, layout='на пути', seed=900, index=0, animation=False):
    m, frames, env = evaluate(act, layout, seed, index+1, trace=True)
    # Для сравнения методов используйте одинаковые seed и index.
    i = index
    path = [frames[0][0][i]]
    images = []
    def point(p):
        return tuple(np.rint([240+55*p[0], 185-55*p[1]]).astype(int))
    def disk(p, r, color):
        x, y = point(p)
        d = round(r*55)
        draw.ellipse((x-d, y-d, x+d, y+d), fill=color)
    for pos, angle, rays, live, after in frames:
        if not live[i]:
            break
        img = Image.new('RGB', (480, 370), 'white')
        draw = ImageDraw.Draw(img)
        draw.rectangle((20, 20, 460, 350), fill='#f4f7fb', outline='#36445b', width=2)
        for x,y,r in env.circles[i]:
            disk([x,y], r, '#596881')
        disk(env.goal[i], .4, '#38b88e')
        p = pos[i]
        if animation or len(path) == 1:
            for a,d in zip(angle[i]+RAYS, rays[i]):
                draw.line([point(p), point(p+d*np.array([np.cos(a),np.sin(a)]))],
                          fill='#91c7eb', width=1)
        path.append(after[i])
        draw.line([point(x) for x in path], fill='#2259bf', width=3)
        disk(path[0], .08, '#2259bf')
        disk(after[i], .09, '#e76c32')
        images.append(img)
    if not animation:
        return images[-1], int(m[i,0]), int(m[i,1])
    buf = BytesIO()
    images[0].save(buf, format='GIF', save_all=True, append_images=images[1:],
                   duration=110, loop=0)
    return Animation(data=buf.getvalue(), format='gif')

def paths(methods, layout='на пути', seed=900):
    fig, axes = plt.subplots(1,len(methods), figsize=(3.5*len(methods),3.1), squeeze=False)
    fig.suptitle(layout.capitalize())
    for ax, (name, act) in zip(axes[0], methods.items()):
        image, ok, crash = scene(act, layout, seed)
        ax.imshow(image)
        ax.axis('off')
        ax.set_title(name+' · '+('цель' if ok else 'удар' if crash else 'лимит'))
    fig.tight_layout()
    plt.show()

def curves(groups):
    fig, ax = plt.subplots(figsize=(7,3))
    for j,(name,runs) in enumerate(groups.items()):
        h = np.array([run[1] for run in runs])
        x = h[0,:,0]
        ax.plot(x, h[:,:,1].T*100, alpha=.22, color=f'C{j}')
        ax.plot(x, np.median(h[:,:,1],axis=0)*100, 'o-', color=f'C{j}', label=name)
    ax.set(xlabel='Переходы', ylabel='Доставки, %', ylim=(-3,103))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    plt.show()

def summary(m):
    wins = m[:,0] > 0
    steps, length = m[wins,2:4].mean(0) if wins.any() else (np.nan, np.nan)
    return np.r_[100*m[:,:2].mean(0), steps, length, m[:,4].mean()]

def table(groups, layouts):
    """Каждая строка массива соответствует одному запуску на 100 заказах."""
    print('Карта       Метод      Доставки,%   Удары,%   Просрочки,%   Цена/100     Δu')
    data = {}
    for layout in layouts:
        for name, runs in groups.items():
            rows = []
            for run in runs:
                m = evaluate(run[0], layout, 900, 100)
                ok, crash = m[:, :2].sum(0)
                late = 100 - ok - crash
                rows.append([ok, crash, late, 10*crash + late, m[:, 4].mean()])
            data[layout, name] = np.array(rows)
            ok, crash, late, cost, delta = np.mean(rows, axis=0)
            print(f'{layout:11} {name:10} {ok:10.1f} {crash:9.1f} {late:13.1f} {cost:10.1f} {delta:6.2f}')
    return data


def diagram():
    """Вид сверху. Курс совпадает с осью x, цель слева по ходу движения."""
    from matplotlib.patches import Arc, Circle
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.set_aspect('equal')
    ax.axis('off')
    for a in RAYS:
        ax.plot([0, 1.65*np.cos(a)], [0, 1.65*np.sin(a)], color='#89c6d9')
    ax.add_patch(Circle((0, 0), .22, color='#264a78', zorder=3))
    ax.annotate('', (3, 0), (0, 0), arrowprops=dict(arrowstyle='->', color='#264a78', lw=2))
    ax.text(2.1, -.28, 'Курс')
    ax.plot([0, 2.5], [0, 1.75], '--', color='#16755b')
    ax.scatter(2.5, 1.75, s=150, color='#16755b')
    ax.text(2.75, 1.7, 'Цель')
    ax.add_patch(Arc((0, 0), 2, 2, theta1=0, theta2=35, color='#cb581e', lw=2))
    ax.text(1.05, .24, 'θ > 0', color='#aa4314')
    ax.annotate('Лучи лидара', (-1.17, 1.17), (-3.4, 1.65), arrowprops=dict(arrowstyle='->'))
    ax.set(xlim=(-3.5, 3.6), ylim=(-1.8, 2))
    plt.show()

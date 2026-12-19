# Reinforcement Learning

Курс по обучению с подкреплением для бакалавров 4 курса. Полная программа — в [Syllabus.md](Syllabus.md).

### Материалы занятий

<table>
<thead>
<tr>
<th>#</th>
<th>Дата</th>
<th>Тема</th>
<th>Материалы</th>
</tr>
</thead>
<tbody>
<tr>
<td>1</td>
<td>01.09</td>
<td>Знакомство с Reinforcement Learning</td>
<td><a href="01-intro/lecture/lecture.ipynb">лекция</a> · <a href="01-intro/seminar/seminar.ipynb">семинар</a> · <a href="01-intro/seminar/dl_basics.ipynb">dl-минимум</a> · <a href="01-intro/seminar/pytorch_intro.ipynb">pytorch-разминка</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>2</td>
<td>08.09</td>
<td>Ценность действия и уравнение Беллмана. Своя среда как MDP</td>
<td><a href="02-environments/lecture/lecture.ipynb">лекция</a> · <a href="02-environments/seminar/seminar.ipynb">семинар</a> · <a href="homeworks/hw1/homework.ipynb">дз блока 1</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>3</td>
<td>15.09</td>
<td>Основные алгоритмы RL: value based</td>
<td><a href="03-value-based/lecture/lecture.ipynb">лекция</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>4</td>
<td>20.10</td>
<td>Основные алгоритмы RL: SARSA, on-policy и off-policy</td>
<td><a href="04-sarsa/lecture/lecture.ipynb">лекция</a> · <a href="04-sarsa/seminar/seminar.ipynb">семинар</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/lecture04.html">страница с вопросами и песочницей</a> · <a href="homeworks/hw2/homework.ipynb">дз блока 2</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>5</td>
<td>31.10</td>
<td>Основные алгоритмы RL: policy based — градиент стратегии и REINFORCE</td>
<td><a href="05-policy-gradient/lecture/lecture.ipynb">лекция</a> · <a href="05-policy-gradient/seminar/seminar.ipynb">семинар</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/lecture05.html">страница с вопросами и песочницей</a> · <a href="homeworks/hw3/homework.ipynb">дз блока 3</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>6</td>
<td>29.09</td>
<td>Введение в Deep RL: нейросеть вместо таблицы — Q-сеть и буфер опыта</td>
<td><a href="06-dqn/lecture/lecture.ipynb">лекция</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/lecture06.html">страница с вопросами</a></td>
</tr>
<tr>
<td>7</td>
<td>06.10</td>
<td>DQN: смертельная триада, целевая сеть, Double DQN</td>
<td><a href="07-dqn-stability/lecture/lecture.ipynb">лекция</a></td>
</tr>
<tr>
<td>8</td>
<td>13.10</td>
<td>Актор и критик: REINFORCE с критиком и actor-critic на лунном модуле</td>
<td><a href="08-actor-critic/lecture/lecture.ipynb">лекция</a> · <a href="09-ppo/seminar/seminar.ipynb">семинар (общий с PPO)</a> · <a href="cheatsheets/policy-gradient.md">шпаргалка по градиенту стратегии</a></td>
</tr>
<tr>
<td>9</td>
<td>20.10</td>
<td>Actor-Critic</td>
<td></td>
</tr>
<tr>
<td>10</td>
<td>27.10</td>
<td>A2C (актор-критик на нескольких копиях среды) и PPO: учимся на одном куске несколько раз</td>
<td><a href="09-ppo/lecture/lecture.ipynb">лекция</a> · <a href="09-ppo/seminar/seminar.ipynb">семинар: актор-критик и PPO руками</a> · <a href="cheatsheets/policy-gradient.md">шпаргалка по градиенту стратегии</a></td>
</tr>
<tr>
<td>11</td>
<td>03.11</td>
<td>DDPG и TD3: две сети для управления маятником</td>
<td><a href="10-td3/lecture/lecture.ipynb">лекция</a></td>
</tr>
<tr>
<td>12</td>
<td>10.11</td>
<td>Модель среды и планирование. Итоги курса</td>
<td><a href="11-model-based/lecture/lecture.ipynb">лекция 11</a> · <a href="https://ilyachichkanov.github.io/Reinforcement-learning/">квиз</a></td>
</tr>
<tr>
<td>13</td>
<td>17.11</td>
<td>Model-based RL, часть 2</td>
<td></td>
</tr>
<tr>
<td>14</td>
<td>24.11</td>
<td>Иерархическое обучение с подкреплением</td>
<td></td>
</tr>
<tr>
<td>15</td>
<td>01.12</td>
<td>Выбор темы и организация проектной работы</td>
<td></td>
</tr>
<tr>
<td>16</td>
<td>08.12</td>
<td>Многоагентное обучение и кооперация агентов</td>
<td></td>
</tr>
<tr>
<td>17</td>
<td>15.12</td>
<td>Трансформеры в RL: decision transformers и action transformers. Защита проектов</td>
<td></td>
</tr>
</tbody>
</table>

### Структура репозитория

Каждая неделя — отдельная папка `NN-topic-name/` с двумя частями:

* `lecture/` — конспект лекции в виде ноутбука (теория, вывод формул, иногда мини-демо)
* `seminar/` — ноутбук для занятия: разбор кода и эксперименты вживую

Домашние задания лежат отдельно, в [`homeworks/`](homeworks/): одно задание на блок (в блоке 3 — по одной лекции 5).

### Домашние задания

Домашка выдаётся **раз в две недели** и охватывает обе лекции блока: [`homeworks/hw1/homework.ipynb`](homeworks/hw1/homework.ipynb) — по лекциям 1–2 (Cross-Entropy, оценка политики, своя среда, уравнения Беллмана). [`homeworks/hw2/homework.ipynb`](homeworks/hw2/homework.ipynb) — по лекциям 3–4 (Q-learning и SARSA на озере, такси по чужому логу, Expected SARSA, горная машина на сетке). [`homeworks/hw3/homework.ipynb`](homeworks/hw3/homework.ipynb) — по лекции 5 (точная лучшая стратегия в коридоре с неразличимыми клетками и REINFORCE, который к ней приходит; стратегия-нейросеть на Acrobot с вычитанием среднего и без). Часть проверок оформлена как `assert`, чтобы можно было проверить себя локально. Как сдавать — в [`homeworks/README.md`](homeworks/README.md).

Задачи семинаров — репетиция домашки: те же функции на знакомой среде. Решения семинаров лежат в [`solutions/`](solutions/).

### Квизы

После каждой лекции — квиз на двенадцать вопросов: [страница квизов](https://ilyachichkanov.github.io/Reinforcement-learning/) (адрес заработает, когда в настройках репозитория включены GitHub Pages из папки `/docs` — см. [`classroom/SETUP.md`](classroom/SETUP.md)). В тренировочном режиме разбор появляется сразу, в зачётном страница выдаёт код результата, который сдаётся вместе с домашним заданием. Вопросы лежат в [`quizzes/`](quizzes/), как сдавать — в [`homeworks/SUBMIT.md`](homeworks/SUBMIT.md).

### Если вы не работали с нейросетями

Нейросети появляются в курсе на неделе 5. Чтобы подойти к ней подготовленным, есть два ноутбука для самостоятельной работы, по 2–3 часа каждый:

* [`01-intro/seminar/dl_basics.ipynb`](01-intro/seminar/dl_basics.ipynb) — нейросети с нуля: модель с параметрами, функция потерь, градиентный спуск, backprop, первая сеть на PyTorch, классификация с кросс-энтропией. Внутри — дорожная карта на четыре недели с внешними ресурсами и упражнения с проверками для самопроверки.
* [`01-intro/seminar/pytorch_intro.ipynb`](01-intro/seminar/pytorch_intro.ipynb) — механика PyTorch, которая нужна именно в RL: `gather`, `detach`, распределения, behavior cloning на CartPole.

### Окружение

Рекомендуемый способ — через [uv](https://docs.astral.sh/uv/):

```bash
cd RL
uv sync
uv run python -m ipykernel install --user --name rl-course --display-name "RL course"
```

Без uv — обычный venv:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Основной стек: [Gymnasium](https://gymnasium.farama.org/) для сред, [PyTorch](https://pytorch.org/) для нейросетевых методов.

**Google Colab.** Любой ноутбук можно открыть без установки: кнопка «Open in Colab» стоит в первой ячейке, а первая ячейка с кодом сама ставит недостающие пакеты. Ссылка для любого файла — `https://colab.research.google.com/github/IlyaChichkanov/Reinforcement-learning/blob/main/<путь к ноутбуку>`.

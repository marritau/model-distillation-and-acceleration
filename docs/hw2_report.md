# ДЗ 2. Listwise-дистилляция SASRec для ускоренного CPU-инференса

## 1. Краткое резюме

В работе реализована offline knowledge distillation для последовательной
рекомендательной модели SASRec. Teacher из ДЗ 1 имеет hidden dimension 128 и
четыре Transformer-блока. Student уменьшен до hidden dimension 64 и двух
блоков. Teacher и student ранжируют один и тот же набор из 33 кандидатов, после
чего student минимизирует KL-дивергенцию относительно полного распределения
teacher по этому набору.

Для оценки устойчивости plain и KD students обучены на seeds 42, 43 и 44. При
одинаковой архитектуре и training budget listwise KD повысила средний
`NDCG@10` с `0,5554 ± 0,0035` до `0,5871 ± 0,0048`. Компактная модель содержит
на 63,6% меньше параметров, а единый CPU benchmark показал ускорение median в
3,70 раза и p95 в 3,57 раза относительно teacher.

Прикладная задача остаётся неизменной: ранжировать 100-1000 отобранных видео для
конкретного пользователя в online-сервисе коротких видео. Student должна
заменить teacher именно в CPU ranking stage, поэтому успешность определяется не
одной академической метрикой, а совместно NDCG/Recall/MRR, latency, throughput,
размером checkpoint и рабочей памятью процесса.

## 2. Исходная модель и bottleneck’и

Исправленный teacher обучен после устранения temporal leakage в negative
sampling. Validation и test interactions не участвуют в выборе training
negatives. Итоговый teacher используется без повторного обучения во всех KD
прогонах.

| Характеристика teacher | Значение |
|---|---:|
| Hidden dimension | 128 |
| Transformer blocks | 4 |
| Attention heads | 4 |
| Maximum sequence length | 100 |
| Параметры | 2 179 456 |
| FP32-веса | 8,31 МиБ |
| Test NDCG@10 | 0,6058 |
| Test Recall@10 | 0,9181 |
| Test MRR@10 | 0,5079 |

Профилирование ДЗ 1 показало, что основная стоимость находится в multi-head
attention, softmax, linear projections и FFN. Item embeddings содержат 63%
параметров. Уменьшение hidden dimension сокращает embedding-таблицу и ширину
матричных операций, а уменьшение числа блоков напрямую сокращает attention и
FFN cost.

## 3. Почему выбрана knowledge distillation

Уменьшение архитектуры даёт прямое ускорение, но снижает ranking quality.
Offline KD использует крупный teacher только во время обучения, поэтому
production inference graph остаётся компактным.

В лекции 2 soft targets рассматриваются как более информативный сигнал, чем
одна жёсткая метка. В рекомендательной задаче это реализовано как распределение
scores по общему candidate set: teacher передаёт не только правильный объект,
но и относительное предпочтение между несколькими отрицательными кандидатами.

## 4. Данные и защита от leakage

Используется тот же `big_matrix` KuaiRec 2.0:

- 12 530 806 взаимодействий;
- 7 176 пользователей;
- 10 728 видео;
- leave-two-out: предпоследний item для validation, последний для test.

Training negatives:

- строятся только относительно доступного training prefix;
- меняются на каждой эпохе;
- воспроизводятся комбинацией seed, epoch и user index;
- не используют validation/test items для принятия обучающих решений.

Evaluation negatives:

- фиксированы общим evaluation seed 12026 для всех training seeds и моделей;
- исключают все известные positive items пользователя, чтобы не создавать
  false negatives;
- одинаковы для teacher, plain student и KD student;
- не передаются в историю модели.

Validation после каждой эпохи выполняется на всех 7 176 пользователях. Test
оценивается один раз после выбора лучшего checkpoint по validation NDCG@10.

## 5. Архитектура student

| Параметр | Teacher | Student |
|---|---:|---:|
| Hidden dimension | 128 | 64 |
| Transformer blocks | 4 | 2 |
| Attention heads | 4 | 2 |
| FFN dimension | 512 | 256 |
| Maximum sequence length | 100 | 100 |
| Dropout | 0,2 | 0,2 |
| Параметры | 2 179 456 | 793 152 |
| FP32-веса | 8,31 МиБ | 3,03 МиБ |

Sequence length сохранена, чтобы не смешивать эффект KD с отдельной
оптимизацией истории, запланированной для проекта.

## 6. Алгоритм listwise KD

### 6.1 Task loss

Для всех непустых позиций student обучается предсказывать следующий item:

```text
L_task = BCE(student_positive, 1) + BCE(student_negative, 0)
```

### 6.2 Candidate distribution

Для конечного состояния каждой training sequence формируется общий набор:

```text
1 positive next item + 32 unique negatives
```

Отрицательные объекты отсутствуют в training prefix. Teacher и student получают
одинаковые candidate IDs. Их score distributions:

```text
p_teacher = softmax(teacher_scores / T)
p_student = softmax(student_scores / T)
```

Distillation loss:

```text
L_KD = T² · KL(p_teacher || p_student)
L_total = 0.8 · L_task + 0.2 · L_KD
```

Множитель `T²` сохраняет масштаб градиента при temperature scaling. Teacher
работает в `eval` и `inference_mode`; его веса заморожены и не входят в autograd
graph. Student representations кодируются один раз и переиспользуются в task и
KD branches.

### 6.3 Гиперпараметры

| Параметр | Значение |
|---|---:|
| Epochs | 5 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0,001 |
| Weight decay | 0 |
| Temperature | 2,0 |
| Task weight | 0,8 |
| KD weight | 0,2 |
| KD candidate count | 33 |
| Seeds | 42, 43, 44 |
| Test evaluation seed | 12026 |

## 7. Реализация

Основные компоненты:

- `src/training/distillation.py` — listwise KL и combined loss;
- `scripts/train_student.py` — общий pipeline plain/KD;
- `src/data/sequences.py` — epoch-aware negative sampling;
- `configs/hw2_student_plain.json` и `configs/hw2_student_kd.json`;
- тесты temporal split, смены negatives по эпохам, KD loss и градиентов.

Plain и KD используют один training script. Единственное содержательное отличие
— frozen teacher forward и listwise KL branch.

## 8. Дизайн эксперимента

Сравниваются:

1. исправленный teacher seed 42;
2. plain students seeds 42, 43, 44;
3. KD students seeds 42, 43, 44.

Plain и KD students имеют одинаковые:

- архитектуру;
- temporal split и evaluation pools;
- число эпох;
- optimizer и learning rate;
- seed для каждой парной конфигурации;
- правила task negative sampling.

Среднее и sample standard deviation считаются по трём независимым seeds.

## 9. Метрики

Качество:

- `NDCG@10` — основная метрика позиции цели;
- `Recall@10` — попадание цели в top-10;
- `MRR@10` — чувствительность к первым позициям.

Производительность:

- параметры и размер checkpoint;
- median и p95 model latency;
- requests/s;
- peak process working set;
- продолжительность training pipeline.

## 10. Результаты качества

### 10.1 Отдельные seeds

| Модель | Seed | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Plain | 42 | 0,5592 | 0,8935 | 0,4550 |
| Plain | 43 | 0,5524 | 0,8880 | 0,4482 |
| Plain | 44 | 0,5545 | 0,8889 | 0,4503 |
| KD | 42 | 0,5877 | 0,9087 | 0,4872 |
| KD | 43 | 0,5915 | 0,9073 | 0,4928 |
| KD | 44 | 0,5820 | 0,9044 | 0,4814 |

### 10.2 Среднее и разброс

| Модель | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| Teacher | 0,6058 | 0,9181 | 0,5079 |
| Plain student | 0,5554 ± 0,0035 | 0,8901 ± 0,0030 | 0,4512 ± 0,0035 |
| KD student | **0,5871 ± 0,0048** | **0,9068 ± 0,0022** | **0,4871 ± 0,0057** |

Средний выигрыш KD составляет `+0,0317 NDCG@10`. Listwise-дистилляция
восстановила около 62,9% NDCG-разрыва между plain student и teacher. Улучшение
наблюдается на каждом из трёх seeds и существенно превышает межseedовый разброс
plain student.

NDCG и MRR растут одновременно (`+0,0317` и `+0,0360` к plain student), поэтому
эффект не сводится к редким попаданиям цели на десятое место: правильный ролик в
среднем поднимается выше. Recall увеличивается на `+0,0167`, то есть KD также
возвращает часть целей в top-10. На всех трёх seeds KD лучше парного plain run;
минимальный межметодный разрыв по NDCG равен 0,0275 и заметно больше sample std
обеих групп. При трёх seeds это ещё не формальный significance test, но эффект
устойчив и практически значим относительно разрыва с teacher.

## 11. Единый CPU benchmark

Все три модели измерены заново одним протоколом:

- Intel Core i7-13700H;
- один intra-op и один inter-op поток;
- batch size 1;
- sequence length 100;
- 1000 кандидатов;
- 100 warm-up вызовов;
- 500 timed calls;
- отдельный свежий процесс на модель.

| Модель | Median, мс | p95, мс | Запросов/с | Peak process, МиБ | Checkpoint, МиБ |
|---|---:|---:|---:|---:|---:|
| Teacher | 3,266 | 3,519 | 304 | 280,25 | 8,33 |
| Plain seed 42 | 0,883 | 0,952 | 1 125 | 266,90 | 3,03 |
| KD seed 42 | 0,883 | 0,985 | 1 119 | 266,80 | 3,03 |

KD student относительно teacher:

- median speedup: 3,70 раза;
- p95 speedup: 3,57 раза;
- параметры и теоретический размер весов меньше на 63,6%;
- peak process working set меньше примерно на 13,4 МиБ.

Plain и KD latency практически совпадают, как и ожидается: KD изменяет обучение
и веса, но не inference graph.

## 12. Инженерная интерпретация

Основное ускорение даёт компактная архитектура. Listwise KD возвращает большую
часть потерянного качества без изменения inference cost. Поэтому KD student
предпочтительнее plain student для production, если teacher forward допустим в
offline training pipeline.

KD не полностью достигает teacher: средний разрыв остаётся около 0,016 NDCG.
Увеличение candidate set, feature distillation или более длительное обучение
могут его уменьшить, но увеличат вычислительную стоимость. Для текущего задания
33 кандидата дают достаточный и воспроизводимый эффект без чрезмерного усложнения.

## 13. Ограничения

- Используется sampled evaluation, а не полный каталог.
- Выполнено три seed, чего достаточно для оценки базовой вариативности, но не
  для строгого статистического теста на большой выборке запусков.
- Teacher обучен пять эпох и не является гарантированно глобальным optimum.
- Candidate distributions содержат 33, а не все 10 728 items.
- CPU-результаты относятся к одной платформе и PyTorch 2.3.0.
- Peak working set включает Python и PyTorch runtime.

## 14. Вывод

Listwise knowledge distillation реализована как передача полного распределения
teacher по общему набору кандидатов. В отличие от первоначальной pairwise
постановки, метод показал устойчивый эффект на трёх seeds: средний NDCG вырос на
0,0317, а около 63% разрыва с teacher были восстановлены.

Компактный student уменьшает модель на 63,6% и ускоряет CPU-инференс примерно в
3,6–3,7 раза. Полученный результат подтверждает целесообразность KD для данного
production-сценария. Следующий этап — проверить сокращение истории и INT8 уже
для выбранного KD student.

## 15. Источники

1. Лекция 1 курса: profiling, latency, throughput и аппаратные ограничения.
2. Лекция 2 курса: soft targets, temperature scaling и offline KD.
3. Лекция 3 курса: precision и dynamic quantization.
4. Hinton G., Vinyals O., Dean J. *Distilling the Knowledge in a Neural
   Network*. 2015. <https://arxiv.org/abs/1503.02531>
5. Kang W.-C., McAuley J. *Self-Attentive Sequential Recommendation*. ICDM,
   2018. <https://arxiv.org/abs/1808.09781>
6. Gao C. et al. *KuaiRec: A Fully-observed Dataset and Insights for Evaluating
   Recommender Systems*. CIKM, 2022.
   <https://jiawei-chen.github.io/paper/kuairec.pdf>
7. Примеры курса: <https://github.com/asmaslov/damcourse_ai>

# ДЗ 2. Дистилляция SASRec для ускоренного CPU-инференса

## 1. Краткое резюме

Во второй работе реализована offline knowledge distillation для
последовательной рекомендательной модели SASRec. В качестве teacher без
повторного обучения используется FP32 baseline из ДЗ 1: hidden dimension 128,
четыре Transformer-блока и четыре attention heads. Student уменьшен до hidden
dimension 64, двух блоков и двух heads.

Для контролируемого сравнения обучены две модели с одинаковой student-
архитектурой, seed, данными и бюджетом из пяти эпох:

1. plain student только с исходным ranking loss;
2. KD student с ranking loss и KL-дивергенцией между pairwise teacher/student
   distributions.

Дистиллированный student содержит 793 152 параметра против 2 179 456 у teacher
и ускоряет канонический CPU-инференс с 4,88 до 1,00 мс по медиане. При этом KD
улучшила student `NDCG@10` с 0,5543 до 0,5566 и `MRR@10` с 0,4493 до 0,4525.
Эффект дистилляции положительный, но умеренный: она восстановила около 4,8%
потери NDCG между plain student и teacher.

## 2. Исходная модель и обнаруженные bottleneck’и

Повторное обучение и повторное профилирование teacher не выполнялись. В работе
использованы checkpoint и результаты, зафиксированные в ДЗ 1.

| Характеристика teacher | Значение |
|---|---:|
| Hidden dimension | 128 |
| Transformer blocks | 4 |
| Attention heads | 4 |
| Максимальная история | 100 |
| Параметры | 2 179 456 |
| Теоретический размер FP32 | 8,31 МиБ |
| Test NDCG@10 | 0,6034 |
| Test Recall@10 | 0,9222 |
| Test MRR@10 | 0,5031 |

Профилирование ДЗ 1 показало два главных вычислительных источника:

- multi-head attention вместе с дочерними операциями занимал около 40,5%
  накопленного CPU time;
- `addmm`, `mm` и `bmm`, связанные с проекциями, FFN и scoring, были крупнейшей
  группой матричных операций.

Item embeddings содержали 63% параметров. Следовательно, уменьшение hidden
dimension одновременно сокращает embedding-таблицу и ширину всех матричных
операций, а уменьшение числа блоков напрямую сокращает attention и FFN cost.

## 3. Почему выбрана knowledge distillation

Простое уменьшение архитектуры гарантированно ускоряет модель, но может потерять
часть ranking quality. Offline knowledge distillation позволяет использовать
более крупный teacher только во время обучения, сохраняя дешёвый student во
время production-инференса.

В лекции 2 отмечается, что soft targets содержат больше информации, чем жёсткая
правильная метка: они передают относительную уверенность teacher. Для
рекомендательной задачи это особенно важно, поскольку несколько кандидатов
могут быть правдоподобны, хотя в temporal split наблюдается только один следующий
объект.

Выбранный метод затрагивает обучение, но не inference graph student. Поэтому:

- размер и latency plain/KD students должны быть практически одинаковы;
- возможный выигрыш KD выражается в качестве при фиксированной компактной
  архитектуре;
- дополнительная цена — teacher forward pass во время обучения.

## 4. Данные и единый протокол

Используется тот же обработанный `big_matrix` KuaiRec 2.0, что и в ДЗ 1:

- 12 530 806 взаимодействий;
- 7 176 пользователей;
- 10 728 видео;
- temporal leave-two-out split;
- предпоследний объект для validation;
- последний объект для test.

Quality evaluation также не менялась: одна положительная цель и 100
детерминированно выбранных отрицательных объектов, `NDCG@10`, `Recall@10` и
`MRR@10`. Это исключает улучшение результата за счёт изменения данных или
candidate protocol.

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
| Теоретический FP32-размер | 8,31 МиБ | 3,03 МиБ |

Число параметров уменьшилось на 63,6%. Sequence length пока сохранена, чтобы в
ДЗ 2 измерять эффект архитектуры и KD, не смешивая его с усечением истории.

## 6. Алгоритм дистилляции

### 6.1 Обучающие пары

Для каждой позиции последовательности формируются:

- следующий наблюдаемый item как positive;
- один item, отсутствующий в истории пользователя, как negative.

Teacher и student получают одинаковые последовательности и одинаковые
positive/negative IDs. Teacher находится в `eval` и `inference_mode`; его веса
заморожены.

### 6.2 Task loss

Как и в baseline, task loss является суммой binary cross-entropy для positive и
negative logits:

```text
L_task = BCE(student_positive, 1) + BCE(student_negative, 0)
```

Padding-позиции исключаются маской.

### 6.3 Distillation loss

Для каждой непустой позиции positive и negative logits объединяются в
двухэлементный вектор. После temperature scaling строятся распределения
предпочтения:

```text
p_teacher = softmax([teacher_negative, teacher_positive] / T)
p_student = softmax([student_negative, student_positive] / T)

L_KD = T^2 * KL(p_teacher || p_student)
```

Множитель `T^2` компенсирует изменение масштаба градиента при temperature
scaling. Итоговый loss:

```text
L_total = 0.8 * L_task + 0.2 * L_KD
```

Такая постановка передаёт не только знак positive/negative, но и относительный
зазор уверенности teacher.

### 6.4 Гиперпараметры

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
| Seed | 42 |

Pilot с весами `0,6/0,4` достиг validation `NDCG@10 = 0,5761`. Более осторожная
конфигурация `0,8/0,2` достигла `0,5838` и была выбрана до просмотра финального
test-результата. Дополнительный grid search не проводился.

## 7. Реализация

Основные компоненты:

- `src/training/distillation.py` — pairwise KL и combined loss;
- `scripts/train_student.py` — единый training pipeline для plain/KD student;
- `configs/hw2_student_plain.json` — контрольная конфигурация;
- `configs/hw2_student_kd.json` — финальная KD-конфигурация;
- `tests/test_distillation.py` — проверка нулевого KL для одинаковых logits и
  прохождения градиента только через student.

Один скрипт используется для обоих вариантов, поэтому различие между ними
ограничено включением teacher forward и KD loss. Это уменьшает риск скрытого
расхождения протоколов.

## 8. Дизайн эксперимента

Сравниваются три точки:

1. фиксированный teacher из ДЗ 1;
2. plain student;
3. KD student.

Plain и KD students имеют одинаковые:

- initialization seed;
- порядок и negative sampling обучающих примеров;
- архитектуру;
- optimizer и learning rate;
- число эпох;
- validation/test protocol.

Teacher не переобучался. Это позволяет повторно использовать baseline ДЗ 1 и не
подменять эффект дистилляции более длительным обучением teacher.

## 9. Метрики

### 9.1 Качество

- `NDCG@10`: основная метрика, чувствительная к позиции цели;
- `Recall@10`: попадание цели в top-10;
- `MRR@10`: чувствительность к самым верхним позициям.

### 9.2 Производительность

- число параметров;
- теоретический размер FP32-весов и размер checkpoint;
- median и p95 model latency;
- throughput requests/s;
- process working set;
- продолжительность обучения.

Latency измеряется локально на том же Intel Core i7-13700H, одним потоком, после
100 warm-up вызовов. Для каждой student-конфигурации выполнено 500 timed calls.
Основная точка: batch 1, история 100, 1000 кандидатов.

## 10. Результаты качества

| Модель | Параметры | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Teacher FP32 | 2 179 456 | 0,6034 | 0,9222 | 0,5031 |
| Student plain FP32 | 793 152 | 0,5543 | 0,8909 | 0,4493 |
| Student KD FP32 | 793 152 | **0,5566** | **0,8910** | **0,4525** |

По сравнению с plain student дистилляция дала:

- `+0,00238` NDCG@10;
- `+0,00014` Recall@10;
- `+0,00319` MRR@10.

KD восстановила приблизительно 4,8% NDCG-разрыва между plain student и teacher.
Улучшение небольшое: текущая pairwise-дистилляция передаёт информацию только по
одной positive/negative паре на позицию и не использует полное распределение по
candidate set.

## 11. Результаты скорости и памяти

Основная точка CPU benchmark (`L=100`, batch 1, 1000 кандидатов):

| Модель | Median, мс | p95, мс | Запросов/с | Размер весов, МиБ |
|---|---:|---:|---:|---:|
| Teacher FP32 | 4,875 | 5,491 | 201 | 8,31 |
| Student plain FP32 | 1,011 | 1,117 | 991 | 3,03 |
| Student KD FP32 | 1,004 | 1,141 | 992 | 3,03 |

Относительно teacher KD student обеспечивает:

- ускорение median latency примерно в 4,86 раза;
- ускорение p95 примерно в 4,81 раза;
- уменьшение числа параметров и размера весов на 63,6%.

Разница latency между plain и KD student находится в пределах вариативности
измерений, что ожидаемо: дистилляция меняет веса, но не inference graph.

Peak process working set уменьшился с приблизительно 281,5 МиБ у teacher до
269,1 МиБ у KD student. Снижение всего процесса значительно меньше снижения
весов, поскольку Python runtime, PyTorch libraries и аллокаторы являются почти
постоянной частью памяти.

## 12. Стоимость обучения

| Модель | Время обучения и оценки, с |
|---|---:|
| Student plain | 73,8 |
| Student KD | 108,7 |

KD увеличила время примерно на 47%, поскольку каждый batch требует frozen
teacher forward. GPU для эксперимента не потребовался: полное локальное обучение
обеих финальных конфигураций заняло меньше четырёх минут суммарно. Для более
крупного каталога или listwise distillation GPU стал бы оправдан.

## 13. Инженерная интерпретация

### 13.1 Что дало основное ускорение

Почти всё ускорение получено архитектурным уменьшением student, а не самой
дистилляцией. KD нужна для частичного восстановления качества при уже выбранной
компактной архитектуре.

### 13.2 Оправдана ли дистилляция

В текущей конфигурации — условно оправдана:

- production inference не усложняется;
- student получает небольшой, но положительный прирост NDCG и MRR;
- дополнительная стоимость существует только во время обучения;
- эффект заметно меньше разрыва с teacher.

Если teacher обновляется редко, дополнительные 35 секунд локального обучения не
являются существенной ценой. Если training pipeline должен быть максимально
простым, plain student остаётся разумной альтернативой, поскольку KD вернула
менее 5% потерянного NDCG.

### 13.3 Где метод применим

Метод подходит, когда:

- teacher устойчиво лучше student;
- inference должен оставаться компактным;
- доступен offline teacher forward;
- небольшой прирост ranking quality имеет продуктовую ценность.

Метод менее полезен, когда teacher слаб, student уже достигает того же качества
или стоимость teacher inference во время частого переобучения критична.

## 14. Ограничения

- Выполнен один финальный seed; deterministic pipeline снижает вариативность, но
  не заменяет multi-seed confidence interval.
- Используется sampled evaluation с 100 negatives.
- Pairwise KD видит только два teacher logits на позицию.
- Teacher из ДЗ 1 обучался пять эпох на CPU и не является максимально сильной
  моделью.
- Working set относится ко всему процессу, а не только к tensors.
- Результаты CPU latency относятся к одной аппаратной и программной платформе.

## 15. Вывод

Knowledge distillation корректно реализована и проверена в контролируемом
эксперименте. Компактный SASRec student уменьшил модель на 63,6% и ускорил
CPU-инференс приблизительно в 4,8 раза. Дистилляция дала положительный, но
умеренный прирост качества при неизменных размере и latency.

Для production текущий KD student предпочтительнее plain student, если
дополнительная стоимость offline-обучения приемлема. Для следующего этапа
наиболее обоснованно проверить сокращение истории и INT8-квантование уже
выбранного KD student. Расширять KD до listwise candidate distribution следует
только как отдельный эксперимент, поскольку это увеличит training cost и
сложность pipeline.

## 16. Источники

1. Лекция 1 курса: profiling, latency, throughput и аппаратные ограничения.
2. Лекция 2 курса: teacher–student, soft targets, temperature scaling и offline
   knowledge distillation.
3. Лекция 3 курса: precision, dynamic quantization и компромиссы качества.
4. Hinton G., Vinyals O., Dean J. *Distilling the Knowledge in a Neural
   Network*. 2015. <https://arxiv.org/abs/1503.02531>
5. Kang W.-C., McAuley J. *Self-Attentive Sequential Recommendation*. ICDM,
   2018. <https://arxiv.org/abs/1808.09781>
6. Gao C. et al. *KuaiRec: A Fully-observed Dataset and Insights for Evaluating
   Recommender Systems*. CIKM, 2022.
   <https://jiawei-chen.github.io/paper/kuairec.pdf>
7. Примеры курса по knowledge distillation и profiling:
   <https://github.com/asmaslov/damcourse_ai>

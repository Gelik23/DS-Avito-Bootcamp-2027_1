# История экспериментов по ранжированию объявлений

Здесь собраны ранние эксперименты и финальный вариант модели. Код и результаты первых проверок лежат в [`experiments/legacy/`](experiments/legacy/), подробные записи в [`README_early_experiments.md`](experiments/legacy/README_early_experiments.md). Финальный прогноз получен кодом из [`src/`](src/). Локальные оценки на разных этапах считались по разным схемам, поэтому их нельзя сравнивать напрямую.

## Постановка и способ оценки

Для каждого `search_id` нужно упорядочить показанные объявления по `score`. Целевая метка равна 0 для отсутствия действия, 1 для открытия карточки и 3 для контакта. Метрика - средний NDCG@10 по выдачам с хотя бы одним действием; равные скоры разрешаются по возрастанию `item_id`. В ранних экспериментах для дня 3 обучение шло по дням 0-2, для дня 4 - по дням 0-3. Это две отдельные временные проверки. Финальную модель проверила на объединенных днях 3-4 после обучения на днях 0-2. На скрытом тесте доступны дни 8-12.

Числа по дням 3 и 4 ниже получены локально. Результаты платформы указаны отдельно. Проверки проводились по разным правилам, поэтому прямое сравнение чисел было бы неверным. Улучшение на локальных днях не гарантирует прирост на скрытом тесте.

## Основные этапы экспериментов

| Этап | День 3 | День 4 | Что проверила |
|---|---|---|---|
| Сортировка по исходному `pctr` | 0.26206 | 0.26356 | Базовая точка отсчета. |
| Ансамбль трех LightGBM моделей | 0.28296 | 0.29190 | Бинарная цель, вес контакта и LambdaMART. |
| Добавлена регрессия на `target` | 0.28442 | 0.29221 | Небольшой прирост. |
| CatBoost отдельно | 0.28773 | 0.29343 | Проверка другой модели с категориальными признаками. |
| Ансамбль пяти моделей с историей | 0.28879 | 0.29462 | Базовый сильный ансамбль до сигналов повторных показов. |
| Последний `pctr` повторной пары, контекстная модель и поправка по объявлению | 0.30264 | 0.31538 | Локальная оценка на разреженных проверочных частях. |

Подробности и результаты сохранены в [`README_early_experiments.md`](experiments/legacy/README_early_experiments.md), [`solution.py`](experiments/legacy/solution.py), [`train_final.py`](experiments/legacy/train_final.py) и [`outputs/metrics.json`](experiments/legacy/outputs/metrics.json). Первый трехмодельный вариант получил **0.28770104 на публичной проверке**. Для следующих конфигураций этого этапа публичная оценка не сохранилась.

## Что еще пробовала

| Направление | Проверка и вывод | Код и результаты |
|---|---|---|
| Функция потерь и смешивание моделей | Сравнила бинарную классификацию, вес контакта, LambdaMART, регрессию, разные числа листьев и доли моделей. Результат зависел от дня; устойчивый ансамбль оказался полезнее одиночных моделей. | [`rank_experiment.py`](experiments/legacy/rank_experiment.py), [`gain_experiment.py`](experiments/legacy/gain_experiment.py), [`capacity_experiment.py`](experiments/legacy/capacity_experiment.py), [`compare_unweighted.py`](experiments/legacy/compare_unweighted.py), [`blend_diagnostics.py`](experiments/legacy/blend_diagnostics.py) |
| Точное правило метрики и равные скоры | На 100 выдачах ручной и векторизованный расчеты разошлись менее чем на `2e-9`. Разные способы сортировать равные скоры дали небольшой и нестабильный эффект. | [`identifier_metric_audit.py`](experiments/legacy/identifier_metric_audit.py), [`tie_break_experiment.py`](experiments/legacy/tie_break_experiment.py) и [`tie_break_experiment.log`](experiments/legacy/tie_break_experiment.log) |
| Поправка к `pctr` | Модель с `logit(pctr)` как исходным скором, в том числе после временной калибровки, проиграла проверявшемуся ансамблю и отдельно, и в смеси на обоих днях. В прогноз не включила. | [`pctr_residual_experiment.py`](experiments/legacy/pctr_residual_experiment.py), [`outputs/pctr_residual/`](experiments/legacy/outputs/pctr_residual/) |
| Совпадение запроса и заголовка | Проверила TF-IDF, фрагменты слов, числа, порядок слов, морфологически мягкое совпадение, опечатки и транслитерацию. Простая поправка за соседние слова улучшила 0.28889→0.28945 на дне 3 и 0.29472→0.29530 на дне 4. Совпадение первых четырех букв дало 0.28963→0.29094 и 0.29581→0.29639. Сложное мягкое сопоставление не превзошло простое. | [`text_matching_experiment.py`](experiments/legacy/text_matching_experiment.py), [`semantic_matching_experiment.py`](experiments/legacy/semantic_matching_experiment.py), [`outputs/text_matching/`](experiments/legacy/outputs/text_matching/), [`outputs/semantic_matching/metrics.json`](experiments/legacy/outputs/semantic_matching/metrics.json) |
| История объявления и заголовка | Строила историю показов, открытий и контактов только по прошлым дням. Она редко была доступна; шесть новых признаков истории не использовались деревьями в контрольной абляции. История одинаковых заголовков и пар «запрос - заголовок» также почти не улучшала метрику. | [`item_history_features.py`](experiments/legacy/item_history_features.py), [`item_history_ablation.py`](experiments/legacy/item_history_ablation.py), [`title_history_experiment.py`](experiments/legacy/title_history_experiment.py), [`outputs/item_history_ablation_metrics.json`](experiments/legacy/outputs/item_history_ablation_metrics.json), [`outputs/title_history/metrics.json`](experiments/legacy/outputs/title_history/metrics.json) |
| Повторный интерес покупателя | `user_item_views_7d` ненулевой лишь у примерно 0.4-0.5% обучающих строк, но у них выше частота действий. Малый прямой бонус улучшил 0.28945→0.28963 и 0.29530→0.29581. Расширенные пользовательские, ценовые и категориальные признаки, отдельные модели по сегментам и ценовой ориентир по прошлым кликам не дали устойчивого прироста. | [`personalization_bonus_experiment.py`](experiments/legacy/personalization_bonus_experiment.py), [`buyer_feature_engineering.py`](experiments/legacy/buyer_feature_engineering.py), [`buyer_context_ablation.py`](experiments/legacy/buyer_context_ablation.py), [`buyer_segment_models.py`](experiments/legacy/buyer_segment_models.py), [`outputs/buyer_features/`](experiments/legacy/outputs/buyer_features/) |
| Listwise-модели | Проверила LightGBM `rank_xendcg`, CatBoost `YetiRank` и собственную групповую softmax-цель. Отдельные модели или смеси давали малый либо разнонаправленный эффект; в финальный прогноз их не добавила. | [`xendcg_experiment.py`](experiments/legacy/xendcg_experiment.py), [`catboost_listwise_experiment.py`](experiments/legacy/catboost_listwise_experiment.py), [`group_softmax_experiment.py`](experiments/legacy/group_softmax_experiment.py), [`outputs/listwise/metrics.json`](experiments/legacy/outputs/listwise/metrics.json), [`outputs/group_softmax_incremental.json`](experiments/legacy/outputs/group_softmax_incremental.json) |
| Цена, частоты и скрытые идентификаторы | Проверила круглую цену и окончания на 9/99, порядок строк, префиксы `item_id`, свойства `search_id` и точность `pctr`. Стабильного крупного сигнала не нашла. | [`price_digits_experiment.py`](experiments/legacy/price_digits_experiment.py), [`leakage_diagnostics.py`](experiments/legacy/leakage_diagnostics.py), [`identifier_metric_audit.py`](experiments/legacy/identifier_metric_audit.py), [`outputs/leakage_diagnostics.json`](experiments/legacy/outputs/leakage_diagnostics.json) |
| Повторные показы и временной контекст | Нашла сильный сигнал в последнем `pctr` той же пары «запрос - объявление» и в последующем изменении `pctr` связанного объявления. Из-за меньшей плотности повторов в тесте проверила его на разреженных частях дней 3 и 4. Выбранные признаки вошли в `train_final.py`. | [`pctr_context.py`](experiments/legacy/pctr_context.py), [`fingerprint_pctr_experiment.py`](experiments/legacy/fingerprint_pctr_experiment.py), [`buyer_graph_future.py`](experiments/legacy/buyer_graph_future.py), [`context_density_validation.py`](experiments/legacy/context_density_validation.py), [`outputs/pctr_context/`](experiments/legacy/outputs/pctr_context/) |
| Альтернативы временным признакам | Проверила временную дельту в отдельной модели, предполагаемый след просмотра в будущей строке и вычитание медианного сдвига пары выдач. Дополнительная польза после сильного временного сигнала не была устойчивой. | [`pctr_context_temporal_model_experiment.py`](experiments/legacy/pctr_context_temporal_model_experiment.py), [`future_item_view_experiment.py`](experiments/legacy/future_item_view_experiment.py), [`pair_pctr_residual_validation.py`](experiments/legacy/pair_pctr_residual_validation.py), [`outputs/pair_pctr_residual_validation.json`](experiments/legacy/outputs/pair_pctr_residual_validation.json) |

## Поздние исследовательские ветки

После первоначального `train_final.py` дополнительно проверялись редкие слова запроса, статистики похожих кандидатов, сравнение объявлений внутри выдачи, история текста и «отпечаток» пользовательской сессии. Часть локальных сеток дала положительные результаты на обеих проверочных датах. Например, `rare_exact_query_match` с весом 0.03 дал 0.30130→0.30169 на дне 3 и 0.31286→0.31356 на дне 4; модель похожих кандидатов вместе с ним поднимала эти значения до 0.30303 и 0.31381 в выбранных конфигурациях. Сессионный сигнал также улучшал разреженные локальные проверки, но проверялся уже на другом составе базового скора. Это **исследовательские локальные результаты**, а не подтвержденные баллы платформы.

Код. [`rare_query_match.py`](experiments/legacy/rare_query_match.py), [`similar_candidate_features.py`](experiments/legacy/similar_candidate_features.py), [`intra_search_features.py`](experiments/legacy/intra_search_features.py), [`title_market_features.py`](experiments/legacy/title_market_features.py), [`session_fingerprint.py`](experiments/legacy/session_fingerprint.py). Числа. [`outputs/rare_query_full_incremental.json`](experiments/legacy/outputs/rare_query_full_incremental.json), [`outputs/similar_candidate_incremental.json`](experiments/legacy/outputs/similar_candidate_incremental.json), [`outputs/intra_search_incremental.json`](experiments/legacy/outputs/intra_search_incremental.json), [`outputs/session_fingerprint/incremental.json`](experiments/legacy/outputs/session_fingerprint/incremental.json). Скрипты [`train_peer_addon.py`](experiments/legacy/train_peer_addon.py) и [`add_session_signal.py`](experiments/legacy/add_session_signal.py) сформировали кандидаты `v15` и `v16`, но в сохраненной истории нет их результата на платформе.

## Финальная модель

После проверок разных целей, признаков и способов смешивания моделей остановилась на бинарной LightGBM. Для этого этапа обучила модель на днях 0-2 и проверила на днях 3-4 вместе. Локальные результаты по этой схеме получились такими.

| Вариант | NDCG@10, локальная проверка на днях 3-4 |
|---|---|
| Исходный `pctr` | 0.263 |
| LightGBM `lambdarank` | 0.311 |
| LightGBM `rank_xendcg` | 0.318 |
| Binary LightGBM с выдачами с действием и 30% остальных | 0.326 |
| Все выдачи, IDF и псевдо-пользователь | 0.329 |
| Добавлены признаки повторных показов | **0.345** |

Дополнительно проверила таргет-энкодинг по заголовку и запросу, смешивание бинарной и listwise моделей, увеличение числа листьев. Эти изменения не улучшили локальную оценку. В финальном коде обучаются три бинарные LightGBM с разными сидами. Их прогнозы переводятся в ранги внутри каждой выдачи и усредняются. Признаки и запуск описаны в [`final_model_notes.md`](experiments/final_model_notes.md), код лежит в [`src/`](src/).

## Результат финальной модели

На скрытом тесте финальная модель получила **NDCG@10 = 0.32160839 на 10 466 оцениваемых выдачах**. Локальная проверка дала 0.345. Это разные наборы данных, поэтому результаты отличаются. Локальные 0.345 также нельзя напрямую сравнивать с отдельными оценками по дням 3 и 4 выше из-за другой схемы проверки.

Код финальной модели находится в [`src/`](src/). Полный прогноз содержит скоры для всех пар теста. Скрипты в `experiments/legacy/` показывают ход исследования и не участвуют в финальном прогнозе.

Для повторения ранних экспериментов нужны исходные CSV, сохраненные модели и кеши признаков. В проекте сохранены код, JSON с численными результатами и текстовые логи. Большие кеши и модели не включены.

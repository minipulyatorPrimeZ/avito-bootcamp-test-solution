# Анализ

Скрипты, по которым принимались решения (запуск из корня репозитория, `PYTHONPATH=src`):

| скрипт | что показывает |
|---|---|
| `explore.py data [seed]` | размеры, доли `NONE` по вертикалям, случайные диалоги с эталоном |
| `explore2.py data` | где встречается эталон (реплики покупателя / продавца / нигде), формы цен |
| `explore3.py data` | что стоит до и после эталона в реплике — откуда взялись правила границ |
| `coverage.py data` | доля диалогов, где эталон есть среди кандидатов (потолок полноты), и частые промахи |
| `misses.py data` | промахи генератора кандидатов с контекстом |
| `errors_pred.py data work/cv_pred_<tag>.csv [extra\|missed\|wrong\|boundary] [n] [vertical]` | разбор ошибок предсказаний |
| `ladder.sh data work base charlr tiny2 mbert deb more xlmr rrl final` | вклад каждого шага в одинаковых условиях (CV + holdout val) |
| `noise_ceiling.py data work [tag] [--vs tag] [--show] [--test old.csv new.csv [--stepik vertical f1_old f1_new]]` | шум разметки, уверенные ошибки, правило F1/2 для порога `NONE` и грубый потолок — числа разделов README «Проверка на test» и «Потолок: шум разметки» |
| `figures.py data work docs/figures [--rung name=tag ...]` | графики README: лестница, F1 по порогу `NONE`, C8 против C5 по вертикалям, доля верных ответов против F1/2 — и все нарисованные числа |
| `escaped_emoji.py data work [tag ...] [--answers answer.csv ...]` | эмодзи, записанные кодами `\uXXXX`: сколько диалогов и кандидатов, берёт ли модель ответ из кода, больше ли ошибок на таких диалогах при той же длине — числа пункта README «Эмодзи кодами» |

```bash
PYTHONPATH=src python analysis/coverage.py data
PYTHON=python bash analysis/ladder.sh data work base charlr tiny2 mbert deb more xlmr rrl final
python analysis/noise_ceiling.py data work final --vs L_xlmr   # итог против предыдущего состава (ступень xlmr)
python analysis/escaped_emoji.py data work final --answers answer.csv
python analysis/figures.py data work docs/figures   # после ladder.sh со всеми ступенями (base ... final)
```

Ступени `more`, `xlmr` и `rrl` используют ещё два прогона, которых нет в итоговой модели (второй сид RuModernBERT и
ruBert-base): их скоры даёт `MODELS="tiny2 mbert mbert2 deb rubert xlmr rrl" bash run_all.sh ...`.

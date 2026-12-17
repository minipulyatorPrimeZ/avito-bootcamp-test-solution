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
| `ladder.sh data work base charlr tiny2 mbert deb more xlmr` | вклад каждого шага в одинаковых условиях (CV + holdout val) |

```bash
PYTHONPATH=src python analysis/coverage.py data
PYTHON=python bash analysis/ladder.sh data work base charlr tiny2 mbert deb more xlmr
```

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
| `noise_ceiling.py data work [tag] [--vs tag] [--show]` | шум разметки, уверенные ошибки, правило F1/2 для порога `NONE` и грубый потолок — числа разделов README «Проверка на test» и «Потолок: шум разметки» |

```bash
PYTHONPATH=src python analysis/coverage.py data
PYTHON=python bash analysis/ladder.sh data work base charlr tiny2 mbert deb more xlmr rrl final
python analysis/noise_ceiling.py data work final --vs L_xlmr   # итог против предыдущего состава (ступень xlmr)
```

Ступени `more`, `xlmr` и `rrl` используют ещё два прогона, которых нет в итоговой модели (второй сид RuModernBERT и
ruBert-base): их скоры даёт `MODELS="tiny2 mbert mbert2 deb rubert xlmr rrl" bash run_all.sh ...`.

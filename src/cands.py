"""Candidate price spans from dialog messages.

A candidate is an exact substring of one message: a number core (digits with optional
thousand separators / decimal part, or a run of Russian number words) plus 0..2 following
unit tokens (к, тыс, т.р., млн, руб, ₽, ...). Several boundary variants are produced for the
same number; the ranker decides which one (and whether any) is the answer.
"""
import re

SEP = '[    ]'
UNIT = (r'(?:'
        r'тысяч[аиуе]?|тысячь|тыщ[иау]?|тыс\.?|тысч|т\.\s?р\.?|т\.р\.?|тр\.?|т\.?|тыр|т\s?р\.?'
        r'|косар[ьяей]*|кусок|куска|касс?ар\w*'
        r'|млн\.?|мил+и?он(?:а|ов)?|мильон\w*|мил[ья]?\.?|лям(?:а|ов|он|ов)?|лимон(?:а|ов)?|мл\.?|м\.?|нал|т\.\s?руб\.?|т\.\s?₽|т\.\s?Р\.?|тыч|тис\w*|тсч|рэ|ток|штук|дирхам\w*'
        r'|руб(?:\.|лей|ля|ль|лик\w*)?|р\.?|₽|rub|РУБ'
        r'|\$|usd|долл\w*|бакс\w*|€|евро|eur'
        r'|к|k|кк|kk|тысячи\s?рублей'
        r')')
UNIT_RE = re.compile(SEP + r'?' + UNIT + r'(?![А-Яа-яЁёA-Za-z])', re.I)

NUMW = (r'(?:ноль|од(?:ин|на|ну|ного)|полтор[аы]|два|две|двух|три|трех|трёх|четыре|четырех|пять|пяти|шесть|шести|семь|семи|восемь|восьми'
        r'|девять|девяти|десять|десяти|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать'
        r'|восемнадцать|девятнадцать|двадцать\w*|тридцать\w*|сорок\w*|пятьдесят|пятидесяти|пятьсят|полтинник\w*|шестьдесят|семьдесят'
        r'|восемьдесят|девяносто|сто|сотк[уаи]|сотен|двести|двестиписят|триста|трехсот|трёхсот|четыреста|пятьсот|шестьсот|семьсот|восемьсот'
        r'|девятьсот|тысяч[аиу]?|тыщ[иау]?|миллион\w*|мил+ион\w*|мильон\w*|лям\w*|лимон\w*|десятк[уаи]|единичк[уаи]|пол|пару|косар\w*'
        r'|полмиллиона|полляма)')
NUMW_RE = re.compile(r'(?<![А-Яа-яЁё])' + NUMW + r'(?:\s+' + NUMW + r')*(?![А-Яа-яЁё])', re.I)

# digit cores: all prefixes of a separator-chained digit sequence that end on a digit
CORE_RE = re.compile(r'\d+(?:(?:' + SEP + r'|[.,\'’]|' + SEP + r'?[.,]' + SEP + r'?)\d+)*')
SUBSPLIT = re.compile(r'(?:' + SEP + r'|[.,\'’])+')


def _digit_cores(text):
    out = []
    for m in CORE_RE.finditer(text):
        s, e = m.start(), m.end()
        # prefixes of the chain at each group boundary
        ends = [s + mm.end() for mm in re.finditer(r'\d+', text[s:e])]
        # also suffixes starting at each group (e.g. "2 3000" -> "3000")
        starts = [s + mm.start() for mm in re.finditer(r'\d+', text[s:e])]
        for a in starts:
            for b in ends:
                if b <= a:
                    continue
                # keep only reasonable chains: at most 4 groups
                if text[a:b].count(' ') + text[a:b].count(' ') + text[a:b].count('.') + text[a:b].count(',') > 4:
                    continue
                out.append((a, b))
    return out


def candidates(text):
    """Return list of (start, end, kind) spans in text. kind: 0 digits, 1 words."""
    spans = set()
    cores = [(a, b, 0) for a, b in _digit_cores(text)]
    for m in NUMW_RE.finditer(text):
        # all sub-runs of number words
        words = [w for w in re.finditer(r'\S+', m.group(0))]
        for i in range(len(words)):
            for j in range(i, min(len(words), i + 4)):
                cores.append((m.start() + words[i].start(), m.start() + words[j].end(), 1))
    for a, b, k in cores:
        spans.add((a, b, k))
        e = b
        # optional digit-word mix: "2 миллиона", "1.5 млн" handled by units; "4 четыреста" rare
        for _ in range(3):
            u = UNIT_RE.match(text, e)
            if not u or u.end() == e:
                break
            e = u.end()
            spans.add((a, e, k))
        # compound "1 млн 200", "1м 400т.р", "2 млн 500"
        if e > b:
            mm = re.match(SEP + r'?\d+', text[e:])
            if mm and not re.match(r'\d', text[e + mm.end():e + mm.end() + 1] or 'x'):
                e2 = e + mm.end()
                spans.add((a, e2, k))
                u = UNIT_RE.match(text, e2)
                if u and u.end() > e2:
                    spans.add((a, u.end(), k))
        # word number followed by digits: "миллион 300", "лям 150"
        if k == 1:
            mm = re.match(SEP + r'(\d+)(?![\d])', text[b:])
            if mm:
                spans.add((a, b + mm.end(), k))
        # "миллион пятьсот" after digits e.g. "1 миллион 200"
    out = set()
    for a, e, k in spans:
        out.add((a, e, k))
        # trailing dot is a sentence end, not part of the price: "за 1000 руб." -> "1000 руб"
        while e > a + 1 and text[e - 1] in '.,':
            e -= 1
            out.add((a, e, k))
    return sorted(out)


if __name__ == '__main__':
    import sys
    for t in sys.argv[1:]:
        print([t[a:b] for a, b, k in candidates(t)])

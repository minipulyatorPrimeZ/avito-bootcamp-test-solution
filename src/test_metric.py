"""The worked example from the task statement must give Goods 1/3 and macro (1/3 + 1 + 0.5 + 0.5) / 4 = 0.583."""
from metric import f1_by_vertical

rows = [  # vertical, target, prediction
    ('Goods', '13 тысяч', '13 тысяч'), ('Goods', 'NONE', '1 лям'), ('Goods', '8.5к', '8к'),
    ('Goods', 'шесть сотен', 'NONE'), ('Goods', 'NONE', 'NONE'),
    ('Transport', '500', '500'),                                   # F1 = 1
    ('Realty', '1 млн', '1 млн'), ('Realty', '2 млн', '3 млн'),    # P=2, T=2, C=1 -> 0.5
    ('Services', '100', '100'), ('Services', 'NONE', '200'), ('Services', '300', 'NONE'),  # P=2, T=2, C=1 -> 0.5
]
r = f1_by_vertical(*zip(*rows))
assert abs(r['Goods'] - 1 / 3) < 1e-12, r
assert abs(r['macro'] - (1 / 3 + 1 + 0.5 + 0.5) / 4) < 1e-12, r
print({k: round(v, 4) for k, v in r.items()}, 'OK')

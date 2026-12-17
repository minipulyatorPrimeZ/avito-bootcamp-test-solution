"""Dialog-level 'does the buyer name a price' model: TF-IDF + logistic regression.

Out-of-fold probabilities for train (5 folds by dialog), and models fit on all labelled data for val/test.
The probability is used as a feature of every candidate of the dialog (stacking).
"""
import json, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from scipy.sparse import hstack

NUM = re.compile(r'\d+')


def dialog_text(payload, vertical):
    out = [f'__{vertical}']
    for m in json.loads(payload):
        tag = 'S' if m['side'] else 'B'
        out.append(f'{tag}: ' + NUM.sub(lambda z: f' num{min(len(z.group(0)), 7)} ', m['text'].lower()))
    return '\n'.join(out)


def buyer_text(payload):
    return '\n'.join(NUM.sub(lambda z: f' num{min(len(z.group(0)), 7)} ', m['text'].lower())
                     for m in json.loads(payload) if not m['side'])


class DialogModel:
    def fit(self, df):
        self.v1 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
        self.v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
        X = self._x(df, fit=True)
        self.m = LogisticRegression(C=4.0, max_iter=2000)
        self.m.fit(X, (df.target != 'NONE').values)
        return self

    def _x(self, df, fit=False):
        a = [dialog_text(p, v) for p, v in zip(df.payload, df.vertical)]
        b = [buyer_text(p) for p in df.payload]
        if fit:
            return hstack([self.v1.fit_transform(a), self.v2.fit_transform(b)]).tocsr()
        return hstack([self.v1.transform(a), self.v2.transform(b)]).tocsr()

    def predict(self, df):
        return self.m.predict_proba(self._x(df))[:, 1]


def oof(df, n=5, seed=0):
    p = np.zeros(len(df))
    for a, b in KFold(n, shuffle=True, random_state=seed).split(df):
        p[b] = DialogModel().fit(df.iloc[a]).predict(df.iloc[b])
    return p

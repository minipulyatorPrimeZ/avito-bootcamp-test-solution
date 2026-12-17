"""Candidate-level linear model on character n-grams of the local context.

Left / right context of the span, the span's shape (digits -> 9), the previous seller message and the next seller
message are vectorised separately (char_wb 2-5 grams, TF-IDF) and a logistic regression predicts 'this span is the
answer'. Its out-of-fold probability is a stacked feature of the LightGBM ranker.
"""
import re
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

DIG = re.compile(r'\d')


def _shape(t):
    return DIG.sub('9', t)


class CandModel:
    FIELDS = ('lctx', 'rctx', 'shape', 'praw', 'nraw')

    def _cols(self, c):
        return {
            'lctx': [DIG.sub('9', x.lower())[-70:] for x in c.lctx],
            'rctx': [DIG.sub('9', x.lower())[:70] for x in c.rctx],
            'shape': [_shape(t) for t in c.text],
            'praw': [DIG.sub('9', x.lower()) for x in c.praw],
            'nraw': [DIG.sub('9', x.lower()) for x in c.nraw],
        }

    def fit(self, c):
        cols = self._cols(c)
        self.vs = {}
        mats = []
        for f in self.FIELDS:
            v = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=150000, sublinear_tf=True)
            if f == 'lctx':  # what is right before the number matters most: weight the last 25 chars separately
                v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=3, sublinear_tf=True)
                mats.append(v2.fit_transform([x[-25:] for x in cols[f]])); self.vs['lctx_near'] = v2
            if f == 'rctx':
                v2 = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), min_df=3, sublinear_tf=True)
                mats.append(v2.fit_transform([x[:25] for x in cols[f]])); self.vs['rctx_near'] = v2
            mats.append(v.fit_transform(cols[f])); self.vs[f] = v
        X = hstack(mats).tocsr()
        self.m = LogisticRegression(C=2.0, max_iter=3000)
        self.m.fit(X, c.y.values)
        return self

    def predict(self, c):
        cols = self._cols(c)
        mats = []
        for f in self.FIELDS:
            if f == 'lctx':
                mats.append(self.vs['lctx_near'].transform([x[-25:] for x in cols[f]]))
            if f == 'rctx':
                mats.append(self.vs['rctx_near'].transform([x[:25] for x in cols[f]]))
            mats.append(self.vs[f].transform(cols[f]))
        return self.m.predict_proba(hstack(mats).tocsr())[:, 1]


def oof(c, n=5):
    p = np.zeros(len(c))
    for a, b in GroupKFold(n).split(c, groups=c.d):
        p[b] = CandModel().fit(c.iloc[a]).predict(c.iloc[b])
    return p

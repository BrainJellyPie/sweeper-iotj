"""Writes the hourly discharge series from the time series of the CausalRivers collection (one value each 15
min, of which each fourth is kept)."""

import os
import pandas as pd
from fields import D

for f in ('bavaria', 'east_germany'):
    q = pd.read_csv(f'{D}/rivers/product/rivers_ts_{f}.csv', index_col=0, parse_dates=True).astype('float32').iloc[::4]
    q.to_pickle(f'{D}/rivers/{f}_1h.pkl')
    print(f, q.shape, q.index[0], q.index[-1])

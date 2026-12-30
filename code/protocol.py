"""Slots that other protocols need until `need` alarms of a snapshot are known.  The number of waiting devices
is known, the feedback is free of errors, and false alarms do not occur."""

import numpy as np


def aloha(k, r, need=None):  # slotted ALOHA, transmission with probability 1/k while k devices wait
    t, end = 0, 0 if need is None else k - need
    while k > end:
        t += 1
        k -= r.binomial(k, 1 / k) == 1
    return t


def tree(k, r, need=None):  # binary tree splitting with feedback on empty, single and collided slots
    need = k if need is None else need
    t = got = 0
    todo = [(k, False)]
    while todo and got < need:
        n, sure = todo.pop()
        if not sure:
            t += 1
        if n == 1:
            got += 1
        if n > 1:
            l = int(r.binomial(n, 0.5))
            todo += [(n - l, l == 0), (l, False)]
    return t


def irsa(
    k, r, need=None, load=0.75
):  # coded ALOHA: 2, 3 or 8 copies of each packet, frame size for the number of waiting devices, interference cancellation after each slot
    need = k if need is None else need
    t = got = 0
    while got < need:
        n = max(int(np.ceil(k / load)), 3)
        d = np.minimum(r.choice([2, 3, 8], k, p=[0.5, 0.28, 0.22]), n)
        s = [r.choice(n, q, replace=False) for q in d]
        left = set(range(k))
        at = [[] for _ in range(n)]
        occ = [set() for _ in range(n)]
        for i in left:
            for j in s[i]:
                at[j].append(i)
        for m in range(n):
            t += 1
            occ[m] = {i for i in at[m] if i in left}
            go = [m]
            while go:
                o = occ[go.pop()]
                if len(o) == 1:
                    i = next(iter(o))
                    left.discard(i)
                    got += 1
                    for j in s[i]:
                        if j <= m:
                            occ[j].discard(i)
                            go.append(j)
            if got >= need:
                return t
        k = len(left)
    return t


def bisect_radio(
    x, listen
):  # adaptive splitting; each count is an energy measurement rounded to a whole number, the other half follows by subtraction
    est = np.zeros(len(x))
    used = 1

    def go(ix, k):
        nonlocal used
        if k <= 0:
            return
        if k >= len(ix):
            est[ix] = 1
            return
        l, r = ix[: len(ix) // 2], ix[len(ix) // 2 :]
        used += 1
        c = int(np.clip(round(listen(x[l].sum())), max(0, k - len(r)), min(k, len(l))))
        go(l, c)
        go(r, k - c)

    go(np.arange(len(x)), int(np.clip(round(listen(x.sum())), 0, len(x))))
    return (est != x).sum(), used


def order(P):  # space-filling curve (Morton order)
    q = ((P - P.min(0)) / (np.ptp(P, 0) + 1e-9) * 1023).astype(int)
    b = lambda v: sum(((v >> i) & 1) << (2 * i) for i in range(10))
    return np.argsort(b(q[:, 0]) * 2 + b(q[:, 1]), kind='stable')

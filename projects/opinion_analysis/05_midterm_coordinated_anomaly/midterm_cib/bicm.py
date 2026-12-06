"""按相同度数压缩的二部最大熵模型；不物化 3.5 万 × 数万事件的矩阵。"""

from functools import lru_cache
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import binom


def fit_degrees(rows: np.ndarray, cols: np.ndarray, tol: float = 1e-8):
    rd, nr = np.unique(rows, return_counts=True)
    cd, nc = np.unique(cols, return_counts=True)
    if sum(rows) != sum(cols):
        raise ValueError("二部图两侧总度不相等")
    # 剥离确定的 0/1 边；剩余概率为 x*y/(1+x*y)。
    prob = np.zeros((len(rd), len(cd)))
    rr, cc = rd.copy(), cd.copy()
    ri, ci = np.arange(len(rd)), np.arange(len(cd))
    while len(ri) and len(ci):
        n, m = nr[ri].sum(), nc[ci].sum()
        rfix = ri[(rr[ri] == 0) | (rr[ri] == m)]
        if len(rfix):
            full = rfix[rr[rfix] == m]
            prob[np.ix_(full,ci)] = 1
            cc[ci] -= nr[full].sum()
            ri = np.setdiff1d(ri,rfix)
            continue
        cfix = ci[(cc[ci] == 0) | (cc[ci] == n)]
        if not len(cfix):
            break
        full = cfix[cc[cfix] == n]
        prob[np.ix_(ri,full)] = 1
        rr[ri] -= nc[full].sum()
        ci = np.setdiff1d(ci,cfix)
    iterations = 0
    if len(ri) and len(ci):
        x = rr[ri].astype(float) / nc[ci].sum()
        y = cc[ci].astype(float) / np.average(cc[ci], weights=nc[ci])
        for iterations in range(1, 10001):
            x = rr[ri] / ((1 / (1 + np.outer(x,y))) @ (y * nc[ci]))
            y = cc[ci] / (((1 / (1 + np.outer(x,y))).T) @ (x * nr[ri]))
            odds = np.outer(x,y)
            p = odds / (1+odds)
            if max(abs(p @ nc[ci]-rr[ri]).max(), abs(p.T @ nr[ri]-cc[ci]).max()) < tol:
                prob[np.ix_(ri,ci)] = p
                break
        else:
            raise ArithmeticError("BiCM 未达到度拟合精度，不发布显著边")
    err = {"max_row_error": float(abs(prob @ nc - rd).max()),
           "max_col_error": float(abs(prob.T @ nr - cd).max()), "iterations": iterations}
    if max(err["max_row_error"], err["max_col_error"]) > tol:
        raise ArithmeticError("BiCM 边际度不匹配")
    return rd, nc, prob, err


def right_tail(q: np.ndarray, multiplicity: np.ndarray, k: int, grouped: bool) -> float:
    """最后一格吸收 >=k，不用 1-CDF。相同 q 的多项可作为二项块卷积。"""
    if k == 0:
        return 1.
    dp = np.zeros(k + 1)
    dp[0] = 1.
    for p, n in zip(q, multiplicity, strict=True):
        if grouped:
            low = dp[:-1]
            # 已吸收的质量不流出；从 j<k 流入的是 Bin(n,p)>=k-j。
            dp[-1] += low @ binom.sf(np.arange(k-1,-1,-1), n, p)
            dp[:-1] = np.convolve(low, binom.pmf(np.arange(min(n,k-1)+1), n, p))[:k]
        else:
            for _ in range(n):
                dp[-1] += dp[-2]*p
                dp[1:-1] = dp[1:-1]*(1-p) + dp[:-2]*p
                dp[0] *= 1-p
    return float(min(dp[-1], 1.))


def bh(p: np.ndarray, family: int) -> np.ndarray:
    if family < len(p):
        raise ValueError("BH 分母比参加检验的边数小")
    order = np.argsort(p)
    adj = p[order] * family / np.arange(1,len(p)+1)
    result = np.empty_like(adj)
    result[order] = np.minimum(1., np.minimum.accumulate(adj[::-1])[::-1])
    return result


def evaluate(inc: pd.DataFrame, edges: pd.DataFrame, grouped: bool):
    rows = inc.groupby("account_id").size()
    cols = inc.groupby("event_id").size()
    if not len(rows):
        if len(edges):
            raise ValueError("空二部图不能有账号边")
        return np.array([]), np.array([]), dict(max_row_error=0.,max_col_error=0.,iterations=0,
                                                accounts=0,events=0,family=0,incidences=0)
    rd, mult, prob, report = fit_degrees(rows.to_numpy(), cols.to_numpy())
    family = comb(len(rows), 2)
    report.update(accounts=len(rows), events=len(cols), family=family, incidences=len(inc))
    ix = {d:i for i,d in enumerate(rd)}

    @lru_cache(None)
    def tail(i,j,k):
        return right_tail(prob[ix[i]]*prob[ix[j]], mult, k, grouped)

    ps = np.array([tail(min(i,j),max(i,j),k) for i,j,k in
                   zip(edges.u.map(rows), edges.v.map(rows), edges.co_events, strict=True)])
    if not np.isfinite(ps).all() or np.any(ps <= 0):
        raise ArithmeticError("右尾计算精度不足")
    return ps, bh(ps, family), report

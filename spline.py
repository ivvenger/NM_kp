import numpy as np


def weights(z):
    a, b = np.empty_like(z), np.empty_like(z)
    small = z < .05
    s = z[small]**2
    a[small] = 1/6 - 7*s/360 + 31*s*s/15120
    b[small] = 1/3 - s/45 + 2*s*s/945
    q = z[~small]
    inv_sinh = 2*np.exp(-q)/(-np.expm1(-2*q))
    a[~small] = (1/q-inv_sinh)/q
    b[~small] = (1/np.tanh(q)-1/q)/q
    return a, b


def basis(t, z):
    value = np.empty_like(z)
    small = z < .05
    u, s = t[small], z[small]**2
    value[small] = (u**3-u)/6 + s*u*(3*u**4-10*u**2+7)/360
    value[small] += s*s*u*(3*u**6-21*u**4+49*u**2-31)/15120
    u, q = t[~small], z[~small]
    ratio = np.exp(-q*(1-u))*np.expm1(-2*q*u)/np.expm1(-2*q)
    value[~small] = ((ratio-u)/q)/q
    return value


def symmetric_tridiagonal(diagonal, off, rhs):
    d, r = diagonal.copy(), rhs.copy()
    for i, v in enumerate(off):
        k = v/d[i]
        d[i+1] -= k*v
        r[i+1] -= k*r[i]
    r[-1] /= d[-1]
    for i in reversed(range(len(off))):
        r[i] = (r[i]-off[i]*r[i+1])/d[i]
    return r


class TensionSpline:
    def __init__(self, x, y, p=0.):
        self.x, self.y = np.array(x, dtype=float), np.array(y, dtype=float)
        self.p = float(p)
        if self.x.ndim != 1 or self.x.shape != self.y.shape or len(self.x) < 2:
            raise ValueError("Нужны два одномерных массива одинаковой длины ≥ 2.")
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.y)):
            raise ValueError("Координаты должны быть конечными.")
        self.h = np.diff(self.x) #расстояние между узлами
        if np.any(self.h <= 0) or not np.isfinite(self.p) or self.p < 0:
            raise ValueError("Узлы должны возрастать, натяжение должно быть конечным и ≥ 0.")
        self.m = np.zeros_like(self.x)
        if len(self.x)>2:
            a, b = weights(self.p*self.h)
            a, b = a*self.h, b*self.h
            self.m[1:-1] = symmetric_tridiagonal(b[:-1]+b[1:],a[1:-1],np.diff(np.diff(self.y)/self.h))

    def __call__(self, points):
        t = np.asarray(points, dtype=float)
        if not np.all(np.isfinite(t)) or np.any((t<self.x[0])|(t>self.x[-1])):
            raise ValueError("Точки должны лежать в пределах сетки.")
        i = np.clip(np.searchsorted(self.x,t,side="right")-1,0,len(self.h)-1)
        h = self.h[i]
        u = (t-self.x[i])/h
        q = self.p*h
        line = (1-u)*self.y[i]+u*self.y[i+1]
        return line + h*h*(self.m[i]*basis(1-u,q)+self.m[i+1]*basis(u,q))
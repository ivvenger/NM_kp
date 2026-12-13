import csv
from pathlib import Path
import numpy as np
from spline import TensionSpline


def reference(x, y, p, grid):
    n = len(x)-1
    def row(i,t,k):
        line = np.zeros(4*n)
        if p == 0:
            val = ([1,t,t*t,t**3], [0,1,2*t,3*t*t], [0,0,2,6*t])[k]
        else:
            c, s = np.cosh(p*t), np.sinh(p*t)
            val = ([1,t,c,s], [0,1,p*s,p*c], [0,0,p*p*c,p*p*s])[k]
        line[4*i:4*i+4] = val
        return line
    a, b = [], []
    for i, h in enumerate(np.diff(x)):
        a.extend([row(i,0.,0),row(i,h,0)])
        b.extend(y[i:i+2])
        if i<n-1:
            for k in (1,2):
                a.append(row(i,h,k)-row(i+1,0.,k))
                b.append(0.)
    a.extend([row(0,0.,2),row(n-1,x[-1]-x[-2],2)])
    b.extend([0.,0.])
    coeff = np.linalg.solve(a,b)
    idx = np.clip(np.searchsorted(x,grid,side="right")-1,0,n-1)
    return np.array([row(i,t-x[i],0)@coeff for i,t in zip(idx,grid)])


def main():
    x = np.array([0.,.3,1.1,1.55,2.4])
    y = np.array([0.,.8,-.4,.15,1.])
    t = np.linspace(x[0],x[-1],601)
    records = []
    for p in (0.,.7,3.):
        error = max(abs(TensionSpline(x,y,p)(t)-reference(x,y,p,t)))
        records.append(("Система 4n",p,error))
        assert error < 1e-10
    for p in (0.,1e-8,3.,5000.):
        err = max(abs(TensionSpline(x,2*x-3,p)(t)-(2*t-3)))
        records.append(("Линейная функция",p,err))
        assert err < 1e-12
    for p in (1e-8,5000.):
        s = TensionSpline(x,y,p)
        assert np.isfinite(s(t)).all() and np.allclose(s(x),y)
    folder = Path(__file__).parent/"results"
    folder.mkdir(exist_ok=True)
    with (folder/"checks.csv").open("w",newline="",encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(["Проверка","p","max расхождение"])
        w.writerows(records)
    for label,p,e in records:
        print(f"{label}, p={p:g}, ошибка {e:.3e}")


if __name__ == "__main__":
    main()

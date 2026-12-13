import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from spline import TensionSpline

OUT = Path(__file__).parent / "results"


def write(name, columns, rows):
    with (OUT/f"{name}.csv").open("w", newline="", encoding="utf-8-sig") as file:
        w = csv.writer(file)
        w.writerow(columns)
        w.writerows(rows)


def finish(fig, axes, name):
    for ax in np.atleast_1d(axes):
        ax.grid(alpha=.22)
        ax.legend(fontsize=8)
        ax.set_xlabel("x")
    fig.tight_layout()
    fig.savefig(OUT/f"{name}.png", dpi=180)
    plt.close(fig)


def smooth_example():
    x = np.linspace(0,np.pi,7)
    grid = np.linspace(0,np.pi,2401)
    f = np.sin(grid)
    summary = []
    fig,axes = plt.subplots(1,2,figsize=(8,3.55))
    axes[0].plot(grid,f,"k--",label="sin x")
    for p in (0,2,12):
        s = TensionSpline(x,np.sin(x),p)
        error = s(grid)-f
        summary.append((p,max(abs(error)),np.sqrt(np.mean(error**2)),max(abs(s(x)-np.sin(x)))))
        axes[0].plot(grid,s(grid),label=f"p = {p}")
        axes[1].plot(grid,error,label=f"p = {p}")
    axes[0].scatter(x,np.sin(x),s=13,color="black",zorder=10,label="Узлы")
    axes[0].set_ylabel("Значение")
    axes[1].set_ylabel("S(x) − sin x")
    finish(fig,axes,"smooth")
    write("smooth",["p","max ошибка","СКО","max ошибка в узлах"],summary)
    convergence = []
    for n in (4,8,16,32):
        x = np.linspace(0,np.pi,n+1)
        for p in (0,2,12):
            err = max(abs(TensionSpline(x,np.sin(x),p)(grid)-f))
            convergence.append((n,p,err))
    write("refinement",["Интервалы","p","max ошибка"],convergence)


def transition():
    x = np.arange(6.)
    y = np.array([0.,0.,0.,1.,1.,1.])
    grid = np.linspace(0,5,5001)
    line = np.interp(grid,x,y)
    fig,ax = plt.subplots(figsize=(7.1,3.65))
    ax.plot(grid,line,"k--",label="Ломаная")
    summary, values = [], []
    probes = np.array([.5,1.5,2.25,2.5,2.75,3.5,4.5])
    for p in (0,2,8,32):
        spline = TensionSpline(x,y,p)
        v = spline(grid)
        summary.append((p,v.min(),v.max(),max(abs(v-line)),max(abs(spline(x)-y))))
        values.append(spline(probes))
        ax.plot(grid,v,label=f"p = {p}")
    ax.scatter(x,y,s=25,color="black",zorder=10,label="Узлы")
    ax.set_ylabel("S(x)")
    finish(fig,ax,"transition")
    write("transition",["p","min S","max S","max отклонение от ломаной","max ошибка в узлах"],summary)
    write("points",["x","p=0","p=2","p=8","p=32"],zip(probes,*values))


def main():
    OUT.mkdir(exist_ok=True)
    smooth_example()
    transition()
    model = TensionSpline([0.,1.,2.],[0.,1.,0.],2.)
    probes = np.array([0.,.25,.5,.75,1.,1.25,1.5,1.75,2.])
    write("worked_example",["x","S(x)"],zip(probes,model(probes)))


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
plot_solution_mpi.py

Читает несколько файлов solution_rank_*.dat и строит:
 - contourf (цветовая карта) решения
 - 3D surface (поверхность)
"""

import numpy as np
import matplotlib.pyplot as plt
import glob

def read_solution_files(pattern="solution_rank_*.dat"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError(f"No files matching {pattern}")
    x_list, y_list, w_list = [], [], []
    for fname in files:
        data = np.genfromtxt(fname)
        if data.size == 0:
            continue
        if data.ndim == 1:
            data = data.reshape((1,3))
        x_list.append(data[:,0])
        y_list.append(data[:,1])
        w_list.append(data[:,2])
    x = np.concatenate(x_list)
    y = np.concatenate(y_list)
    w = np.concatenate(w_list)
    return x, y, w

def grid_from_points(x, y, z):
    xu = np.unique(x)
    yu = np.unique(y)
    nx, ny = xu.size, yu.size
    Z = np.full((ny, nx), np.nan)
    xi = np.searchsorted(xu, x)
    yi = np.searchsorted(yu, y)
    for xv, yv, zv, ix, iy in zip(x, y, z, xi, yi):
        if not np.isclose(xu[ix], xv):
            ix = np.argmin(np.abs(xu - xv))
        if not np.isclose(yu[iy], yv):
            iy = np.argmin(np.abs(yu - yv))
        Z[iy, ix] = zv
    X, Y = np.meshgrid(xu, yu)
    return X, Y, Z

def plot_all(X, Y, Z):
    fig = plt.figure(figsize=(14,6))

    # Контурная карта
    ax1 = fig.add_subplot(1,2,1)
    cf = ax1.pcolormesh(X, Y, Z, cmap='viridis', shading='nearest')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Contourf of solution w(x,y)')
    fig.colorbar(cf, ax=ax1)

    # 3D поверхность
    ax2 = fig.add_subplot(1,2,2, projection='3d')
    # Замена NaN на 0 для surface (можно использовать маску)
    Zplot = np.nan_to_num(Z, nan=0.0)
    ax2.plot_surface(X, Y, Zplot, rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('w')
    ax2.set_title('3D surface of solution w(x,y)')

    plt.tight_layout()
    plt.show()

def main():
    x, y, w = read_solution_files()
    X, Y, Z = grid_from_points(x, y, w)
    plot_all(X, Y, Z)

if __name__ == "__main__":
    main()

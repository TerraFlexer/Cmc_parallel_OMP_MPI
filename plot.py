#!/usr/bin/env python3
"""
plot_solution.py

Читает файл solution.dat с трёхколоночными строками: x y w
(файл может содержать пустые строки между блоками) и строит:
 - contourf (цветовая карта) решения
 - 3D surface (поверхность)

Зависимости: numpy, matplotlib
Установить (если нужно): pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (требуется для 3D)

FNAME = "solution_polus.dat"
FNAME = "solution.dat"
FNAME = "solution_rank_7.dat"
#FNAME = "solution_openmp.dat"
#FNAME = "solution_openmp_1D.dat"
#FNAME = "solution_openmp_1D_polus.dat"

def read_solution(fname):
    # Загружаем данные; np.genfromtxt пропускает пустые строки
    data = np.genfromtxt(fname)
    if data.size == 0:
        raise RuntimeError(f"No data read from {fname}")
    # Убедимся, что форма корректная
    if data.ndim == 1:
        if data.shape[0] != 3:
            raise RuntimeError("Ожидались трёхколоночные данные (x y w).")
        data = data.reshape((1,3))
    x = data[:,0]
    y = data[:,1]
    w = data[:,2]
    return x, y, w

def grid_from_points(x, y, z):
    # уникальные координаты (сортируются)
    xu = np.unique(x)
    yu = np.unique(y)
    nx = xu.size
    ny = yu.size

    # создаём заполненную NaN матрицу (размер ny x nx: строки - y, столбцы - x)
    Z = np.full((ny, nx), np.nan)

    # индексы быстрым способом через searchsorted (корректно, тк xu/yu отсортированы)
    xi = np.searchsorted(xu, x)
    yi = np.searchsorted(yu, y)

    # Заполняем матрицу
    for xv, yv, zv, ix, iy in zip(x, y, z, xi, yi):
        # Защита на случай числовых погрешностей: проверяем совпадение
        if not np.isclose(xu[ix], xv):
            # попробуем исправить (поблизости)
            ix = np.argmin(np.abs(xu - xv))
        if not np.isclose(yu[iy], yv):
            iy = np.argmin(np.abs(yu - yv))
        Z[iy, ix] = zv

    # Проверка на пропуски
    if np.isnan(Z).any():
        print("Warning: в восстановленной сетке есть NaN (возможно неравномерная/пробельная сетка).")
    X, Y = np.meshgrid(xu, yu)  # X.shape == (ny, nx)
    return X, Y, Z

def plot_all(X, Y, Z):
    fig = plt.figure(figsize=(14,6))

    # Контурная карта
    ax1 = fig.add_subplot(1,2,1)
    # Уберём NaN-ячейки при вычислении уровней
    vmin = np.nanmin(Z)
    vmax = np.nanmax(Z)
    #cf = ax1.contourf(X, Y, Z, levels=50)
    cf = ax1.pcolormesh(X, Y, Z, cmap='viridis', shading='nearest')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Contourf of solution w(x,y)')
    fig.colorbar(cf, ax=ax1)

    # 3D поверхность
    ax2 = fig.add_subplot(1,2,2, projection='3d')
    # Для визуализации используем поверхность (может быть медленно для очень больших сеток)
    # Преобразуем NaN -> 0 для отрисовки (остатки NaN можно маскировать при необходимости)
    Zplot = np.nan_to_num(Z, nan=0.0)
    ax2.plot_surface(X, Y, Zplot, rstride=1, cstride=1, linewidth=0, antialiased=True)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('w')
    ax2.set_title('3D surface of solution w(x,y)')

    plt.tight_layout()
    plt.show()

def main():
    x, y, w = read_solution(FNAME)
    X, Y, Z = grid_from_points(x, y, w)
    plot_all(X, Y, Z)

if __name__ == "__main__":
    main()
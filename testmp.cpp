#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <omp.h>

using namespace std;

const double A1 = 0.0, B1 = 3.0;
const double A2 = 0.0, B2 = 3.0;
const int M = 400, N = 600;
const double EPS = 1e-2;

double f(double x, double y) {
    return 1.0;
}

bool in_domain(double x, double y) {
    double y_top = -3 * x + 9;
    if (x < 0 || x > 3 || y < 0 || y > 3) return false;
    return (y <= y_top);
}

double k(double x, double y, double eps) {
    return in_domain(x, y) ? 1.0 : 1.0 / eps;
}

double F(double x, double y, double eps) {
    return in_domain(x, y) ? f(x, y) : 0.0;
}

int main() {
    double h1 = (B1 - A1) / M;
    double h2 = (B2 - A2) / N;
    double eps = max(h1,h2)*max(h1,h2);

    vector<vector<double>> w(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> Fij(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> r(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> z(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> p(M + 1, vector<double>(N + 1, 0.0));
    vector<vector<double>> Ap(M + 1, vector<double>(N + 1, 0.0));

    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            double x = A1 + i * h1;
            double y = A2 + j * h2;
            Fij[i][j] = F(x, y, eps);
        }

    auto applyA = [&](const vector<vector<double>>& v, vector<vector<double>>& Av) {
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                double xi = A1 + i * h1;
                double yj = A2 + j * h2;

                double kx1 = k(xi - 0.5*h1, yj, eps);
                double kx2 = k(xi + 0.5*h1, yj, eps);
                double ky1 = k(xi, yj - 0.5*h2, eps);
                double ky2 = k(xi, yj + 0.5*h2, eps);

                Av[i][j] = -(
                    (kx2*(v[i+1][j]-v[i][j]) - kx1*(v[i][j]-v[i-1][j])) / (h1*h1)
                    + (ky2*(v[i][j+1]-v[i][j]) - ky1*(v[i][j]-v[i][j-1])) / (h2*h2)
                );
            }
        }
    };

    auto normE = [&](const vector<vector<double>>& v) {
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) collapse(2)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                s += v[i][j]*v[i][j]*h1*h2;
        return sqrt(s);
    };

    auto applyPreconditioner = [&](const vector<vector<double>>& r,
                                   vector<vector<double>>& z) {
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                double xi = A1 + i*h1;
                double yj = A2 + j*h2;

                double ai = k(xi, yj, eps);
                double ai1 = k(xi + h1, yj, eps);
                double bi = k(xi, yj, eps);
                double bi1 = k(xi, yj + h2, eps);

                double Dii = (ai + ai1)/(h1*h1) + (bi + bi1)/(h2*h2);
                z[i][j] = r[i][j] / Dii;
            }
        }
    };

    applyA(w, Ap);

    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            r[i][j] = Fij[i][j] - Ap[i][j];

    applyPreconditioner(r, z);
    p = z;

    double t_start = omp_get_wtime();

    double rr_old = 0.0;
    #pragma omp parallel for reduction(+:rr_old) collapse(2)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            rr_old += r[i][j]*z[i][j];

    int max_iter = 10000;
    for (int iter = 0; iter < max_iter; ++iter) {
        applyA(p, Ap);

        double denom = 0.0;
        #pragma omp parallel for reduction(+:denom) collapse(2)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                denom += Ap[i][j]*p[i][j];

        double alpha = rr_old / denom;

        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                w[i][j] += alpha * p[i][j];
                r[i][j] -= alpha * Ap[i][j];
            }

        double norm_r = normE(r);
        if (norm_r < EPS) {
            cout << "Converged at iteration " << iter << ", ||r|| = " << norm_r << endl;
            break;
        }

        applyPreconditioner(r, z);

        double rr_new = 0.0;
        #pragma omp parallel for reduction(+:rr_new) collapse(2)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                rr_new += r[i][j]*z[i][j];

        double beta = rr_new / rr_old;
        rr_old = rr_new;

        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                p[i][j] = z[i][j] + beta*p[i][j];

        /*if (iter % 100 == 0)
            cout << "iter: " << iter << ", ||r|| = " << norm_r << "\n";*/
    }

    double t_end = omp_get_wtime();

    cout << "Computation time: " << (t_end - t_start) << " seconds" << endl;

    ofstream fout("solution_openmp.dat");
    for (int i = 0; i <= M; ++i) {
        double x = A1 + i*h1;
        for (int j = 0; j <= N; ++j) {
            double y = A2 + j*h2;
            fout << x << " " << y << " " << w[i][j] << "\n";
        }
        fout << "\n";
    }
    fout.close();

    cout << "Solution saved to solution_openmp.dat" << endl;
    return 0;
}

#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <omp.h>

using namespace std;

const double A1 = 0.0, B1 = 3.0;
const double A2 = 0.0, B2 = 3.0;
const int M = 400, N = 600;
const double EPS = 1e-2;

inline bool in_domain(double x, double y) {
    double y_top = -3 * x + 9;
    return (x >= 0 && x <= 3 && y >= 0 && y <= 3 && y <= y_top);
}

inline double f(double x, double y) {
    return 1.0;
}

int main() {
    double h1 = (B1 - A1) / M;
    double h2 = (B2 - A2) / N;
    const double k_out = 1e4;

    const int size = (M + 1) * (N + 1);

    vector<double> w(size, 0.0);
    vector<double> Fij(size, 0.0);
    vector<double> r(size, 0.0);
    vector<double> z(size, 0.0);
    vector<double> p(size, 0.0);
    vector<double> Ap(size, 0.0);
    vector<double> k_mat(size, 0.0);

    #pragma omp parallel for
    for (int i = 0; i <= M; ++i) {
        double x = A1 + i*h1;
        for (int j = 0; j <= N; ++j) {
            double y = A2 + j * h2;
            int idx = i * (N + 1) + j;
            k_mat[idx] = in_domain(x,y) ? 1.0 : k_out;
            Fij[idx] = in_domain(x,y) ? f(x,y) : 0.0;
        }
    }

    auto applyA = [&](const vector<double>& v, vector<double>& Av) {
        #pragma omp parallel for
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                int idx = i * (N + 1) + j;
                double x = A1 + i * h1;
                double y = A2 + j * h2;
                if (!in_domain(x,y)) {
                    Av[idx]=0.0; continue;
                }

                int idx_ip = (i + 1) * (N + 1 ) + j;
                int idx_im = (i - 1) * (N + 1) + j;
                int idx_jp = i * (N + 1) + (j + 1);
                int idx_jm = i * (N + 1) + (j - 1);

                double kx1 = k_mat[idx_im];
                double kx2 = k_mat[idx];
                double ky1 = k_mat[idx_jm];
                double ky2 = k_mat[idx];

                Av[idx] = -(
                    (kx2 * (v[idx_ip] - v[idx]) - kx1 * (v[idx] - v[idx_im])) / (h1 * h1)
                    + (ky2 * (v[idx_jp] - v[idx]) - ky1*(v[idx] - v[idx_jm])) / (h2 * h2)
                );
            }
        }
    };

    auto applyPreconditioner = [&](const vector<double>& r, vector<double>& z) {
        #pragma omp parallel for
        for (int i = 1; i < M; ++i) {
            for (int j = 1; j < N; ++j) {
                int idx = i*(N+1)+j;
                double x = A1 + i * h1;
                double y = A2 + j * h2;
                if (!in_domain(x,y)) {
                    z[idx]=0.0;
                    continue;
                }

                double ai = k_mat[idx];
                double ai1 = k_mat[(i + 1) * (N + 1) + j];
                double bi = k_mat[idx];
                double bi1 = k_mat[i * (N + 1) + (j + 1)];

                double Dii = (ai + ai1) / (h1 * h1) + (bi + bi1) / (h2 * h2);
                z[idx] = r[idx] / Dii;
            }
        }
    };

    applyA(w, Ap);

    #pragma omp parallel for
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            r[i * (N + 1) + j] = Fij[i * (N + 1) + j] - Ap[i * (N + 1) +j ];

    applyPreconditioner(r, z);
    p = z;

    double t_start = omp_get_wtime();

    double rr_old = 0.0;
    #pragma omp parallel for reduction(+:rr_old)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            rr_old += r[i * (N + 1) + j] * z[i * (N + 1) + j];

    int max_iter = 10000;
    for (int iter = 0; iter < max_iter; ++iter) {
        applyA(p, Ap);

        double denom = 0.0;
        #pragma omp parallel for reduction(+:denom)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                denom += Ap[i * (N + 1) + j] * p[i * (N + 1) + j];

        double alpha = rr_old/denom;

        #pragma omp parallel for
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                int idx = i * (N + 1) + j;
                w[idx] += alpha * p[idx];
                r[idx] -= alpha * Ap[idx];
            }

        double norm_r = 0.0;
        #pragma omp parallel for reduction(+:norm_r)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                norm_r += r[i * (N + 1) + j] * r[i * (N + 1) + j] * h1 * h2;
        norm_r = sqrt(norm_r);

        if (norm_r < EPS) {
            cout << "Converged at iteration " << iter << ", ||r|| = " << norm_r << endl;
            break;
        }

        applyPreconditioner(r, z);

        double rr_new = 0.0;
        #pragma omp parallel for reduction(+:rr_new)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j)
                rr_new += r[i * (N + 1) + j] * z[i * (N + 1) + j];

        double beta = rr_new/rr_old;
        rr_old = rr_new;

        #pragma omp parallel for
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                int idx = i * (N + 1) + j;
                p[idx] = z[idx] + beta * p[idx];
            }

        /*if (iter % 100 == 0)
            cout << "iter: " << iter << ", ||r|| = " << norm_r << "\n";*/
    }

    double t_end = omp_get_wtime();
    cout << "Computation time: " << (t_end - t_start) << " seconds" << endl;

    ofstream fout("solution_openmp_1D.dat");
    for (int i = 0; i <= M; ++i) {
        double x = A1 + i * h1;
        for (int j = 0; j <= N; ++j) {
            double y = A2 + j * h2;
            fout << x << " " << y << " " << w[i * (N + 1) + j] << "\n";
        }
        fout << "\n";
    }
    fout.close();
    cout << "Solution saved to solution_openmp_1D.dat" << endl;

    return 0;
}
#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <sstream>
#include <cstdlib>

using namespace std;

const double A1 = 0.0, B1 = 3.0;
const double A2 = 0.0, B2 = 3.0;
const double EPS = 1e-4;
const int M = 400;
const int N = 600;

inline bool in_domain(double x, double y) {
    return (x >= A1 - 1e-12 && x <= B1 + 1e-12 && 
            y >= A2 - 1e-12 && y <= B2 + 1e-12 && 
            y <= -3.0 * x + 9.0 + 1e-12);
}

inline bool is_boundary(double x, double y) {
    double tol = 1e-12;
    if (fabs(x - A1) < tol || fabs(x - B1) < tol || 
        fabs(y - A2) < tol || fabs(y - B2) < tol) {
        return true;
    }
    if (fabs(y - (-3.0 * x + 9.0)) < 1e-10) {
        return true;
    }
    return false;
}

inline double f_rhs(double x, double y) { 
    return 1.0; 
}

void choose_PxPy(int P, int &Px, int &Py) {
    int p = (int)sqrt(P);
    while (p > 0) { 
        if (P % p == 0) break; 
        --p; 
    }
    if (p == 0) { 
        Px = 1; 
        Py = P; 
    } else { 
        Px = p; 
        Py = P / p; 
    }
}

void distribute_counts(int total_nodes, int proc_count, int coord, 
                       int &local_count, int &start_index) {
    int base = total_nodes / proc_count;
    int rem = total_nodes % proc_count;
    if (coord < rem) { 
        local_count = base + 1; 
        start_index = coord * (base + 1); 
    } else { 
        local_count = base; 
        start_index = rem * (base + 1) + (coord - rem) * base; 
    }
}

inline int idx(int i, int j, int ny) { 
    return i * ny + j; 
}

void exchange_double_and_active(vector<double> &arr, vector<int> &act,
                               int nx_loc, int ny_loc, int nxw, int nyw,
                               int nbr_left, int nbr_right, int nbr_down, int nbr_up,
                               MPI_Comm cart_comm) {
    MPI_Status status;
    int i, j;
    
    if (nbr_left != MPI_PROC_NULL) {
        vector<double> send_d(ny_loc), recv_d(ny_loc);
        vector<int> send_a(ny_loc), recv_a(ny_loc);
        for (j = 1; j <= ny_loc; j++) { 
            send_d[j - 1] = arr[idx(1, j, nyw)]; 
            send_a[j - 1] = act[idx(1, j, nyw)]; 
        }
        MPI_Sendrecv(send_d.data(), ny_loc, MPI_DOUBLE, nbr_left, 0,
                     recv_d.data(), ny_loc, MPI_DOUBLE, nbr_left, 1,
                     cart_comm, &status);
        MPI_Sendrecv(send_a.data(), ny_loc, MPI_INT, nbr_left, 10,
                     recv_a.data(), ny_loc, MPI_INT, nbr_left, 11,
                     cart_comm, &status);
        for (j = 1; j <= ny_loc; j++) { 
            arr[idx(0, j, nyw)] = recv_d[j - 1]; 
            act[idx(0, j, nyw)] = recv_a[j - 1]; 
        }
    } else { 
        for (j = 1; j <= ny_loc; j++) { 
            arr[idx(0, j, nyw)] = 0.0; 
            act[idx(0, j, nyw)] = 0; 
        } 
    }

    if (nbr_right != MPI_PROC_NULL) {
        vector<double> send_d(ny_loc), recv_d(ny_loc);
        vector<int> send_a(ny_loc), recv_a(ny_loc);
        for (j = 1; j <= ny_loc; j++) { 
            send_d[j - 1] = arr[idx(nx_loc, j, nyw)]; 
            send_a[j - 1] = act[idx(nx_loc, j, nyw)]; 
        }
        MPI_Sendrecv(send_d.data(), ny_loc, MPI_DOUBLE, nbr_right, 1,
                     recv_d.data(), ny_loc, MPI_DOUBLE, nbr_right, 0,
                     cart_comm, &status);
        MPI_Sendrecv(send_a.data(), ny_loc, MPI_INT, nbr_right, 11,
                     recv_a.data(), ny_loc, MPI_INT, nbr_right, 10,
                     cart_comm, &status);
        for (j = 1; j <= ny_loc; j++) { 
            arr[idx(nx_loc + 1, j, nyw)] = recv_d[j - 1]; 
            act[idx(nx_loc + 1, j, nyw)] = recv_a[j - 1]; 
        }
    } else { 
        for (j = 1; j <= ny_loc; j++) { 
            arr[idx(nx_loc + 1, j, nyw)] = 0.0; 
            act[idx(nx_loc + 1, j, nyw)] = 0; 
        } 
    }

    if (nbr_down != MPI_PROC_NULL) {
        vector<double> send_d(nx_loc), recv_d(nx_loc);
        vector<int> send_a(nx_loc), recv_a(nx_loc);
        for (i = 1; i <= nx_loc; i++) { 
            send_d[i - 1] = arr[idx(i, 1, nyw)]; 
            send_a[i - 1] = act[idx(i, 1, nyw)]; 
        }
        MPI_Sendrecv(send_d.data(), nx_loc, MPI_DOUBLE, nbr_down, 2,
                     recv_d.data(), nx_loc, MPI_DOUBLE, nbr_down, 3,
                     cart_comm, &status);
        MPI_Sendrecv(send_a.data(), nx_loc, MPI_INT, nbr_down, 12,
                     recv_a.data(), nx_loc, MPI_INT, nbr_down, 13,
                     cart_comm, &status);
        for (i = 1; i <= nx_loc; i++) { 
            arr[idx(i, 0, nyw)] = recv_d[i - 1]; 
            act[idx(i, 0, nyw)] = recv_a[i - 1]; 
        }
    } else { 
        for (i = 1; i <= nx_loc; i++) { 
            arr[idx(i, 0, nyw)] = 0.0; 
            act[idx(i, 0, nyw)] = 0; 
        } 
    }

    if (nbr_up != MPI_PROC_NULL) {
        vector<double> send_d(nx_loc), recv_d(nx_loc);
        vector<int> send_a(nx_loc), recv_a(nx_loc);
        for (i = 1; i <= nx_loc; i++) { 
            send_d[i - 1] = arr[idx(i, ny_loc, nyw)]; 
            send_a[i - 1] = act[idx(i, ny_loc, nyw)]; 
        }
        MPI_Sendrecv(send_d.data(), nx_loc, MPI_DOUBLE, nbr_up, 3,
                     recv_d.data(), nx_loc, MPI_DOUBLE, nbr_up, 2,
                     cart_comm, &status);
        MPI_Sendrecv(send_a.data(), nx_loc, MPI_INT, nbr_up, 13,
                     recv_a.data(), nx_loc, MPI_INT, nbr_up, 12,
                     cart_comm, &status);
        for (i = 1; i <= nx_loc; i++) { 
            arr[idx(i, ny_loc + 1, nyw)] = recv_d[i - 1]; 
            act[idx(i, ny_loc + 1, nyw)] = recv_a[i - 1]; 
        }
    } else { 
        for (i = 1; i <= nx_loc; i++) { 
            arr[idx(i, ny_loc + 1, nyw)] = 0.0; 
            act[idx(i, ny_loc + 1, nyw)] = 0; 
        } 
    }
}

void applyA_local(int nx_loc, int ny_loc, int nxw, int nyw, double h1, double h2,
                  vector<double> &v, vector<double> &Av, vector<int> &active) {
    int i, j;
    for (i = 1; i <= nx_loc; i++) {
        for (j = 1; j <= ny_loc; j++) {
            int id = idx(i, j, nyw);
            if (!active[id]) { 
                Av[id] = 0.0; 
                continue; 
            }
            int id_ip = idx(i + 1, j, nyw), id_im = idx(i - 1, j, nyw);
            int id_jp = idx(i, j + 1, nyw), id_jm = idx(i, j - 1, nyw);
            double vip = v[id_ip], vim = v[id_im], vjp = v[id_jp], vjm = v[id_jm];
            Av[id] = -((vip - v[id]) / (h1 * h1) - (v[id] - vim) / (h1 * h1) +
                      (vjp - v[id]) / (h2 * h2) - (v[id] - vjm) / (h2 * h2));
        }
    }
}

void applyPreconditioner_local(int nx_loc, int ny_loc, int nxw, int nyw, double h1, double h2,
                               vector<double> &rvec, vector<double> &zvec, vector<int> &active) {
    int i, j;
    double diag = 2.0 / (h1 * h1) + 2.0 / (h2 * h2);
    for (i = 1; i <= nx_loc; i++) {
        for (j = 1; j <= ny_loc; j++) {
            int id = idx(i, j, nyw);
            if (!active[id]) { 
                zvec[id] = 0.0; 
                continue; 
            }
            zvec[id] = rvec[id] / diag;
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, P; 
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); 
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int Px = 0, Py = 0;
    if (argc >= 3) { 
        Px = atoi(argv[1]); 
        Py = atoi(argv[2]);
        if (Px <= 0 || Py <= 0 || Px * Py != P) { 
            if (rank == 0) cerr << "Invalid Px Py\n"; 
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    } else {
        choose_PxPy(P, Px, Py);
    }

    int dims[2] = {Px, Py}, periods[2] = {0, 0};
    MPI_Comm cart_comm; 
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);
    int coords[2]; 
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int coord_x = coords[0], coord_y = coords[1];
    int nbr_left, nbr_right, nbr_down, nbr_up;
    MPI_Cart_shift(cart_comm, 0, 1, &nbr_left, &nbr_right);
    MPI_Cart_shift(cart_comm, 1, 1, &nbr_down, &nbr_up);

    double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    int Nx_global = M + 1, Ny_global = N + 1;
    int nx_loc, ny_loc, start_i, start_j;
    distribute_counts(Nx_global, Px, coord_x, nx_loc, start_i);
    distribute_counts(Ny_global, Py, coord_y, ny_loc, start_j);

    int nxw = nx_loc + 2, nyw = ny_loc + 2, local_size = nxw * nyw;
    vector<double> w(local_size, 0.0), F(local_size, 0.0), r(local_size, 0.0),
                   z(local_size, 0.0), p(local_size, 0.0), Ap(local_size, 0.0);
    vector<int> active(local_size, 0);

    int i, j;
    for (i = 1; i <= nx_loc; i++) {
        int ig = start_i + (i - 1);
        double x = A1 + ig * h1;
        for (j = 1; j <= ny_loc; j++) {
            int jg = start_j + (j - 1);
            double y = A2 + jg * h2;
            int id = idx(i, j, nyw);
            if (in_domain(x, y)) { 
                active[id] = 1; 
                F[id] = f_rhs(x, y); 
            }
            if (is_boundary(x, y)) { 
                w[id] = 0.0; 
                active[id] = 0; 
                F[id] = 0.0; 
            }
        }
    }

    exchange_double_and_active(w, active, nx_loc, ny_loc, nxw, nyw, 
                              nbr_left, nbr_right, nbr_down, nbr_up, cart_comm);
    applyA_local(nx_loc, ny_loc, nxw, nyw, h1, h2, w, Ap, active);
    for (i = 1; i <= nx_loc; i++) {
        for (j = 1; j <= ny_loc; j++) {
            int id = idx(i, j, nyw); 
            r[id] = active[id] ? F[id] - Ap[id] : 0.0;
        }
    }
    applyPreconditioner_local(nx_loc, ny_loc, nxw, nyw, h1, h2, r, z, active);
    for (i = 0; i < local_size; i++) {
        p[i] = z[i];
    }

    double rr_local = 0.0, rr_old;
    for (i = 1; i <= nx_loc; i++) {
        for (j = 1; j <= ny_loc; j++) { 
            int id = idx(i, j, nyw); 
            rr_local += r[id] * z[id]; 
        }
    }
    MPI_Allreduce(&rr_local, &rr_old, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

    double t_start = MPI_Wtime();
    int max_iter = 10000;
    for (int iter = 0; iter < max_iter; iter++) {
        exchange_double_and_active(p, active, nx_loc, ny_loc, nxw, nyw, 
                                  nbr_left, nbr_right, nbr_down, nbr_up, cart_comm);
        applyA_local(nx_loc, ny_loc, nxw, nyw, h1, h2, p, Ap, active);

        double denom_local = 0.0, denom, alpha;
        for (i = 1; i <= nx_loc; i++) {
            for (j = 1; j <= ny_loc; j++) { 
                int id = idx(i, j, nyw); 
                denom_local += Ap[id] * p[id]; 
            }
        }
        MPI_Allreduce(&denom_local, &denom, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        alpha = (denom != 0.0) ? rr_old / denom : 0.0;

        for (i = 1; i <= nx_loc; i++) {
            for (j = 1; j <= ny_loc; j++) { 
                int id = idx(i, j, nyw); 
                w[id] += alpha * p[id]; 
                r[id] -= alpha * Ap[id]; 
            }
        }

        double normr_local = 0.0, normr;
        for (i = 1; i <= nx_loc; i++) {
            for (j = 1; j <= ny_loc; j++) { 
                int id = idx(i, j, nyw); 
                normr_local += r[id] * r[id] * h1 * h2; 
            }
        }
        MPI_Allreduce(&normr_local, &normr, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        normr = sqrt(normr);
        if (normr < EPS) { 
            if (rank == 0) cout << "Converged at iter " << iter << ", ||r||=" << normr << "\n"; 
            break; 
        }

        applyPreconditioner_local(nx_loc, ny_loc, nxw, nyw, h1, h2, r, z, active);

        double rr_new_local = 0.0, rr_new, beta;
        for (i = 1; i <= nx_loc; i++) {
            for (j = 1; j <= ny_loc; j++) { 
                int id = idx(i, j, nyw); 
                rr_new_local += r[id] * z[id]; 
            }
        }
        MPI_Allreduce(&rr_new_local, &rr_new, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        beta = (rr_old != 0.0) ? rr_new / rr_old : 0.0; 
        rr_old = rr_new;
        for (i = 1; i <= nx_loc; i++) {
            for (j = 1; j <= ny_loc; j++) { 
                int id = idx(i, j, nyw); 
                p[id] = z[id] + beta * p[id]; 
            }
        }
    }
    double t_end = MPI_Wtime();
    if (rank == 0) cout << "Time=" << t_end - t_start << " s\n";

    ostringstream fname;
    fname << "solution_rank_" << rank << ".dat";
    ofstream fout(fname.str().c_str());
    for (i = 1; i <= nx_loc; i++) {
        int ig = start_i + (i - 1);
        double x = A1 + ig * h1;
        for (j = 1; j <= ny_loc; j++) {
            int jg = start_j + (j - 1);
            double y = A2 + jg * h2;
            int id = idx(i, j, nyw);
            fout << x << " " << y << " " << w[id] << "\n";
        }
        fout << "\n";
    }
    fout.close();

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
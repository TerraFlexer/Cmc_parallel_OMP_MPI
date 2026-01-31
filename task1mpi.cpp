#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <cassert>
#include <algorithm>

using namespace std;

const double A1 = 0.0, B1 = 3.0;
const double A2 = 0.0, B2 = 3.0;
const int M = 40, N = 40;
const double EPS = 1e-2;
const double k_out = 1e4;

inline bool in_domain(double x, double y) {
    double y_top = -3 * x + 9;
    return (x >= 0 && x <= 3 && y >= 0 && y <= 3 && y <= y_top);
}
inline double f_rhs(double x, double y) { return 1.0; }

void split_indices(int total_nodes, int parts,
                   vector<int>& counts, vector<int>& starts) {
    counts.assign(parts, 0);
    starts.assign(parts, 0);
    int base = total_nodes / parts;
    int rem = total_nodes % parts;
    for (int r = 0; r < parts; ++r) {
        counts[r] = base + (r < rem ? 1 : 0);
    }
    starts[0] = 0;
    for (int r = 1; r < parts; ++r) starts[r] = starts[r-1] + counts[r-1];
}

void choose_2d_dims(int P, int global_nx_nodes, int global_ny_nodes, int &px, int &py) {
    int best_px=1, best_py=P;
    double best_score = 1e100;
    for (int a=1; a<=P; ++a) {
        if (P % a != 0) continue;
        int b = P / a;
        double avg_nx = double(global_nx_nodes) / a;
        double avg_ny = double(global_ny_nodes) / b;
        double ratio = avg_nx / avg_ny;
        double penalty = 0.0;
        if (ratio < 0.5) penalty += (0.5 - ratio) * 10;
        if (ratio > 2.0) penalty += (ratio - 2.0) * 10;
        double score = fabs(log(avg_nx) - log(avg_ny)) + penalty;
        if (score < best_score) { best_score = score; best_px=a; best_py=b; }
    }
    px = best_px; py = best_py;
}

inline int idx_local(int ii, int jj, int ny_local_with_ghost) {
    return ii * ny_local_with_ghost + jj;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    double h1 = (B1 - A1) / M;
    double h2 = (B2 - A2) / N;
    int global_nx = M + 1;
    int global_ny = N + 1;

    int px, py;
    choose_2d_dims(P, global_nx, global_ny, px, py);
    if (px * py != P) {
        int dims[2] = {0,0};
        MPI_Dims_create(P, 2, dims);
        px = dims[0]; py = dims[1];
    }

    int dims[2] = {px, py};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    int coords[2];
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    int coord_x = coords[0];
    int coord_y = coords[1];

    vector<int> counts_x, starts_x, counts_y, starts_y;
    split_indices(global_nx, px, counts_x, starts_x);
    split_indices(global_ny, py, counts_y, starts_y);

    int nx_local_nodes = counts_x[coord_x];
    int ny_local_nodes = counts_y[coord_y];
    int i_start = starts_x[coord_x];
    int j_start = starts_y[coord_y];
    int ni = nx_local_nodes;
    int nj = ny_local_nodes;
    int nig = ni + 2;
    int njg = nj + 2;

    vector<double> w_local(nig * njg, 0.0);
    vector<double> F_local(nig * njg, 0.0);
    vector<double> r_local(nig * njg, 0.0);
    vector<double> z_local(nig * njg, 0.0);
    vector<double> p_local(nig * njg, 0.0);
    vector<double> Ap_local(nig * njg, 0.0);
    vector<double> k_local(nig * njg, 0.0);

    for (int ii = 1; ii <= ni; ++ii) {
        for (int jj = 1; jj <= nj; ++jj) {
            int gi = i_start + (ii-1);
            int gj = j_start + (jj-1);
            double x = A1 + gi * h1;
            double y = A2 + gj * h2;
            int id = idx_local(ii,jj,njg);
            if (in_domain(x,y)) {
                k_local[id] = 1.0;
                F_local[id] = f_rhs(x,y);
            } else {
                k_local[id] = k_out;
                F_local[id] = 0.0;
            }
            if (gi==0 || gi==M || gj==0 || gj==N) {
                w_local[id] = 0.0;
                F_local[id] = 0.0;
            }
        }
    }

    int nbr_left, nbr_right, nbr_up, nbr_down;
    auto coord_to_rank = [&](int cx, int cy)->int{
        if (cx < 0 || cx >= px || cy < 0 || cy >= py) return MPI_PROC_NULL;
        int r;
        int c[2] = {cx, cy};
        MPI_Cart_rank(cart_comm, c, &r);
        return r;
    };
    nbr_left  = coord_to_rank(coord_x-1, coord_y);
    nbr_right = coord_to_rank(coord_x+1, coord_y);
    nbr_up    = coord_to_rank(coord_x, coord_y-1);
    nbr_down  = coord_to_rank(coord_x, coord_y+1);

    vector<double> send_left(nj), recv_left(nj);
    vector<double> send_right(nj), recv_right(nj);
    vector<double> send_up(ni),   recv_up(ni);
    vector<double> send_down(ni), recv_down(ni);

    auto exchange_halos = [&]() {
        MPI_Request reqs[8];
        int reqcnt = 0;
        if (nbr_left != MPI_PROC_NULL) {
            for (int jj=0; jj < nj; ++jj) send_left[jj] = w_local[idx_local(1, 1+jj, njg)];
            MPI_Irecv(recv_left.data(), nj, MPI_DOUBLE, nbr_left, 0, cart_comm, &reqs[reqcnt++]);
            MPI_Isend(send_left.data(), nj, MPI_DOUBLE, nbr_left, 1, cart_comm, &reqs[reqcnt++]);
        }
        if (nbr_right != MPI_PROC_NULL) {
            for (int jj=0; jj < nj; ++jj) send_right[jj] = w_local[idx_local(ni, 1+jj, njg)];
            MPI_Irecv(recv_right.data(), nj, MPI_DOUBLE, nbr_right, 1, cart_comm, &reqs[reqcnt++]);
            MPI_Isend(send_right.data(), nj, MPI_DOUBLE, nbr_right, 0, cart_comm, &reqs[reqcnt++]);
        }
        if (nbr_up != MPI_PROC_NULL) {
            for (int ii=0; ii < ni; ++ii) send_up[ii] = w_local[idx_local(1+ii, 1, njg)];
            MPI_Irecv(recv_up.data(), ni, MPI_DOUBLE, nbr_up, 2, cart_comm, &reqs[reqcnt++]);
            MPI_Isend(send_up.data(), ni, MPI_DOUBLE, nbr_up, 3, cart_comm, &reqs[reqcnt++]);
        }
        if (nbr_down != MPI_PROC_NULL) {
            for (int ii=0; ii < ni; ++ii) send_down[ii] = w_local[idx_local(1+ii, nj, njg)];
            MPI_Irecv(recv_down.data(), ni, MPI_DOUBLE, nbr_down, 3, cart_comm, &reqs[reqcnt++]);
            MPI_Isend(send_down.data(), ni, MPI_DOUBLE, nbr_down, 2, cart_comm, &reqs[reqcnt++]);
        }

        if (reqcnt>0) MPI_Waitall(reqcnt, reqs, MPI_STATUSES_IGNORE);

        for (int jj=0; jj < nj; ++jj) {
            w_local[idx_local(0,1+jj,njg)] = (nbr_left != MPI_PROC_NULL) ? recv_left[jj] : 0.0;
            w_local[idx_local(ni+1,1+jj,njg)] = (nbr_right != MPI_PROC_NULL) ? recv_right[jj] : 0.0;
        }
        for (int ii=0; ii < ni; ++ii) {
            w_local[idx_local(1+ii,0,njg)] = (nbr_up != MPI_PROC_NULL) ? recv_up[ii] : 0.0;
            w_local[idx_local(1+ii,nj+1,njg)] = (nbr_down != MPI_PROC_NULL) ? recv_down[ii] : 0.0;
        }
    };

    auto applyA_local = [&](const vector<double>& v, vector<double>& Av){
        for (int ii = 1; ii <= ni; ++ii) {
            for (int jj = 1; jj <= nj; ++jj) {
                int gi = i_start + (ii-1);
                int gj = j_start + (jj-1);
                int idx = idx_local(ii,jj,njg);
                double x = A1 + gi * h1;
                double y = A2 + gj * h2;
                if (!in_domain(x,y)) { Av[idx] = 0.0; continue; }

                int idx_ip = idx_local(ii+1, jj, njg);
                int idx_im = idx_local(ii-1, jj, njg);
                int idx_jp = idx_local(ii, jj+1, njg);
                int idx_jm = idx_local(ii, jj-1, njg);

                double kx1 = k_local[idx_im];
                double kx2 = k_local[idx];
                double ky1 = k_local[idx_jm];
                double ky2 = k_local[idx];

                Av[idx] = -(
                    (kx2 * (v[idx_ip] - v[idx]) - kx1 * (v[idx] - v[idx_im])) / (h1 * h1)
                    + (ky2 * (v[idx_jp] - v[idx]) - ky1*(v[idx] - v[idx_jm])) / (h2 * h2)
                );
            }
        }
    };

    auto applyPreconditioner_local = [&](const vector<double>& r, vector<double>& z) {
        for (int ii = 1; ii <= ni; ++ii) {
            for (int jj = 1; jj <= nj; ++jj) {
                int gi = i_start + (ii-1);
                int gj = j_start + (jj-1);
                int idx = idx_local(ii,jj,njg);
                double x = A1 + gi * h1;
                double y = A2 + gj * h2;
                if (!in_domain(x,y)) { z[idx] = 0.0; continue; }

                double ai = k_local[idx];
                double ai1 = (ii < ni) ? k_local[idx_local(ii+1,jj,njg)] : ((i_start + (ii-1)+1 <= M) ? 1.0 : k_out);
                double bi = k_local[idx];
                double bi1 = (jj < nj) ? k_local[idx_local(ii,jj+1,njg)] : ((j_start + (jj-1)+1 <= N) ? 1.0 : k_out);

                double Dii = (ai + ai1) / (h1 * h1) + (bi + bi1) / (h2 * h2);
                z[idx] = (Dii == 0.0) ? 0.0 : r[idx] / Dii;
            }
        }
    };

    exchange_halos();
    applyA_local(w_local, Ap_local);
    for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
        int idx = idx_local(ii,jj,njg);
        r_local[idx] = F_local[idx] - Ap_local[idx];
    }
    applyPreconditioner_local(r_local, z_local);
    p_local = z_local;

    double rr_old_local = 0.0;
    for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
        int idx = idx_local(ii,jj,njg);
        rr_old_local += r_local[idx] * z_local[idx];
    }
    double rr_old;
    MPI_Allreduce(&rr_old_local, &rr_old, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

    int max_iter = 10000;
    double t_start = MPI_Wtime();
    for (int iter=0; iter < max_iter; ++iter) {
        vector<double> p_for_halo = w_local;
        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj)
            p_for_halo[idx_local(ii,jj,njg)] = p_local[idx_local(ii,jj,njg)];
        vector<double> backup_w = w_local;
        w_local = p_for_halo;
        exchange_halos();
        applyA_local(w_local, Ap_local);
        w_local = backup_w;

        double denom_local=0.0;
        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
            int idx = idx_local(ii,jj,njg);
            denom_local += Ap_local[idx] * p_local[idx];
        }
        double denom;
        MPI_Allreduce(&denom_local, &denom, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        if (denom == 0.0) { if (rank==0) cout<<"denom=0, stopping\n"; break; }

        double alpha = rr_old / denom;

        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
            int idx = idx_local(ii,jj,njg);
            w_local[idx] += alpha * p_local[idx];
            r_local[idx] -= alpha * Ap_local[idx];
        }

        double norm_r_loc = 0.0;
        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
            int idx = idx_local(ii,jj,njg);
            norm_r_loc += r_local[idx] * r_local[idx] * h1 * h2;
        }
        double norm_r;
        MPI_Allreduce(&norm_r_loc, &norm_r, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        norm_r = sqrt(norm_r);

        if (norm_r < EPS) {
            if (rank==0) cout << "Converged at iter " << iter << ", ||r||=" << norm_r << "\n";
            break;
        }

        applyPreconditioner_local(r_local, z_local);

        double rr_new_loc = 0.0;
        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
            int idx = idx_local(ii,jj,njg);
            rr_new_loc += r_local[idx] * z_local[idx];
        }
        double rr_new;
        MPI_Allreduce(&rr_new_loc, &rr_new, 1, MPI_DOUBLE, MPI_SUM, cart_comm);

        double beta = rr_new / rr_old;
        rr_old = rr_new;

        for (int ii=1; ii<=ni; ++ii) for (int jj=1; jj<=nj; ++jj) {
            int idx = idx_local(ii,jj,njg);
            p_local[idx] = z_local[idx] + beta * p_local[idx];
        }

        if (iter % 200 == 0 && rank==0) {
            cout << "iter="<<iter<<", ||r||="<<norm_r<<"\n";
        }
    }

    double t_end = MPI_Wtime();
    if (rank==0) cout << "Computation time (wall): " << (t_end - t_start) << " s (P="<<P<<", px="<<px<<", py="<<py<<")\n";

    // Gather local blocks
    int local_payload = ni * nj;
    vector<double> sendbuf(local_payload);
    for (int ii=1; ii<=ni; ++ii)
        for (int jj=1; jj<=nj; ++jj)
            sendbuf[(ii-1)*nj + (jj-1)] = w_local[idx_local(ii,jj,njg)];

    if (rank == 0) {
        vector<double> global_w(global_nx * global_ny, 0.0);
        for (int ii=0; ii<ni; ++ii)
            for (int jj=0; jj<nj; ++jj) {
                int gi = i_start + ii;
                int gj = j_start + jj;
                global_w[gi * global_ny + gj] = sendbuf[ii*nj + jj];
            }
        for (int r=1; r<P; ++r) {
            MPI_Status st;
            int sender_coords[2];
            MPI_Cart_coords(cart_comm, r, 2, sender_coords);
            int sx = sender_coords[0], sy = sender_coords[1];
            int s_i_start = starts_x[sx], s_j_start = starts_y[sy];
            int s_ni = counts_x[sx], s_nj = counts_y[sy];
            vector<double> recvbuf(s_ni * s_nj);
            MPI_Recv(recvbuf.data(), s_ni*s_nj, MPI_DOUBLE, r, 55, cart_comm, &st);
            for (int ii=0; ii<s_ni; ++ii)
                for (int jj=0; jj<s_nj; ++jj) {
                    int gi = s_i_start + ii;
                    int gj = s_j_start + jj;
                    global_w[gi * global_ny + gj] = recvbuf[ii*s_nj + jj];
                }
        }
        ofstream fout("solution_mpi.dat");
        for (int gi=0; gi<global_nx; ++gi) {
            double x = A1 + gi * h1;
            for (int gj=0; gj<global_ny; ++gj) {
                double y = A2 + gj * h2;
                fout << x << " " << y << " " << global_w[gi*global_ny + gj] << "\n";
            }
            fout << "\n";
        }
        fout.close();
        cout << "Solution saved to solution_mpi.dat\n";
    } else {
        MPI_Send(sendbuf.data(), local_payload, MPI_DOUBLE, 0, 55, cart_comm);
    }

    MPI_Finalize();
    return 0;
}

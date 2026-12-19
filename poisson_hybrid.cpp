#include <mpi.h>
#ifdef __linux__
#include <sched.h>
#include <cstdio>
#endif
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

// Индекс i соответствует x, j — y.
using Grid = std::vector<std::vector<double>>;
using Field = std::vector<Grid>;
const double delta = 1e-5;
double communication_seconds = 0.0;
double apply_seconds = 0.0;
double dot_seconds = 0.0;
double restart_seconds = 0.0;
double update_seconds = 0.0;
double direction_seconds = 0.0;
double alloc_seconds = 0.0, coeff_seconds = 0.0, wait_seconds = 0.0;
double check_seconds = 0.0, residual_seconds = 0.0;

struct Block { int i0, i1, j0, j1; };
struct Border {
    std::vector<double> down_send, up_send, down_recv, up_recv;
};
struct Result {
    Field w;
    int iterations, restarts;
    double initialization_seconds, solve_seconds;
};

// Блок b принадлежит процессу b % P. Блоков может быть больше, чем процессов.
std::vector<Block> partition(int M, int N, int P, int& px, int& py) {
    const int nx = M - 1, ny = N - 1;
    px = py = 1;
    while (true) {
        const int min_x = nx / px, max_x = (nx + px - 1) / px;
        const int min_y = ny / py, max_y = (ny + py - 1) / py;
        if (max_x > 2 * min_y) ++px;
        else if (max_y > 2 * min_x) ++py;
        else if (px * py >= P) break;
        else if (max_x >= max_y && px < nx) ++px;
        else ++py;
    }
    std::vector<Block> blocks;
    for (int by = 0; by < py; ++by)
        for (int bx = 0; bx < px; ++bx)
            blocks.push_back({1 + int(1LL * bx * nx / px), int(1LL * (bx + 1) * nx / px),
                              1 + int(1LL * by * ny / py), int(1LL * (by + 1) * ny / py)});
    return blocks;
}

// Суммируем только собственные узлы, без добавленных строк соседей.
double dot(const Field& u, const Field& v, double area, int threads) {
    const double compute_start = MPI_Wtime();
    double local = 0, total = 0;
    for (std::size_t b = 0; b < u.size(); ++b) {
        const int nx = static_cast<int>(u[b].size()) - 2;
        const int ny = static_cast<int>(u[b][0].size()) - 2;
        #pragma omp parallel for collapse(2) num_threads(threads) schedule(static) reduction(+:local)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                local += u[b][i][j] * v[b][i][j];
    }
    dot_seconds += MPI_Wtime() - compute_start;
    const double communication_start = MPI_Wtime();
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    communication_seconds += MPI_Wtime() - communication_start;
    return area * total;
}

// Обмен крайними значениями. Внешние добавленные строки остаются нулевыми.
void exchange(Field& v, std::vector<Border>& border,
              const std::vector<Block>& blocks, int px, int rank, int P) {
    const int count = static_cast<int>(blocks.size());
    std::vector<MPI_Request> requests(8 * v.size());
    const double communication_start = MPI_Wtime();
    for (std::size_t a = 0; a < v.size(); ++a) {
        const int b = rank + static_cast<int>(a) * P;
        const int nx = blocks[b].i1 - blocks[b].i0 + 1;
        const int ny = blocks[b].j1 - blocks[b].j0 + 1;
        const int left  = b % px > 0      ? (b - 1) % P  : MPI_PROC_NULL;
        const int right = b % px + 1 < px ? (b + 1) % P  : MPI_PROC_NULL;
        const int down  = b >= px         ? (b - px) % P : MPI_PROC_NULL;
        const int up    = b + px < count  ? (b + px) % P : MPI_PROC_NULL;
        Border& e = border[a];
        for (int i = 1; i <= nx; ++i) {
            e.down_send[i-1] = v[a][i][1];
            e.up_send[i-1] = v[a][i][ny];
        }
        MPI_Request* q = requests.data() + 8*a;
        MPI_Irecv(&v[a][0][1],    ny, MPI_DOUBLE, left,  1, MPI_COMM_WORLD, q);
        MPI_Irecv(&v[a][nx+1][1], ny, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, q+1);
        MPI_Irecv(e.down_recv.data(), nx, MPI_DOUBLE, down, 3, MPI_COMM_WORLD, q+2);
        MPI_Irecv(e.up_recv.data(),   nx, MPI_DOUBLE, up,   2, MPI_COMM_WORLD, q+3);
        MPI_Isend(&v[a][1][1],  ny, MPI_DOUBLE, left,  0, MPI_COMM_WORLD, q+4);
        MPI_Isend(&v[a][nx][1], ny, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, q+5);
        MPI_Isend(e.down_send.data(), nx, MPI_DOUBLE, down, 2, MPI_COMM_WORLD, q+6);
        MPI_Isend(e.up_send.data(),   nx, MPI_DOUBLE, up,   3, MPI_COMM_WORLD, q+7);
    }
    const double wait_start = MPI_Wtime();
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    wait_seconds += MPI_Wtime() - wait_start;
    communication_seconds += MPI_Wtime() - communication_start;
    for (std::size_t a = 0; a < v.size(); ++a) {
        const int nx = static_cast<int>(v[a].size()) - 2;
        const int ny = static_cast<int>(v[a][0].size()) - 2;
        for (int i = 1; i <= nx; ++i) {
            v[a][i][0] = border[a].down_recv[i-1];
            v[a][i][ny+1] = border[a].up_recv[i-1];
        }
    }
}

void apply_A(Field& v, Field& Av, const Field& d, double cx, double cy,
             std::vector<Border>& border, const std::vector<Block>& blocks,
             int px, int rank, int P, int threads) {
    exchange(v, border, blocks, px, rank, P);
    const double start = MPI_Wtime();
    for (std::size_t b = 0; b < v.size(); ++b) {
        const int nx = static_cast<int>(v[b].size()) - 2;
        const int ny = static_cast<int>(v[b][0].size()) - 2;
        #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                Av[b][i][j] = d[b][i][j] * v[b][i][j]
                    - cx * (v[b][i-1][j] + v[b][i+1][j])
                    - cy * (v[b][i][j-1] + v[b][i][j+1]);
    }
    apply_seconds += MPI_Wtime() - start;
}

Result solve(int M, int N, int rank, int P, const std::vector<Block>& blocks,
             int px, int threads, int steps) {
    apply_seconds = 0.0;
    dot_seconds = 0.0;
    restart_seconds = 0.0;
    update_seconds = 0.0;
    direction_seconds = 0.0;
    const double initialization_start = MPI_Wtime();
    const int unknowns = (M - 1) * (N - 1);
    const double hx = 2.0 / M, hy = 2.0 / N;
    const double area = hx * hy;
    const double cx = 1 / (hx*hx), cy = 1 / (hy*hy);
    const double h = std::max(hx, hy), epsilon = h*h;
    const double alloc_start = MPI_Wtime();
    Field w;
    std::vector<Border> border;
    for (int b = rank; b < static_cast<int>(blocks.size()); b += P) {
        const int nx = blocks[b].i1 - blocks[b].i0 + 1;
        const int ny = blocks[b].j1 - blocks[b].j0 + 1;
        w.push_back(Grid(nx + 2, std::vector<double>(ny + 2, 0.0)));
        const std::vector<double> edge(nx, 0.0);
        border.push_back({edge, edge, edge, edge});
    }
    Field d = w, B = w, r = w, z = w, p = w, Ap = w;

    const double coeff_start = MPI_Wtime();
    alloc_seconds = coeff_start - alloc_start;
    for (std::size_t a = 0; a < w.size(); ++a) {
        const Block& block = blocks[rank + static_cast<int>(a)*P];
        const int nx = block.i1 - block.i0 + 1;
        const int ny = block.j1 - block.j0 + 1;
        #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                const int gi = block.i0 + i - 1, gj = block.j0 + j - 1;
                const double x = (2.0*gi - M)/M, y = (2.0*gj - N)/N;
                const double dx = std::min(hx, std::max(0.0, x + hx/2));
                const double dy = std::min(hy, std::max(0.0, y + hy/2));
                const double S = area - dx*dy;
                const double F = S / area;
                const double Q = (area - S) / (area * epsilon*epsilon);
                d[a][i][j] = 2*cx + 2*cy + Q;
                B[a][i][j] = F + Q * std::sin(x + y);
                if (gi == 1)     B[a][i][j] += cx * std::sin(-1 + y);
                if (gi == M - 1) B[a][i][j] += cx * std::sin( 1 + y);
                if (gj == 1)     B[a][i][j] += cy * std::sin(x - 1);
                if (gj == N - 1) B[a][i][j] += cy * std::sin(x + 1);
            }
        }
    }

    coeff_seconds = MPI_Wtime() - coeff_start;
    const double initialization_local = MPI_Wtime() - initialization_start;
    double initialization_seconds = 0.0;
    MPI_Allreduce(&initialization_local, &initialization_seconds, 1,
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    communication_seconds = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    double rho = 0;
    int restarts = 0;
    bool restart = true;
    for (int k = 1; k <= unknowns; ++k) {
        if (restart) {
            apply_A(w, Ap, d, cx, cy, border, blocks, px, rank, P, threads);
            const double restart_start = MPI_Wtime();
            for (std::size_t b = 0; b < w.size(); ++b) {
                const int nx = static_cast<int>(w[b].size()) - 2;
                const int ny = static_cast<int>(w[b][0].size()) - 2;
                #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
                for (int i = 1; i <= nx; ++i)
                    for (int j = 1; j <= ny; ++j) {
                        r[b][i][j] = B[b][i][j] - Ap[b][i][j];
                        z[b][i][j] = r[b][i][j] / d[b][i][j];
                        p[b][i][j] = z[b][i][j];
                    }
            }
            restart_seconds += MPI_Wtime() - restart_start;
            rho = dot(z, r, area, threads);
            restart = false;
        }
        apply_A(p, Ap, d, cx, cy, border, blocks, px, rank, P, threads);
        const double denominator = dot(Ap, p, area, threads);
        if (!(denominator > 0) || !(rho > 0))
            throw std::runtime_error("PCG: invalid search direction");
        const double alpha = rho / denominator;
        double local[2] = {0, 0}, total[2] = {0, 0};
        double local_step_squared = 0.0, local_energy_change = 0.0;
        double step_start = MPI_Wtime();
        for (std::size_t b = 0; b < w.size(); ++b) {
            const int nx = static_cast<int>(w[b].size()) - 2;
            const int ny = static_cast<int>(w[b][0].size()) - 2;
            #pragma omp parallel for collapse(2) num_threads(threads) schedule(static) reduction(+:local_step_squared,local_energy_change)
            for (int i = 1; i <= nx; ++i)
                for (int j = 1; j <= ny; ++j) {
                    const double step = alpha * p[b][i][j];
                    local_step_squared += step * step;
                    local_energy_change += step * (0.5 * alpha * Ap[b][i][j] - r[b][i][j]);
                }
        }
        check_seconds += MPI_Wtime() - step_start;
        local[0] = local_step_squared;
        local[1] = local_energy_change;
        const double communication_start = MPI_Wtime();
        MPI_Allreduce(local, total, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        communication_seconds += MPI_Wtime() - communication_start;
        if (total[1] > 0) {
            restart = true;
            ++restarts;
            continue;
        }
        step_start = MPI_Wtime();
        for (std::size_t b = 0; b < w.size(); ++b) {
            const int nx = static_cast<int>(w[b].size()) - 2;
            const int ny = static_cast<int>(w[b][0].size()) - 2;
            #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
            for (int i = 1; i <= nx; ++i)
                for (int j = 1; j <= ny; ++j) {
                    w[b][i][j] += alpha * p[b][i][j];
                    r[b][i][j] -= alpha * Ap[b][i][j];
                    z[b][i][j] = r[b][i][j] / d[b][i][j];
                }
        }
        update_seconds += MPI_Wtime() - step_start;
        bool converged = std::sqrt(area * total[0]) < delta;
        if (!converged && k == unknowns) {
            apply_A(w, Ap, d, cx, cy, border, blocks, px, rank, P, threads);
            const double residual_start = MPI_Wtime();
            for (std::size_t b = 0; b < r.size(); ++b) {
                const int nx = static_cast<int>(r[b].size()) - 2;
                const int ny = static_cast<int>(r[b][0].size()) - 2;
                #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
                for (int i = 1; i <= nx; ++i)
                    for (int j = 1; j <= ny; ++j)
                        r[b][i][j] = B[b][i][j] - Ap[b][i][j];
            }
            residual_seconds += MPI_Wtime() - residual_start;
            converged = std::sqrt(dot(r, r, area, threads)) < delta;
        }
        if (steps > 0 && converged && k - restarts < steps)
            throw std::runtime_error("Converged before benchmark_steps; use fewer steps");
        if (converged || (steps > 0 && k - restarts == steps)) {
            const double local_seconds = MPI_Wtime() - start;
            double solve_seconds = 0.0;
            const double communication_start = MPI_Wtime();
            MPI_Allreduce(&local_seconds, &solve_seconds, 1, MPI_DOUBLE,
                          MPI_MAX, MPI_COMM_WORLD);
            communication_seconds += MPI_Wtime() - communication_start;
            return {std::move(w), k, restarts, initialization_seconds, solve_seconds};
        }
        const double rho_new = dot(z, r, area, threads);
        const double beta = rho_new / rho;
        const double direction_start = MPI_Wtime();
        for (std::size_t b = 0; b < p.size(); ++b) {
            const int nx = static_cast<int>(p[b].size()) - 2;
            const int ny = static_cast<int>(p[b][0].size()) - 2;
            #pragma omp parallel for collapse(2) num_threads(threads) schedule(static)
            for (int i = 1; i <= nx; ++i)
                for (int j = 1; j <= ny; ++j)
                    p[b][i][j] = z[b][i][j] + beta * p[b][i][j];
        }
        direction_seconds += MPI_Wtime() - direction_start;
        rho = rho_new;
    }
    throw std::runtime_error("PCG: iteration limit reached");
}

// Только процесс 0 собирает полное поле и записывает CSV, вне измеряемого времени.
std::string save_solution(const Result& result, int M, int N, int rank, int P,
                          int threads,
                          const std::vector<Block>& blocks) {
    Grid full;
    if (rank == 0) full = Grid(M + 1, std::vector<double>(N + 1, 0.0));
    for (int b = 0; b < static_cast<int>(blocks.size()); ++b) {
        const int owner = b % P;
        if (rank != 0 && rank != owner) continue;
        const Block& block = blocks[b];
        const int nx = block.i1 - block.i0 + 1, ny = block.j1 - block.j0 + 1;
        std::vector<double> values(nx * ny);
        if (rank == owner) {
            const Grid& v = result.w[b / P];
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    values[i*ny + j] = v[i+1][j+1];
            if (rank != 0)
                MPI_Send(values.data(), nx*ny, MPI_DOUBLE, 0, 4, MPI_COMM_WORLD);
        }
        if (rank == 0) {
            if (owner != 0)
                MPI_Recv(values.data(), nx*ny, MPI_DOUBLE, owner, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    full[block.i0+i][block.j0+j] = values[i*ny+j];
        }
    }
    if (rank != 0) return "";
    const std::string filename = "solution_hybrid_" + std::to_string(M) + "x"
        + std::to_string(N) + "_p" + std::to_string(P) + "_t"
        + std::to_string(threads) + ".csv";
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Cannot open output file: " + filename);
    file << "x,y,u,in_domain\n" << std::setprecision(17);
    for (int j = 0; j <= N; ++j)
        for (int i = 0; i <= M; ++i) {
            const double x = (2.0*i - M)/M, y = (2.0*j - N)/N;
            const bool boundary = i == 0 || i == M || j == 0 || j == N;
            const double value = boundary ? std::sin(x+y) : full[i][j];
            file << x << ',' << y << ',' << value << ',' << (x <= 0 || y <= 0) << '\n';
        }
    file.close();
    if (!file) throw std::runtime_error("Cannot write output file: " + filename);
    return filename;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    try {
        if (provided < MPI_THREAD_FUNNELED)
            throw std::runtime_error("MPI_THREAD_FUNNELED required");
        if (argc < 4 || argc > 6)
            throw std::invalid_argument("Usage: poisson_hybrid M N threads [save_csv] [benchmark_steps]");
        const int M = std::stoi(argv[1]), N = std::stoi(argv[2]);
        const int threads = std::stoi(argv[3]);
        const int save_csv = argc >= 5 ? std::stoi(argv[4]) : 1;
        const int steps = argc == 6 ? std::stoi(argv[5]) : 0;
        if (steps < 0 || (steps > 0 && save_csv))
            throw std::invalid_argument("Benchmark requires steps > 0 and save_csv=0");
        if (steps > 0 && rank == 0)
            std::cout << "Benchmark: " << steps << " accepted CG steps\n";
        if (save_csv != 0 && save_csv != 1)
            throw std::invalid_argument("save_csv must be 0 or 1");
        if (threads < 1)
            throw std::invalid_argument("threads must be at least 1");
        if (M < 2 || N < 2) throw std::invalid_argument("M and N must be at least 2");
        if ((1LL*M + 1)*(1LL*N + 1) > std::numeric_limits<int>::max())
            throw std::invalid_argument("Grid is too large for integer indexing");
        if (P > (M - 1)*(N - 1))
            throw std::invalid_argument("Need processes <= number of unknowns");
        omp_set_dynamic(0);
        int actual_threads = 0;
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();
        }
        if (actual_threads != threads)
            throw std::runtime_error("OpenMP threads: " + std::to_string(actual_threads)
                                     + ", expected " + std::to_string(threads));
#ifdef __linux__
        std::printf("rank=%d cpu=%d\n", rank, sched_getcpu());
#endif
        const double program_start = MPI_Wtime();
        const double partition_start = MPI_Wtime();
        int px = 1, py = 1;
        const std::vector<Block> blocks = partition(M, N, P, px, py);
        const double partition_local = MPI_Wtime() - partition_start;
        Result result = solve(M, N, rank, P, blocks, px, threads, steps);
        const double finish_start = MPI_Wtime();
        const double norm_start = MPI_Wtime();
        const double norm = std::sqrt(dot(result.w, result.w, 4.0/M/N, threads));
        const double local_norm_time = MPI_Wtime() - norm_start;
        double norm_time;
        MPI_Allreduce(&local_norm_time, &norm_time, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0) std::cout << std::setprecision(15) << "field_norm=" << norm << " time_norm=" << norm_time << '\n';
        std::string filename;
        if (save_csv) {
            filename = save_solution(result, M, N, rank, P, threads, blocks);
        }
        result.w.clear();
        const double finish_local = MPI_Wtime() - finish_start;
        const double total_local = MPI_Wtime() - program_start;
        double partition_seconds = 0.0, finish_seconds = 0.0;
        double total_seconds = 0.0, max_communication_seconds = 0.0;
        double max_apply_seconds = 0.0, max_dot_seconds = 0.0;
        double max_restart_seconds = 0.0, max_update_seconds = 0.0;
        double max_direction_seconds = 0.0;
        MPI_Allreduce(&partition_local, &partition_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&finish_local, &finish_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&total_local, &total_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&communication_seconds, &max_communication_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&apply_seconds, &max_apply_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&dot_seconds, &max_dot_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&restart_seconds, &max_restart_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&update_seconds, &max_update_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&direction_seconds, &max_direction_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        const double local_times[] = {alloc_seconds, coeff_seconds, wait_seconds, check_seconds, residual_seconds};
        double max_times[5];
        MPI_Reduce(local_times, max_times, 5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            std::cout << "M N processes threads iterations restarts time_partition "
                         "time_init time_solve time_finish time_total time_mpi "
                         "time_apply time_dot time_restart time_update "
                         "time_direction time_alloc time_coeff time_wait time_check time_residual\n"
                      << M << ' ' << N << ' ' << P << ' ' << threads << ' '
                      << result.iterations << ' ' << result.restarts << ' '
                      << std::setprecision(10) << partition_seconds << ' '
                      << result.initialization_seconds << ' '
                      << result.solve_seconds << ' ' << finish_seconds << ' '
                      << total_seconds << ' ' << max_communication_seconds << ' '
                      << max_apply_seconds << ' ' << max_dot_seconds << ' '
                      << max_restart_seconds << ' ' << max_update_seconds << ' '
                      << max_direction_seconds;
            for (double t : max_times) std::cout << ' ' << t;
            std::cout << '\n';
            if (save_csv)
                std::cout << "Saved: " << filename << '\n';
            else
                std::cout << "CSV not saved\n";
        }
        MPI_Finalize();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Process " << rank << ": " << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}

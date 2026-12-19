#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

// Индекс i соответствует x, j — y.
using Grid = std::vector<std::vector<double>>;
const double delta = 1e-5;
double apply_seconds = 0.0;
double dot_seconds = 0.0;
double restart_seconds = 0.0;
double step_update_seconds = 0.0;
double direction_seconds = 0.0;
double alloc_seconds = 0.0, coeff_seconds = 0.0, copy_seconds = 0.0;

struct Block { int i0, i1, j0, j1; };
struct Result {
    Grid w;
    int iterations, restarts;
    double initialization_seconds, solve_seconds;
};

// Разбиение внутренних узлов на прямоугольные блоки.
std::vector<Block> partition(int M, int N, int P) {
    const int nx = M - 1, ny = N - 1;
    int px = 1, py = 1;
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

// (u,v) = hx*hy*sum(u[i][j]*v[i][j]).
double dot(const Grid& u, const Grid& v, double area,
           const std::vector<Block>& blocks, int P) {
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    const int count = static_cast<int>(blocks.size());
    #pragma omp parallel for num_threads(P) schedule(static, 1) reduction(+:sum)
    for (int b = 0; b < count; ++b)
        for (int i = blocks[b].i0; i <= blocks[b].i1; ++i)
            for (int j = blocks[b].j0; j <= blocks[b].j1; ++j)
                sum += u[i][j] * v[i][j];
    dot_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    return area * sum;
}

// Пятиточечный оператор; внешние значения неизвестного вектора нулевые.
void apply_A(const Grid& v, Grid& Av, const Grid& d, double cx, double cy,
             const std::vector<Block>& blocks, int P) {
    const auto start = std::chrono::steady_clock::now();
    const int count = static_cast<int>(blocks.size());
    #pragma omp parallel for num_threads(P) schedule(static, 1)
    for (int b = 0; b < count; ++b)
        for (int i = blocks[b].i0; i <= blocks[b].i1; ++i)
            for (int j = blocks[b].j0; j <= blocks[b].j1; ++j)
                Av[i][j] = d[i][j] * v[i][j]
                    - cx * (v[i-1][j] + v[i+1][j])
                    - cy * (v[i][j-1] + v[i][j+1]);
    apply_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

Result solve(int M, int N, int P, int steps) {
    apply_seconds = 0.0;
    dot_seconds = 0.0;
    restart_seconds = 0.0;
    step_update_seconds = 0.0;
    direction_seconds = 0.0;
    const auto initialization_start = std::chrono::steady_clock::now();
    if (M < 2 || N < 2)
        throw std::invalid_argument("M and N must be at least 2");
    if ((1LL*M + 1)*(1LL*N + 1) > std::numeric_limits<int>::max())
        throw std::invalid_argument("Grid is too large for integer indexing");
    const int unknowns = (M - 1) * (N - 1);
    if (P < 1 || P > unknowns)
        throw std::invalid_argument("Need 1 <= threads <= number of unknowns");
    const double hx = 2.0 / M, hy = 2.0 / N;
    const double area = hx * hy;
    const double cx = 1 / (hx*hx), cy = 1 / (hy*hy);
    const double h = std::max(hx, hy);
    const double epsilon = h * h;
    const auto blocks = partition(M, N, P);
    const int count = static_cast<int>(blocks.size());
    const auto alloc_start = std::chrono::steady_clock::now();
    Grid w(M + 1, std::vector<double>(N + 1, 0.0));
    Grid d = w, B = w, r = w, z = w, p = w, Ap = w;

    const auto coeff_start = std::chrono::steady_clock::now();
    alloc_seconds = std::chrono::duration<double>(coeff_start - alloc_start).count();
    #pragma omp parallel for num_threads(P) schedule(static)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            const double x = (2.0 * i - M) / M;
            const double y = (2.0 * j - N) / N;
            // dx*dy — площадь ячейки в фиктивной четверти x >= 0, y >= 0.
            const double dx = std::min(hx, std::max(0.0, x + hx/2));
            const double dy = std::min(hy, std::max(0.0, y + hy/2));
            const double S = area - dx*dy;
            const double F = S / area;
            const double Q = (area - S) / (area * epsilon*epsilon);
            d[i][j] = 2*cx + 2*cy + Q;
            B[i][j] = F + Q * std::sin(x + y);
            if (i == 1)     B[i][j] += cx * std::sin(-1 + y);
            if (i == M - 1) B[i][j] += cx * std::sin( 1 + y);
            if (j == 1)     B[i][j] += cy * std::sin(x - 1);
            if (j == N - 1) B[i][j] += cy * std::sin(x + 1);
        }
    }

    // Сопряжённые градиенты с диагональным предобусловливанием.
    const auto start = std::chrono::steady_clock::now();
    coeff_seconds = std::chrono::duration<double>(start - coeff_start).count();
    const double initialization_seconds = std::chrono::duration<double>(
        start - initialization_start).count();
    double rho = 0;
    int restarts = 0;
    bool restart = true;
    for (int k = 1; k <= unknowns; ++k) {
        // Начало или перезапуск с текущего w.
        if (restart) {
            apply_A(w, Ap, d, cx, cy, blocks, P);
            const auto restart_start = std::chrono::steady_clock::now();
            #pragma omp parallel for num_threads(P) schedule(static, 1)
            for (int b = 0; b < count; ++b)
                for (int i = blocks[b].i0; i <= blocks[b].i1; ++i)
                    for (int j = blocks[b].j0; j <= blocks[b].j1; ++j) {
                        r[i][j] = B[i][j] - Ap[i][j];
                        z[i][j] = r[i][j] / d[i][j];
                        p[i][j] = z[i][j];
                    }
            restart_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - restart_start).count();
            rho = dot(z, r, area, blocks, P);
            restart = false;
        }

        apply_A(p, Ap, d, cx, cy, blocks, P);
        const double alpha = rho / dot(Ap, p, area, blocks, P);
        const auto copy_start = std::chrono::steady_clock::now();
        const Grid old_w = w;
        copy_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - copy_start).count();
        double step_squared = 0, energy_change = 0;
        const auto step_start = std::chrono::steady_clock::now();
        #pragma omp parallel for num_threads(P) schedule(static, 1) reduction(+:step_squared,energy_change)
        for (int b = 0; b < count; ++b)
            for (int i = blocks[b].i0; i <= blocks[b].i1; ++i)
                for (int j = blocks[b].j0; j <= blocks[b].j1; ++j) {
                    const double step = alpha * p[i][j];
                    energy_change += step * (0.5 * alpha * Ap[i][j] - r[i][j]);
                    w[i][j] += step;
                    r[i][j] -= alpha * Ap[i][j];
                    z[i][j] = r[i][j] / d[i][j];
                    step_squared += step * step;
                }
        step_update_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - step_start).count();

        // J(w+alpha*p)-J(w) = (alpha*p, alpha*Ap/2-r).
        if (energy_change > 0) {
            w = old_w;
            restart = true;
            ++restarts;
            continue;
        }

        // Остановка по взвешенной норме изменения решения.
        bool converged = std::sqrt(area * step_squared) < delta;
        // На последнем шаге маленькая система может быть уже решена точно.
        if (!converged && k == unknowns) {
            apply_A(w, Ap, d, cx, cy, blocks, P);
            double residual_squared = 0;
            for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    const double residual = B[i][j] - Ap[i][j];
                    residual_squared += residual * residual;
                }
            converged = std::sqrt(area * residual_squared) < delta;
        }
        if (steps > 0 && converged && k - restarts < steps)
            throw std::runtime_error("Converged before benchmark_steps; use fewer steps");
        if (converged || (steps > 0 && k - restarts == steps)) {
            const double solve_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            return {std::move(w), k, restarts, initialization_seconds, solve_seconds};
        }

        const double rho_new = dot(z, r, area, blocks, P);
        const double beta = rho_new / rho;
        const auto direction_start = std::chrono::steady_clock::now();
        #pragma omp parallel for num_threads(P) schedule(static, 1)
        for (int b = 0; b < count; ++b)
            for (int i = blocks[b].i0; i <= blocks[b].i1; ++i)
                for (int j = blocks[b].j0; j <= blocks[b].j1; ++j)
                    p[i][j] = z[i][j] + beta * p[i][j];
        direction_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - direction_start).count();
        rho = rho_new;
    }
    throw std::runtime_error("PCG: iteration limit reached");
}

// Сохраняем точки после завершения измеряемого расчёта.
std::string save_solution(const Result& result, int M, int N, int P) {
#ifdef _OPENMP
    std::string filename = "solution_openmp_";
#else
    std::string filename = "solution_serial_";
#endif
    filename += std::to_string(M);
    filename += "x";
    filename += std::to_string(N);
    filename += "_p";
    filename += std::to_string(P);
    filename += ".csv";

    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Cannot open output file: " + filename);
    file << "x,y,u,in_domain\n" << std::setprecision(17);
    for (int j = 0; j <= N; ++j)
        for (int i = 0; i <= M; ++i) {
            const double x = (2.0*i - M)/M, y = (2.0*j - N)/N;
            const bool boundary = i == 0 || i == M || j == 0 || j == N;
            const double value = boundary ? std::sin(x+y) : result.w[i][j];
            const bool in_domain = x <= 0 || y <= 0;
            file << x << ',' << y << ',' << value << ',' << in_domain << '\n';
        }
    file.close();
    if (!file) throw std::runtime_error("Cannot write output file: " + filename);
    return filename;
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 6) {
        std::cerr << "Usage: " << argv[0] << " M N [threads] [save_csv] [benchmark_steps]\n";
        return 1;
    }
    try {
        const int M = std::stoi(argv[1]);
        const int N = std::stoi(argv[2]);
        const int P = argc >= 4 ? std::stoi(argv[3]) : 1;
        const int save_csv = argc >= 5 ? std::stoi(argv[4]) : 1;
        const int steps = argc == 6 ? std::stoi(argv[5]) : 0;
        if (steps < 0 || (steps > 0 && save_csv))
            throw std::invalid_argument("Benchmark requires steps > 0 and save_csv=0");
        if (steps > 0)
            std::cout << "Benchmark: " << steps << " accepted CG steps\n";
        if (save_csv != 0 && save_csv != 1)
            throw std::invalid_argument("save_csv must be 0 or 1");
#ifndef _OPENMP
        if (P != 1)
            throw std::invalid_argument("Sequential executable requires threads=1");
#else
        omp_set_dynamic(0);
        int actual_threads = 0;
        #pragma omp parallel num_threads(P)
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();
        }
        if (actual_threads != P)
            throw std::runtime_error("OpenMP threads: " + std::to_string(actual_threads)
                                     + ", expected " + std::to_string(P));
#endif
        const auto program_start = std::chrono::steady_clock::now();
        auto result = solve(M, N, P, steps);
        const auto norm_start = std::chrono::steady_clock::now();
        const auto norm_blocks = partition(M, N, P);
        const double norm = std::sqrt(dot(result.w, result.w, 4.0/M/N, norm_blocks, P));
        const double norm_time = std::chrono::duration<double>(std::chrono::steady_clock::now()-norm_start).count();
        std::cout << std::setprecision(15) << "field_norm=" << norm << " time_norm=" << norm_time << '\n';
        std::string filename;
        if (save_csv) {
            filename = save_solution(result, M, N, P);
        }
        result.w.clear();
        const double total_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - program_start).count();
        const double finish_seconds = total_seconds -
            result.initialization_seconds - result.solve_seconds;
        std::cout << "M N threads iterations restarts time_init time_solve "
                     "time_finish time_total time_apply time_dot time_restart "
                     "time_step_update time_direction time_alloc time_coeff time_copy\n"
                  << M << ' ' << N << ' ' << P << ' '
                  << result.iterations << ' ' << result.restarts << ' '
                  << std::setprecision(10) << result.initialization_seconds << ' '
                  << result.solve_seconds << ' ' << finish_seconds << ' '
                  << total_seconds << ' ' << apply_seconds << ' '
                  << dot_seconds << ' ' << restart_seconds << ' '
                  << step_update_seconds << ' ' << direction_seconds << ' '
                  << alloc_seconds << ' ' << coeff_seconds << ' ' << copy_seconds << '\n';
        if (save_csv)
            std::cout << "Saved: " << filename << '\n';
        else
            std::cout << "CSV not saved\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

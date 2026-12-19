#include <mpi.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <string.h>
#include <limits.h>

#define INDEX(i, j, M) ((j) * ((M) + 1) + (i))
#define BLOCK_SIZE 256
#define DOT_CHUNK 256
#define TOLERANCE 1e-5

const int INIT_LOOP = 0;
const int APPLY_LOOP = 1;
const int DOT_LOOP = 2;
const int CHECK_LOOP = 3;
const int UPDATE_LOOP = 4;
const int DIRECTION_LOOP = 5;
const int RESIDUAL_LOOP = 6;
const int LOOP_COUNT = 7;

void cuda_check(cudaError_t status, const char *where, int rank) {
    if (status != cudaSuccess) {
        fprintf(stderr, "rank %d: %s: %s\n",
                rank, where, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void start_kernel(cudaEvent_t start, int rank) {
    cuda_check(cudaEventRecord(start, 0), "cudaEventRecord", rank);
}

void stop_kernel(cudaEvent_t start, cudaEvent_t stop,
                 double *seconds, int rank) {
    float milliseconds = 0.0f;
    cuda_check(cudaGetLastError(), "kernel launch", rank);
    cuda_check(cudaEventRecord(stop, 0), "cudaEventRecord", rank);
    cuda_check(cudaEventSynchronize(stop), "cudaEventSynchronize", rank);
    cuda_check(cudaEventElapsedTime(&milliseconds, start, stop),
               "cudaEventElapsedTime", rank);
    *seconds += milliseconds * 0.001;
}

void allocate_device(double **array, size_t count, int rank) {
    cuda_check(cudaMalloc((void **)array, count * sizeof(double)),
               "cudaMalloc", rank);
}

__global__ void initialize_kernel(int M, int N, int j0, int i0, int local_j0, int width, int height,
                                  double hx, double hy, double area,
                                  double epsilon, double cx, double cy,
                                  double *w, double *d, double *B,
                                  double *r, double *z, double *p,
                                  double *Ap) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = width * height;
    const int stride = M + 1;

    for (int q = tid; q < count; q += blockDim.x * gridDim.x) {
        const int i = i0 + q % width;
        const int j = local_j0 + q / width;
        const int global_j = j0 + j - 1;
        const double x = (2.0 * i - M) / M;
        const double y = (2.0 * global_j - N) / N;
        double dx = x + hx / 2;
        double dy = y + hy / 2;

        if (dx < 0) dx = 0;
        if (dy < 0) dy = 0;
        if (dx > hx) dx = hx;
        if (dy > hy) dy = hy;

        const double cell_area = area - dx * dy;
        const double F = cell_area / area;
        const double Q = (area - cell_area) / (area * epsilon * epsilon);
        const int k = j * stride + i;

        d[k] = 2 * cx + 2 * cy + Q;
        B[k] = F + Q * sin(x + y);
        if (i == 1)     B[k] += cx * sin(-1 + y);
        if (i == M - 1) B[k] += cx * sin(1 + y);
        if (global_j == 1)     B[k] += cy * sin(x - 1);
        if (global_j == N - 1) B[k] += cy * sin(x + 1);

        w[k] = 0;
        r[k] = B[k];
        z[k] = r[k] / d[k];
        p[k] = z[k];
        Ap[k] = 0;
    }
}

__global__ void apply_kernel(int M, int ny, double cx, double cy,
                             const double *v, const double *d, double *Av) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;

    for (int q = tid; q < count; q += blockDim.x * gridDim.x) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;

        Av[k] = d[k] * v[k]
              - cx * (v[k - 1] + v[k + 1])
              - cy * (v[k - stride] + v[k + stride]);
    }
}

__global__ void dot_kernel(int M, int ny, const double *a, const double *b,
                           double *partial) {
    // Потоки суммируют значения с шагом по массиву и пишут частичные суммы.
    // Затем эти небольшие массивы копируются на CPU и складываются там.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int partial_count = blockDim.x * gridDim.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;
    double sum = 0.0;

    for (int q = tid; q < count; q += partial_count) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;
        sum += a[k] * b[k];
    }
    partial[tid] = sum;
}

__global__ void check_step_kernel(int M, int ny, double alpha,
                                  const double *p, const double *Ap,
                                  const double *r, double *step_part,
                                  double *energy_part) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int partial_count = blockDim.x * gridDim.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;
    double step_sum = 0.0;
    double energy_sum = 0.0;

    for (int q = tid; q < count; q += partial_count) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;
        const double change = alpha * p[k];
        step_sum += change * change;
        energy_sum += change * (0.5 * alpha * Ap[k] - r[k]);
    }
    step_part[tid] = step_sum;
    energy_part[tid] = energy_sum;
}

__global__ void update_kernel(int M, int ny, double alpha,
                              const double *d, const double *p,
                              const double *Ap, double *w, double *r,
                              double *z) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;

    for (int q = tid; q < count; q += blockDim.x * gridDim.x) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;
        w[k] += alpha * p[k];
        r[k] -= alpha * Ap[k];
        z[k] = r[k] / d[k];
    }
}

__global__ void direction_kernel(int M, int ny, double beta,
                                 const double *z, double *p) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;

    for (int q = tid; q < count; q += blockDim.x * gridDim.x) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;
        p[k] = z[k] + beta * p[k];
    }
}

__global__ void residual_kernel(int M, int ny, const double *B,
                                const double *Ap, const double *d,
                                double *r, double *z) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = (M - 1) * ny;
    const int stride = M + 1;

    for (int q = tid; q < count; q += blockDim.x * gridDim.x) {
        const int i = q % (M - 1) + 1;
        const int j = q / (M - 1) + 1;
        const int k = j * stride + i;
        r[k] = B[k] - Ap[k];
        z[k] = r[k] / d[k];
    }
}

void exchange(double *v, int M, int ny, int rank, int P,
              double *send_edge,
              double *recv_edge,
              double *d2h_seconds, double *h2d_seconds,
              double *comm_seconds) {
    if (P == 1)
        return;

    const int peer = 1 - rank;
    const int edge = rank == 0 ? ny : 1;
    const int halo = rank == 0 ? ny + 1 : 0;
    const size_t bytes = (size_t)(M - 1) * sizeof(double);
    double start = MPI_Wtime();
    cuda_check(cudaMemcpy(send_edge, v + INDEX(1, edge, M), bytes, cudaMemcpyDeviceToHost),
               "copy boundary from GPU", rank);
    *d2h_seconds += MPI_Wtime() - start;

    start = MPI_Wtime();
    MPI_Sendrecv(send_edge, M - 1, MPI_DOUBLE, peer, 0,
                 recv_edge, M - 1, MPI_DOUBLE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    *comm_seconds += MPI_Wtime() - start;

    start = MPI_Wtime();
    cuda_check(cudaMemcpy(v + INDEX(1, halo, M), recv_edge, bytes, cudaMemcpyHostToDevice),
               "copy halo to GPU", rank);
    *h2d_seconds += MPI_Wtime() - start;
}

double dot(double *a, double *b, int M, int ny, int partial_count,
           double area, double *d_partial,
           double *h_partial, cudaEvent_t event_start,
           cudaEvent_t event_stop, double *dot_seconds,
           double *d2h_seconds, double *host_reduce_seconds,
           double *comm_seconds, int rank) {
    start_kernel(event_start, rank);
    const int reduction_blocks =
        (partial_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    dot_kernel<<<reduction_blocks, BLOCK_SIZE>>>(M, ny, a, b, d_partial);
    stop_kernel(event_start, event_stop, dot_seconds, rank);

    double start = MPI_Wtime();
    cuda_check(cudaMemcpy(h_partial, d_partial,
                          (size_t)partial_count * sizeof(double),
                          cudaMemcpyDeviceToHost), "copy dot partials", rank);
    *d2h_seconds += MPI_Wtime() - start;

    start = MPI_Wtime();
    double local_sum = 0.0;
    for (int i = 0; i < partial_count; ++i)
        local_sum += h_partial[i];
    *host_reduce_seconds += MPI_Wtime() - start;
    local_sum *= area;

    double total_sum = 0.0;
    start = MPI_Wtime();
    MPI_Allreduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    *comm_seconds += MPI_Wtime() - start;
    return total_sum;
}

void check_step(int M, int ny, double alpha, int partial_count,
                double *p, double *Ap, double *r,
                double *d_step_part, double *d_energy_part,
                double *h_step_part, double *h_energy_part,
                cudaEvent_t event_start, cudaEvent_t event_stop,
                double *loop_seconds, double *d2h_seconds,
                double *host_reduce_seconds, double *comm_seconds,
                double *step_squared, double *energy_change, int rank) {
    start_kernel(event_start, rank);
    const int reduction_blocks =
        (partial_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    check_step_kernel<<<reduction_blocks, BLOCK_SIZE>>>(M, ny, alpha, p, Ap, r,
                                                         d_step_part, d_energy_part);
    stop_kernel(event_start, event_stop, loop_seconds, rank);

    double start = MPI_Wtime();
    cuda_check(cudaMemcpy(h_step_part, d_step_part,
                          (size_t)partial_count * sizeof(double),
                          cudaMemcpyDeviceToHost), "copy step partials", rank);
    cuda_check(cudaMemcpy(h_energy_part, d_energy_part,
                          (size_t)partial_count * sizeof(double),
                          cudaMemcpyDeviceToHost), "copy energy partials", rank);
    *d2h_seconds += MPI_Wtime() - start;

    start = MPI_Wtime();
    double local[2] = {0.0, 0.0};
    for (int i = 0; i < partial_count; ++i) {
        local[0] += h_step_part[i];
        local[1] += h_energy_part[i];
    }
    *host_reduce_seconds += MPI_Wtime() - start;

    double total[2] = {0.0, 0.0};
    start = MPI_Wtime();
    MPI_Allreduce(local, total, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    *comm_seconds += MPI_Wtime() - start;
    *step_squared = total[0];
    *energy_change = total[1];
}

void apply_A(double *v, double *Ap, double *d, int M,
             int ny, int rank, int P, double cx, double cy,
             double *send_edge,
             double *recv_edge,
             double *d2h_seconds, double *h2d_seconds,
             double *comm_seconds, cudaEvent_t event_start,
             cudaEvent_t event_stop, double *loop_seconds) {
    exchange(v, M, ny, rank, P, send_edge, recv_edge,
             d2h_seconds, h2d_seconds, comm_seconds);
    start_kernel(event_start, rank);
    const int blocks = ((M - 1) * ny + BLOCK_SIZE - 1) / BLOCK_SIZE;
    apply_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, cx, cy, v, d, Ap);
    stop_kernel(event_start, event_stop, loop_seconds, rank);
}

int solve(int M, int N, int j0, int ny, int rank, int P,
          double *w, double *d, double *B, double *r, double *z,
          double *p, double *Ap, double *d_partial,
          double *d_step_part, double *d_energy_part,
          double *h_partial, double *h_step_part, double *h_energy_part,
          int blocks, int partial_count, double area, double cx, double cy,
          double *send_edge,
          double *recv_edge,
          cudaEvent_t event_start, cudaEvent_t event_stop,
          double loops[], double *d2h_seconds, double *h2d_seconds,
          double *comm_seconds, double *host_reduce_seconds,
          int *iterations, int *restarts, double *relative_residual, int steps) {
    const int unknowns = (M - 1) * (N - 1);
    double rho = dot(z, r, M, ny, partial_count, area, d_partial,
                     h_partial, event_start, event_stop, &loops[DOT_LOOP],
                     d2h_seconds, host_reduce_seconds, comm_seconds, rank);
    for (int k = 1; k <= unknowns; ++k) {
        apply_A(p, Ap, d, M, ny, rank, P, cx, cy,
                send_edge, recv_edge,
                d2h_seconds, h2d_seconds, comm_seconds,
                event_start, event_stop, &loops[APPLY_LOOP]);

        const double denominator =
            dot(Ap, p, M, ny, partial_count, area, d_partial,
                h_partial, event_start, event_stop, &loops[DOT_LOOP],
                d2h_seconds, host_reduce_seconds, comm_seconds, rank);
        if (!(denominator > 0) || !(rho > 0))
            return 0;

        const double alpha = rho / denominator;
        double step_squared = 0.0;
        double energy_change = 0.0;
        check_step(M, ny, alpha, partial_count, p, Ap, r,
                   d_step_part, d_energy_part, h_step_part, h_energy_part,
                   event_start, event_stop, &loops[CHECK_LOOP],
                   d2h_seconds, host_reduce_seconds, comm_seconds,
                   &step_squared, &energy_change, rank);

        if (energy_change > 0.0) {
            ++*restarts;
            apply_A(w, Ap, d, M, ny, rank, P, cx, cy,
                    send_edge, recv_edge,
                    d2h_seconds, h2d_seconds, comm_seconds,
                    event_start, event_stop, &loops[APPLY_LOOP]);
            start_kernel(event_start, rank);
            residual_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, B, Ap, d, r, z);
            stop_kernel(event_start, event_stop, &loops[RESIDUAL_LOOP], rank);
            start_kernel(event_start, rank);
            direction_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, 0.0, z, p);
            stop_kernel(event_start, event_stop, &loops[DIRECTION_LOOP], rank);
            rho = dot(z, r, M, ny, partial_count, area, d_partial,
                      h_partial, event_start, event_stop, &loops[DOT_LOOP],
                      d2h_seconds, host_reduce_seconds, comm_seconds, rank);
            continue;
        }

        start_kernel(event_start, rank);
        update_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, alpha, d, p, Ap, w, r, z);
        stop_kernel(event_start, event_stop, &loops[UPDATE_LOOP], rank);

        int converged = sqrt(area * step_squared) < TOLERANCE;
        if (steps > 0 && k - *restarts == steps) {
            *iterations = k;
            return 1;
        }
        if (steps > 0 && converged) {
            if (rank == 0) fprintf(stderr, "Converged before benchmark_steps; use fewer steps\n");
            return 0;
        }
        if (converged || k == unknowns) {
            apply_A(w, Ap, d, M, ny, rank, P, cx, cy,
                    send_edge, recv_edge,
                    d2h_seconds, h2d_seconds, comm_seconds,
                    event_start, event_stop, &loops[APPLY_LOOP]);
            start_kernel(event_start, rank);
            residual_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, B, Ap, d, r, z);
            stop_kernel(event_start, event_stop, &loops[RESIDUAL_LOOP], rank);

            const double rr = dot(r, r, M, ny, partial_count, area,
                                  d_partial, h_partial, event_start, event_stop,
                                  &loops[DOT_LOOP], d2h_seconds,
                                  host_reduce_seconds, comm_seconds, rank);
            const double bb = dot(B, B, M, ny, partial_count, area,
                                  d_partial, h_partial, event_start, event_stop,
                                  &loops[DOT_LOOP], d2h_seconds,
                                  host_reduce_seconds, comm_seconds, rank);
            *relative_residual = sqrt(rr / bb);
            if (*relative_residual < 1e-4) {
                *iterations = k;
                return 1;
            }
        }

        const double rho_new =
            dot(z, r, M, ny, partial_count, area, d_partial,
                h_partial, event_start, event_stop, &loops[DOT_LOOP],
                d2h_seconds, host_reduce_seconds, comm_seconds, rank);
        const double beta = rho_new / rho;
        start_kernel(event_start, rank);
        direction_kernel<<<blocks, BLOCK_SIZE>>>(M, ny, beta, z, p);
        stop_kernel(event_start, event_stop, &loops[DIRECTION_LOOP], rank);
        rho = rho_new;
    }
    return 0;
}

void free_device(double *array, int rank) {
    if (array != NULL)
        cuda_check(cudaFree(array), "cudaFree", rank);
}

void save_solution(const double *host_local, int M, int N, int P, int rank,
                  int j0, int ny, int ny_bottom, int output_mode,
                  double *communication_seconds, double *csv_seconds) {
    const int longest_side = M > N ? M : N;
    const int step = output_mode == 1 ? 1 : (longest_side + 999) / 1000;
    std::vector<int> sample_x, sample_y, local_sample_y;
    for (int i = 0; i <= M; i += step) sample_x.push_back(i);
    if (sample_x.back() != M) sample_x.push_back(M);
    for (int j = 0; j <= N; j += step) sample_y.push_back(j);
    if (sample_y.back() != N) sample_y.push_back(N);

    for (int sj = 1; sj + 1 < (int)sample_y.size(); ++sj) {
        const int j = sample_y[sj];
        if (j >= j0 && j < j0 + ny) local_sample_y.push_back(sj);
    }

    const int interior_x_count = (int)sample_x.size() - 2;
    std::vector<double> local_values(
        local_sample_y.size() * interior_x_count);
    int value_index = 0;
    for (int sj : local_sample_y) {
        const int local_j = sample_y[sj] - j0 + 1;
        for (int si = 1; si + 1 < (int)sample_x.size(); ++si) {
            const int i = sample_x[si];
            local_values[value_index++] = host_local[INDEX(i, local_j, M)];
        }
    }

    std::vector<double> preview;
    if (rank == 0)
        preview.assign(sample_x.size() * sample_y.size(), 0.0);

    if (rank != 0) {
        const int count = (int)local_values.size();
        double start = MPI_Wtime();
        MPI_Send(&count, 1, MPI_INT, 0, 10, MPI_COMM_WORLD);
        MPI_Send(local_values.data(), count, MPI_DOUBLE, 0, 11, MPI_COMM_WORLD);
        *communication_seconds += MPI_Wtime() - start;
    } else {
        value_index = 0;
        for (int sj : local_sample_y)
            for (int si = 1; si + 1 < (int)sample_x.size(); ++si)
                preview[sj * sample_x.size() + si] =
                    local_values[value_index++];

        if (P == 2) {
            const int other_j0 = 1 + ny_bottom;
            const int other_ny = N - 1 - ny_bottom;
            std::vector<int> other_sample_y;
            for (int sj = 1; sj + 1 < (int)sample_y.size(); ++sj) {
                const int j = sample_y[sj];
                if (j >= other_j0 && j < other_j0 + other_ny)
                    other_sample_y.push_back(sj);
            }
            int count = 0;
            double start = MPI_Wtime();
            MPI_Recv(&count, 1, MPI_INT, 1, 10,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            *communication_seconds += MPI_Wtime() - start;
            std::vector<double> other_values(count);
            start = MPI_Wtime();
            MPI_Recv(other_values.data(), count, MPI_DOUBLE, 1, 11,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            *communication_seconds += MPI_Wtime() - start;
            value_index = 0;
            for (int sj : other_sample_y)
                for (int si = 1; si + 1 < (int)sample_x.size(); ++si)
                    preview[sj * sample_x.size() + si] =
                        other_values[value_index++];
        }

        const double csv_start = MPI_Wtime();
        char filename[120];
        sprintf(filename, "solution_gpu_%dx%d_p%d%s.csv", M, N, P,
                output_mode == 2 ? "_preview" : "");
        FILE *file = fopen(filename, "w");
        if (file == NULL) {
            fprintf(stderr, "Could not open CSV file\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fprintf(file, "x,y,u,in_domain\n");
        for (int sj = 0; sj < (int)sample_y.size(); ++sj)
            for (int si = 0; si < (int)sample_x.size(); ++si) {
                const int i = sample_x[si], j = sample_y[sj];
                const double x = (2.0 * i - M) / M;
                const double y = (2.0 * j - N) / N;
                const int boundary = i == 0 || i == M || j == 0 || j == N;
                const double value = boundary ? sin(x + y) :
                    preview[sj * sample_x.size() + si];
                fprintf(file, "%.17g,%.17g,%.17g,%d\n",
                        x, y, value, x <= 0 || y <= 0);
            }
        if (ferror(file) || fclose(file) != 0) {
            fprintf(stderr, "Error writing %s\n", filename);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        *csv_seconds += MPI_Wtime() - csv_start;
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc != 4 && argc != 5) {
        if (rank == 0)
            fprintf(stderr, "Usage: poisson_mpi_cuda M N output_mode(0, 1, or 2) [benchmark_steps]\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int M = atoi(argv[1]);
    const int N = atoi(argv[2]);
    const int output_mode = atoi(argv[3]);
    char *end = NULL;
    const long requested = argc == 5 ? strtol(argv[4], &end, 10) : 0;
    if (argc == 5 && (end == argv[4] || *end != 0 || requested > INT_MAX || requested < 0)) {
        if (rank == 0) fprintf(stderr, "Invalid benchmark_steps\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int steps = (int)requested;
    if (steps < 0 || (steps > 0 && output_mode != 0)) {
        if (rank == 0) fprintf(stderr, "Benchmark requires steps > 0 and output_mode=0\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (steps > 0 && rank == 0) printf("Benchmark: %d accepted CG steps\n", steps);
    if (M < 2 || N < 2 || (output_mode < 0 || output_mode > 2) ||
        (M + 1LL) * (N + 1LL) > 2000000000LL ||
        (P != 1 && P != 2)) {
        if (rank == 0)
            fprintf(stderr, "Use M,N >= 2, output_mode=0, 1, or 2, and 1 or 2 processes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const double program_start = MPI_Wtime();
    const int nx = M - 1, total_y = N - 1;
    if (total_y < P) {
        if (rank == 0) fprintf(stderr, "Need at least one interior row per process\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // A rank owns complete rows of tiles. Adjacent tiles on the same GPU share memory.
    int px = 1, py = P;
    while (true) {
        const int widest = 1 + (nx - 1) / px;
        const int tallest = 1 + (total_y - 1) / py;
        if (widest > 2LL * (total_y / py)) ++px;
        else if (tallest > 2LL * (nx / px)) ++py;
        else break;
    }
    const int first_row = rank * py / P;
    const int end_row = (rank + 1) * (long long)py / P;
    const int j0 = 1 + (long long)first_row * total_y / py;
    const int ny = (long long)end_row * total_y / py - (j0 - 1);
    const int ny_bottom = (long long)(py / 2) * total_y / py;
    if (rank == 0) printf("tiles_x=%d tiles_y=%d\n", px, py);
    double initialization_seconds = 0.0;
    double finalization_seconds = 0.0;
    double h2d_seconds = 0.0, d2h_seconds = 0.0;
    double communication_seconds = 0.0, host_reduce_seconds = 0.0;
    double csv_seconds = 0.0;
    double loops[LOOP_COUNT] = {0.0};
    double time_start = MPI_Wtime();

    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount", rank);
    if (device_count < 1) {
        if (rank == 0)
            fprintf(stderr, "No CUDA device is available\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int device = rank % device_count;
    cuda_check(cudaSetDevice(device), "cudaSetDevice", rank);
    char host[MPI_MAX_PROCESSOR_NAME] = {}, bus[32] = {};
    int host_len = 0;
    MPI_Get_processor_name(host, &host_len);
    cuda_check(cudaDeviceGetPCIBusId(bus, sizeof(bus), device), "GPU PCI ID", rank);
    if (P == 2) {
        char other_host[MPI_MAX_PROCESSOR_NAME], other_bus[32];
        MPI_Sendrecv(host, sizeof(host), MPI_CHAR, 1-rank, 20, other_host, sizeof(other_host),
                     MPI_CHAR, 1-rank, 20, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(bus, sizeof(bus), MPI_CHAR, 1-rank, 21, other_bus, sizeof(other_bus),
                     MPI_CHAR, 1-rank, 21, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (strcmp(host, other_host) != 0 || strcmp(bus, other_bus) == 0) {
            if (rank == 0) fprintf(stderr, "Request two distinct GPUs on one node\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    cudaEvent_t event_start, event_stop;
    cuda_check(cudaEventCreate(&event_start), "cudaEventCreate", rank);
    cuda_check(cudaEventCreate(&event_stop), "cudaEventCreate", rank);
    initialization_seconds += MPI_Wtime() - time_start;

    /* With two processes, split the interior grid by y. Each process owns
       all x nodes in its y range and exchanges its y halos with its neighbors. */
    const int cell_count = (M - 1) * ny;
    const int blocks = (cell_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int partial_count = ((cell_count + DOT_CHUNK - 1) / DOT_CHUNK
                         + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
    if (partial_count > 65536) partial_count = 65536;
    const size_t array_count = (size_t)(M + 1) * (ny + 2);

    double *w = NULL, *d = NULL, *B = NULL, *r = NULL;
    double *z = NULL, *p = NULL, *Ap = NULL, *d_partial = NULL;
    double *d_step_part = NULL, *d_energy_part = NULL;
    time_start = MPI_Wtime();
    allocate_device(&w, array_count, rank);
    allocate_device(&d, array_count, rank);
    allocate_device(&B, array_count, rank);
    allocate_device(&r, array_count, rank);
    allocate_device(&z, array_count, rank);
    allocate_device(&p, array_count, rank);
    allocate_device(&Ap, array_count, rank);
    allocate_device(&d_partial, partial_count, rank);
    allocate_device(&d_step_part, partial_count, rank);
    allocate_device(&d_energy_part, partial_count, rank);
    size_t free_bytes, total_bytes;
    cuda_check(cudaMemGetInfo(&free_bytes, &total_bytes), "GPU memory", rank);
    printf("rank=%d host=%s pci=%s arrays_MiB=%.1f total_MiB=%.1f free_MiB=%.1f\n",
           rank, host, bus, (7 * array_count + 3 * partial_count) * sizeof(double) / 1048576.0,
           total_bytes / 1048576.0, free_bytes / 1048576.0);
    fflush(stdout);
    cuda_check(cudaMemset(w, 0, array_count * sizeof(double)), "cudaMemset", rank);
    cuda_check(cudaMemset(r, 0, array_count * sizeof(double)), "cudaMemset", rank);
    cuda_check(cudaMemset(z, 0, array_count * sizeof(double)), "cudaMemset", rank);
    cuda_check(cudaMemset(p, 0, array_count * sizeof(double)), "cudaMemset", rank);
    cuda_check(cudaMemset(Ap, 0, array_count * sizeof(double)), "cudaMemset", rank);
    initialization_seconds += MPI_Wtime() - time_start;

    double *h_partial = (double *)malloc((size_t)partial_count * sizeof(double));
    double *h_step_part = (double *)malloc((size_t)partial_count * sizeof(double));
    double *h_energy_part = (double *)malloc((size_t)partial_count * sizeof(double));
    double *send_edge = (double *)calloc(M - 1, sizeof(double));
    double *recv_edge = (double *)calloc(M - 1, sizeof(double));
    if (h_partial == NULL || h_step_part == NULL || h_energy_part == NULL ||
        send_edge == NULL ||
        recv_edge == NULL) {
        if (rank == 0)
            fprintf(stderr, "Not enough host memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const double hx = 2.0 / M, hy = 2.0 / N;
    const double area = hx * hy;
    const double cx = 1.0 / (hx * hx), cy = 1.0 / (hy * hy);
    int iterations = 0, restarts = 0;
    double relative_residual = NAN;
    double solve_seconds = 0.0;
    const double h = hx > hy ? hx : hy;
    start_kernel(event_start, rank);
    for (int by = first_row; by < end_row; ++by) {
        const int y0 = (long long)by * total_y / py;
        const int height = (long long)(by + 1) * total_y / py - y0;
        for (int bx = 0; bx < px; ++bx) {
            const int x0 = (long long)bx * nx / px;
            const int width = (long long)(bx + 1) * nx / px - x0;
            const int tile_blocks = (width * height + BLOCK_SIZE - 1) / BLOCK_SIZE;
            initialize_kernel<<<tile_blocks, BLOCK_SIZE>>>(M, N, j0, x0 + 1, y0 - j0 + 2,
                width, height, hx, hy, area, h*h, cx, cy, w, d, B, r, z, p, Ap);
        }
    }
    stop_kernel(event_start, event_stop, &loops[INIT_LOOP], rank);
    initialization_seconds = MPI_Wtime() - program_start;
    MPI_Barrier(MPI_COMM_WORLD);
    solve_seconds = MPI_Wtime();
    const int success = solve(M, N, j0, ny, rank, P,
                              w, d, B, r, z, p, Ap, d_partial,
                              d_step_part, d_energy_part,
                              h_partial, h_step_part, h_energy_part,
                              blocks, partial_count, area, cx, cy,
                              send_edge, recv_edge,
                              event_start, event_stop, loops,
                              &d2h_seconds, &h2d_seconds,
                              &communication_seconds, &host_reduce_seconds,
                              &iterations, &restarts, &relative_residual, steps);
    solve_seconds = MPI_Wtime() - solve_seconds;
    if (!success) {
        if (rank == 0)
            fprintf(stderr, "Conjugate-gradient method did not converge\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const double norm_start = MPI_Wtime();
    const double field_norm = sqrt(dot(w, w, M, ny, partial_count, area, d_partial,
        h_partial, event_start, event_stop, &loops[DOT_LOOP], &d2h_seconds,
        &host_reduce_seconds, &communication_seconds, rank));
    const double norm_time = MPI_Wtime() - norm_start;
    if (output_mode != 0) {
        const size_t local_count = array_count;
        double *host_local = (double *)malloc(local_count * sizeof(double));
        if (host_local == NULL) {
            if (rank == 0)
                fprintf(stderr, "Not enough host memory for CSV\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        time_start = MPI_Wtime();
        cuda_check(cudaMemcpy(host_local, w, local_count * sizeof(double),
                              cudaMemcpyDeviceToHost), "copy solution", rank);
        d2h_seconds += MPI_Wtime() - time_start;

        save_solution(host_local, M, N, P, rank, j0, ny, ny_bottom, output_mode,
                      &communication_seconds, &csv_seconds);
        free(host_local);
    }

    time_start = MPI_Wtime();
    free(h_partial);
    free(h_step_part);
    free(h_energy_part);
    free(send_edge);
    free(recv_edge);
    cudaEventDestroy(event_start);
    cudaEventDestroy(event_stop);
    free_device(w, rank);
    free_device(d, rank);
    free_device(B, rank);
    free_device(r, rank);
    free_device(z, rank);
    free_device(p, rank);
    free_device(Ap, rank);
    free_device(d_partial, rank);
    free_device(d_step_part, rank);
    free_device(d_energy_part, rank);
    finalization_seconds = MPI_Wtime() - time_start;

    double local_times[LOOP_COUNT + 10];
    double max_times[LOOP_COUNT + 10];
    for (int i = 0; i < LOOP_COUNT; ++i)
        local_times[i] = loops[i];
    local_times[LOOP_COUNT + 0] = initialization_seconds;
    local_times[LOOP_COUNT + 1] = finalization_seconds;
    local_times[LOOP_COUNT + 2] = h2d_seconds;
    local_times[LOOP_COUNT + 3] = d2h_seconds;
    local_times[LOOP_COUNT + 4] = communication_seconds;
    local_times[LOOP_COUNT + 5] = host_reduce_seconds;
    local_times[LOOP_COUNT + 6] = csv_seconds;
    local_times[LOOP_COUNT + 7] = solve_seconds;
    local_times[LOOP_COUNT + 8] = MPI_Wtime() - program_start;
    local_times[LOOP_COUNT + 9] = norm_time;
    MPI_Allreduce(local_times, max_times, LOOP_COUNT + 10,
                  MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("field_norm=%.15g time_norm=%.6f\n", field_norm, max_times[LOOP_COUNT + 9]);
        printf("M N processes gpus iterations restarts\n");
        printf("%d %d %d %d %d %d\n", M, N, P, P, iterations, restarts);
        if (steps == 0) printf("relative_residual=%.10e\n", relative_residual);
        printf("time_total time_setup time_finish time_solve time_init_kernel "
               "time_apply_kernel time_dot_kernel time_check_kernel "
               "time_update_kernel time_direction_kernel time_residual_kernel "
               "time_h2d time_d2h time_mpi time_host_reduce time_csv\n");
        printf("%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f "
               "%.6f %.6f %.6f %.6f %.6f\n",
               max_times[LOOP_COUNT + 8], max_times[LOOP_COUNT + 0],
               max_times[LOOP_COUNT + 1], max_times[LOOP_COUNT + 7],
               max_times[INIT_LOOP], max_times[APPLY_LOOP], max_times[DOT_LOOP],
               max_times[CHECK_LOOP], max_times[UPDATE_LOOP],
               max_times[DIRECTION_LOOP], max_times[RESIDUAL_LOOP],
               max_times[LOOP_COUNT + 2], max_times[LOOP_COUNT + 3],
               max_times[LOOP_COUNT + 4], max_times[LOOP_COUNT + 5],
               max_times[LOOP_COUNT + 6]);
        if (output_mode == 1)
            printf("Saved: solution_gpu_%dx%d_p%d.csv\n", M, N, P);
        else if (output_mode == 2)
            printf("Saved preview: solution_gpu_%dx%d_p%d_preview.csv\n", M, N, P);
    }

    MPI_Finalize();
    return 0;
}

#!/bin/bash
set -eu
M=${1:?Usage: bash run.sh M N steps}
N=${2:?Usage: bash run.sh M N steps}
steps=${3:?Use 0 for convergence or a positive number for timing}

module load SpectrumMPI/10.1.0
make ARCH=sm_60 HOST_COMP=mpicc

# Сравнение на одной сетке. Каждый запуск получает весь указанный набор ресурсов.
bsub -q short -W 00:30 -n 20 -R 'span[hosts=1]' -J gpu_mpi20 -o mpi20.%J.log -e mpi20.%J.err mpiexec -np 20 ./poisson_mpi "$M" "$N" 0 "$steps"
bsub -q short -W 00:30 -n 1 -R 'span[hosts=1]' -gpu 'num=1:mode=exclusive_process' -J gpu1 -o gpu1.%J.log -e gpu1.%J.err mpiexec -np 1 ./poisson_mpi_cuda "$M" "$N" 0 "$steps"
bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J gpu2 -o gpu2.%J.log -e gpu2.%J.err mpiexec -np 2 ./poisson_mpi_cuda "$M" "$N" 0 "$steps"
bsub -q short -W 00:30 -n 20 -R 'span[hosts=1]' -J gpu_omp20 -o omp20.%J.log -e omp20.%J.err env OMP_DYNAMIC=FALSE ./poisson_openmp "$M" "$N" 20 0 "$steps"
bsub -q short -W 00:30 -n 20 -R 'span[hosts=1]' -J gpu_omp160 -o omp160.%J.log -e omp160.%J.err env OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE ./poisson_openmp "$M" "$N" 160 0 "$steps"
bsub -q short -W 00:30 -n 20 -R 'span[hosts=1] affinity[core(1)]' -J gpu_hyb20 -o hybrid20.%J.log -e hybrid20.%J.err env OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE mpiexec -np 20 ./poisson_hybrid "$M" "$N" 8 0 "$steps"
bsub -q short -W 00:30 -n 1 -J gpu_serial -o serial.%J.log -e serial.%J.err ./poisson_serial "$M" "$N" 1 0 "$steps"

# Отдельный замер заполнения памяти двух карт.
bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J gpu2_memory -o gpu2_memory.%J.log -e gpu2_memory.%J.err mpiexec -np 2 ./poisson_mpi_cuda 23761 23761 0 4

# Полное решение и CSV для сравнения значений во всех узлах.
bsub -q short -W 00:30 -n 1 -J check_serial -o check_serial.%J.log -e check_serial.%J.err ./poisson_serial 80 80 1 1
bsub -q short -W 00:30 -n 1 -R 'span[hosts=1]' -gpu 'num=1:mode=exclusive_process' -J check_gpu1 -o check_gpu1.%J.log -e check_gpu1.%J.err mpiexec -np 1 ./poisson_mpi_cuda 80 80 1
bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J check_gpu2 -o check_gpu2.%J.log -e check_gpu2.%J.err mpiexec -np 2 ./poisson_mpi_cuda 80 80 1

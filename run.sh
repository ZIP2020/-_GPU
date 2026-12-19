#!/bin/bash
set -eu
M=${1:?Usage: bash run.sh M N steps [cpu|gpu|all]}
N=${2:?Missing N}
steps=${3:?Missing steps}
mode=${4:-all}
[[ $M =~ ^[0-9]+$ && $N =~ ^[0-9]+$ && $steps =~ ^[0-9]+$ ]] || exit 1
[[ $mode == cpu || $mode == gpu || $mode == all ]] || exit 1
if (( M < 2 || N < 2 || M > 16801 || N > 16801 || steps < 1 )); then
    echo "Use 16801 16801 8 for the first grid. The second grid is included." >&2
    exit 1
fi

module load SpectrumMPI/10.1.0

if [[ $mode != gpu ]]; then
    make poisson_serial poisson_openmp poisson_mpi poisson_hybrid
    bsub -q short -W 00:30 -n 1 -J check_serial -o check_serial.%J.log -e check_serial.%J.err ./poisson_serial 80 80 1 1

    bsub -q short -W 00:30 -n 20 -R 'span[hosts=1]' -J cpu1 -o cpu1.%J.log -e cpu1.%J.err <<EOF
#!/bin/bash
set -e
./poisson_serial $M $N 1 0 $steps
env OMP_DYNAMIC=FALSE ./poisson_openmp $M $N 20 0 $steps
env OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE ./poisson_openmp $M $N 160 0 $steps
EOF

    bsub -q short -W 00:30 -n 20 -R 'span[hosts=1] affinity[core(1)]' -J mpi1 -o mpi1.%J.log -e mpi1.%J.err <<EOF
#!/bin/bash
set -e
mpiexec -np 20 ./poisson_mpi $M $N 0 $steps
env OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE mpiexec -np 20 ./poisson_hybrid $M $N 8 0 $steps
EOF

    bsub -q short -W 00:30 -n 20 -R 'span[hosts=1]' -J cpu2 -o cpu2.%J.log -e cpu2.%J.err <<EOF
#!/bin/bash
set -e
./poisson_serial 23761 23761 1 0 4
env OMP_DYNAMIC=FALSE ./poisson_openmp 23761 23761 20 0 4
env OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE ./poisson_openmp 23761 23761 160 0 4
EOF

    bsub -q short -W 00:30 -n 20 -R 'span[hosts=1] affinity[core(1)]' -J mpi2 -o mpi2.%J.log -e mpi2.%J.err <<EOF
#!/bin/bash
set -e
mpiexec -np 20 ./poisson_mpi 23761 23761 0 4
env OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE mpiexec -np 20 ./poisson_hybrid 23761 23761 8 0 4
EOF
fi

if [[ $mode != cpu ]]; then
    make ARCH=sm_60 HOST_COMP=mpicc poisson_mpi_cuda
    bsub -q short -W 00:30 -n 1 -R 'span[hosts=1]' -gpu 'num=1:mode=exclusive_process' -J gpu1 -o gpu1.%J.log -e gpu1.%J.err mpiexec -np 1 ./poisson_mpi_cuda "$M" "$N" 0 "$steps"
    bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J gpu2 -o gpu2.%J.log -e gpu2.%J.err mpiexec -np 2 ./poisson_mpi_cuda "$M" "$N" 0 "$steps"
    bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J gpu2_memory -o gpu2_memory.%J.log -e gpu2_memory.%J.err mpiexec -np 2 ./poisson_mpi_cuda 23761 23761 0 4
    bsub -q short -W 00:30 -n 1 -R 'span[hosts=1]' -gpu 'num=1:mode=exclusive_process' -J check_gpu1 -o check_gpu1.%J.log -e check_gpu1.%J.err mpiexec -np 1 ./poisson_mpi_cuda 80 80 1
    bsub -q short -W 00:30 -n 2 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -J check_gpu2 -o check_gpu2.%J.log -e check_gpu2.%J.err mpiexec -np 2 ./poisson_mpi_cuda 80 80 1
fi

ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
CXX = g++
MPICXX = mpicxx

all: poisson_serial poisson_openmp poisson_mpi poisson_hybrid poisson_mpi_cuda

poisson_serial: poisson_openmp.cpp
	$(CXX) -O3 -std=c++11 $< -o $@

poisson_openmp: poisson_openmp.cpp
	$(CXX) -O3 -std=c++11 -fopenmp $< -o $@

poisson_mpi: poisson_mpi.cpp
	OMPI_CXX=$(CXX) $(MPICXX) -O3 -std=c++11 $< -o $@

poisson_hybrid: poisson_hybrid.cpp
	OMPI_CXX=$(CXX) $(MPICXX) -O3 -std=c++11 -fopenmp $< -o $@

poisson_mpi_cuda.o: poisson_mpi_cuda.cu
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -c $< -o $@

poisson_mpi_cuda: poisson_mpi_cuda.o
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(MPICXX) $< -o $@

clean:
	rm -f poisson_serial poisson_openmp poisson_mpi poisson_hybrid poisson_mpi_cuda poisson_mpi_cuda.o

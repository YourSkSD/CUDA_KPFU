# CUDA Compiler
NVCC = nvcc

# Compiler flags
NVCC_FLAGS = -O3 -arch=sm_60 -Wno-deprecated-gpu-targets

# Target executables
TARGETS = vector_add matrix_mult

# Default target
all: $(TARGETS)

# Vector addition example
vector_add: vector_add.cu cuda_utils.h
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

# Matrix multiplication example
matrix_mult: matrix_mult.cu cuda_utils.h
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

# Clean build artifacts
clean:
	rm -f $(TARGETS) *.o

# Phony targets
.PHONY: all clean

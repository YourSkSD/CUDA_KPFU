# CUDA Programming Examples

A collection of CUDA programming examples and utilities for learning and experimentation.

## Prerequisites

- NVIDIA GPU with CUDA support
- CUDA Toolkit (version 10.0 or higher)
- GCC compiler
- make

## Building

```bash
make
```

To build a specific example:
```bash
make vector_add
make matrix_mult
```

To clean build artifacts:
```bash
make clean
```

## Examples

### Vector Addition (`vector_add`)
Basic example demonstrating:
- CUDA kernel implementation
- Memory allocation and transfer
- Error checking
- Result verification

Run:
```bash
./vector_add
```

### Matrix Multiplication (`matrix_mult`)
Matrix multiplication example demonstrating:
- 2D thread blocks
- Shared memory optimization
- Performance comparison between CPU and GPU

Run:
```bash
./matrix_mult
```

## Project Structure

- `cuda_utils.h` - Common utilities and error checking macros
- `vector_add.cu` - Vector addition example
- `matrix_mult.cu` - Matrix multiplication example
- `Makefile` - Build configuration

## Utilities

### CUDA_CHECK Macro
Checks CUDA API calls for errors and exits with detailed error message:
```c
CUDA_CHECK(cudaMalloc(&d_array, bytes));
```

### CUDA_CHECK_KERNEL Macro
Checks for kernel launch errors:
```c
myKernel<<<blocks, threads>>>(args);
CUDA_CHECK_KERNEL();
```

### Device Properties
Print information about available CUDA devices:
```c
print_device_properties();
```

## Contributing

Feel free to add more examples and utilities!

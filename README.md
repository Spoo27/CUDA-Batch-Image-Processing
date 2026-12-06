# CUDA-Batch-Image-Processing


# High-Performance Batch Image Processing Using CUDA

## Project Overview
This project uses NVIDIA CUDA to process multiple images in parallel on a GPU.

It performs:
- RGB to Grayscale conversion
- Sobel Edge Detection
- Batch processing of 200 images

## Technologies Used
- C++
- NVIDIA CUDA
- Python
- Makefile

## Requirements
- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit
- CUDA-compatible C++ compiler
- Python 3

## Project Structure

```text
CUDA-Batch-Image-Processing/
├── main.cu
├── Makefile
├── generate_dataset.py
├── README.md
├── input_images/
└── output_images/
```

## Generate Dataset

```bash
python3 generate_dataset.py
```

This generates 200 sample PPM images.

## Build the Project

```bash
make
```

## Run the Project

```bash
./image_processor --input input_images --output output_images
```

## Output
The program generates:
- Grayscale images
- Sobel edge-detected images

Output images are saved in the output_images directory.

## CUDA Processing
The project uses CUDA kernels to perform pixel-level image processing in parallel on the GPU.

## Objective
To demonstrate GPU acceleration and parallel computing for batch image processing.

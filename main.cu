
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t error = (call);                                        \
        if (error != cudaSuccess) {                                        \
            std::cerr << "CUDA Error: " << cudaGetErrorString(error)       \
                      << " at line " << __LINE__ << std::endl;              \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

struct Image {
    int width;
    int height;
    std::vector<unsigned char> pixels;
};

// Read a PPM header token, skipping whitespace and comments.
std::string readToken(std::ifstream& file) {
    std::string token;
    char ch;

    while (file.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            continue;
        }

        if (ch == '#') {
            file.ignore(100000, '\n');
            continue;
        }

        token += ch;
        break;
    }

    while (file.get(ch)) {
        if (std::isspace(static_cast<unsigned char>(ch))) {
            if (ch == '\r' && file.peek() == '\n') {
                file.get();
            }
            break;
        }
        token += ch;
    }

    return token;
}

// Load an RGB P6 PPM image.
Image loadPPM(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot open " + path.string());
    }

    if (readToken(file) != "P6") {
        throw std::runtime_error(
            "Only binary P6 PPM images are supported: " + path.string());
    }

    Image image;
    image.width = std::stoi(readToken(file));
    image.height = std::stoi(readToken(file));

    int maxValue = std::stoi(readToken(file));

    if (image.width <= 0 || image.height <= 0 || maxValue != 255) {
        throw std::runtime_error("Invalid PPM dimensions or color depth.");
    }

    size_t pixelCount =
        static_cast<size_t>(image.width) * image.height;

    image.pixels.resize(pixelCount * 3);

    file.read(reinterpret_cast<char*>(image.pixels.data()),
              static_cast<std::streamsize>(image.pixels.size()));

    if (!file) {
        throw std::runtime_error("Incomplete image data: " + path.string());
    }

    return image;
}

// Save a grayscale PGM image.
void savePGM(const fs::path& path,
             const std::vector<unsigned char>& pixels,
             int width,
             int height) {
    std::ofstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot create " + path.string());
    }

    file << "P5\n" << width << " " << height << "\n255\n";

    file.write(reinterpret_cast<const char*>(pixels.data()),
               static_cast<std::streamsize>(pixels.size()));

    if (!file) {
        throw std::runtime_error("Failed to write " + path.string());
    }
}

// Convert an RGB pixel into grayscale.
__device__ unsigned char getGray(
    const unsigned char* input, int width, int height, int x, int y) {

    x = max(0, min(x, width - 1));
    y = max(0, min(y, height - 1));

    int index = (y * width + x) * 3;

    float red = input[index];
    float green = input[index + 1];
    float blue = input[index + 2];

    return static_cast<unsigned char>(
        0.299f * red + 0.587f * green + 0.114f * blue);
}

// CUDA kernel: grayscale conversion and Sobel edge detection.
__global__ void imageProcessingKernel(
    const unsigned char* input,
    unsigned char* grayscale,
    unsigned char* edges,
    int width,
    int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int index = y * width + x;

    // Grayscale conversion.
    unsigned char center = getGray(input, width, height, x, y);
    grayscale[index] = center;

    // Sobel neighborhood.
    int gx =
        -getGray(input, width, height, x - 1, y - 1)
        + getGray(input, width, height, x + 1, y - 1)
        - 2 * getGray(input, width, height, x - 1, y)
        + 2 * getGray(input, width, height, x + 1, y)
        - getGray(input, width, height, x - 1, y + 1)
        + getGray(input, width, height, x + 1, y + 1);

    int gy =
        -getGray(input, width, height, x - 1, y - 1)
        - 2 * getGray(input, width, height, x, y - 1)
        - getGray(input, width, height, x + 1, y - 1)
        + getGray(input, width, height, x - 1, y + 1)
        + 2 * getGray(input, width, height, x, y + 1)
        + getGray(input, width, height, x + 1, y + 1);

    float magnitude = sqrtf(
        static_cast<float>(gx * gx + gy * gy));

    edges[index] = static_cast<unsigned char>(
        fminf(255.0f, magnitude));
}

// Process one image using the GPU.
void processImage(const fs::path& inputPath,
                  const fs::path& outputDirectory) {

    Image image = loadPPM(inputPath);

    size_t rgbBytes =
        static_cast<size_t>(image.width) * image.height * 3;

    size_t grayBytes =
        static_cast<size_t>(image.width) * image.height;

    unsigned char* deviceInput = nullptr;
    unsigned char* deviceGray = nullptr;
    unsigned char* deviceEdges = nullptr;

    std::vector<unsigned char> grayscale(grayBytes);
    std::vector<unsigned char> edges(grayBytes);

    CUDA_CHECK(cudaMalloc(&deviceInput, rgbBytes));
    CUDA_CHECK(cudaMalloc(&deviceGray, grayBytes));
    CUDA_CHECK(cudaMalloc(&deviceEdges, grayBytes));

    CUDA_CHECK(cudaMemcpy(deviceInput, image.pixels.data(),
                          rgbBytes, cudaMemcpyHostToDevice));

    dim3 threads(16, 16);
    dim3 blocks(
        (image.width + threads.x - 1) / threads.x,
        (image.height + threads.y - 1) / threads.y);

    imageProcessingKernel<<<blocks, threads>>>(
        deviceInput, deviceGray, deviceEdges,
        image.width, image.height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(grayscale.data(), deviceGray,
                          grayBytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(edges.data(), deviceEdges,
                          grayBytes, cudaMemcpyDeviceToHost));

    std::string filename = inputPath.stem().string();

    savePGM(outputDirectory / (filename + "_grayscale.pgm"),
            grayscale, image.width, image.height);

    savePGM(outputDirectory / (filename + "_edges.pgm"),
            edges, image.width, image.height);

    CUDA_CHECK(cudaFree(deviceInput));
    CUDA_CHECK(cudaFree(deviceGray));
    CUDA_CHECK(cudaFree(deviceEdges));

    std::cout << "Processed: " << inputPath.filename().string()
              << std::endl;
}

// Main program.
int main(int argc, char* argv[]) {

    if (argc != 5 ||
        std::string(argv[1]) != "--input" ||
        std::string(argv[3]) != "--output") {

        std::cout
            << "Usage: ./image_processor --input INPUT_DIR "
            << "--output OUTPUT_DIR\n";
        return EXIT_FAILURE;
    }

    fs::path inputDirectory = argv[2];
    fs::path outputDirectory = argv[4];

    if (!fs::exists(inputDirectory) ||
        !fs::is_directory(inputDirectory)) {
        std::cerr << "Input directory does not exist.\n";
        return EXIT_FAILURE;
    }

    fs::create_directories(outputDirectory);

    int processedCount = 0;

    try {
        for (const auto& entry : fs::directory_iterator(inputDirectory)) {

            if (!entry.is_regular_file()) {
                continue;
            }

            if (entry.path().extension() != ".ppm") {
                continue;
            }

            processImage(entry.path(), outputDirectory);
            processedCount++;
        }
    }
    catch (const std::exception& error) {
        std::cerr << "Processing failed: "
                  << error.what() << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << "\nBatch processing completed.\n";
    std::cout << "Total images processed: "
              << processedCount << std::endl;

    return EXIT_SUCCESS;
}

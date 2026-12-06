
NVCC = nvcc
TARGET = image_processor

NVCC_FLAGS = -O2 -std=c++17

all: build

build:
	$(NVCC) $(NVCC_FLAGS) main.cu -o $(TARGET)

run:
	./$(TARGET) --input input_images --output output_images

clean:
	rm -f $(TARGET)
	rm -f output_images/*.pgm

.PHONY: all build run clean

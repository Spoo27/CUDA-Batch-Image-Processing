
import os
import random

OUTPUT_DIR = "input_images"
NUM_IMAGES = 200
WIDTH = 128
HEIGHT = 128

os.makedirs(OUTPUT_DIR, exist_ok=True)

for image_number in range(NUM_IMAGES):
    filename = os.path.join(
        OUTPUT_DIR, f"image_{image_number:03d}.ppm"
    )

    with open(filename, "wb") as image_file:
        header = f"P6\n{WIDTH} {HEIGHT}\n255\n"
        image_file.write(header.encode())

        pixels = bytes(
            random.randint(0, 255)
            for _ in range(WIDTH * HEIGHT * 3)
        )
        image_file.write(pixels)

print(f"Generated {NUM_IMAGES} PPM images in '{OUTPUT_DIR}'")

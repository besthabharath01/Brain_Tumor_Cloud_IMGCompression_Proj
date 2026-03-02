import os
from PIL import Image

# Root dataset folder
dataset_path = "dataset"

def convert_folder_to_png(folder_path):
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg")):

                jpg_path = os.path.join(root, file)

                # Create PNG filename
                png_filename = file.rsplit(".", 1)[0] + ".png"
                png_path = os.path.join(root, png_filename)

                try:
                    # Open image and convert
                    img = Image.open(jpg_path)
                    img.save(png_path, format="PNG")

                    # Delete original JPG
                    os.remove(jpg_path)

                    print(f"Converted: {file} -> {png_filename}")

                except Exception as e:
                    print(f"Error converting {file}: {e}")

# Run conversion
convert_folder_to_png(dataset_path)

print("Conversion completed successfully!")
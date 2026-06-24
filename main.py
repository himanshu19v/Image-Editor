from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import matplotlib
# Use the non-GUI 'Agg' backend for matplotlib to avoid issues when running as a background service
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import io
import base64

app = Flask(__name__)

# Helper to apply image filter convolution using NumPy
def apply_convolution(rgb_array, kernel):
    """
    Applies a 2D convolution kernel over the RGB channels using NumPy slicing.
    This is a fast, vectorized implementation that avoids pixel-by-pixel Python loops.
    """
    h, w, c = rgb_array.shape
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    
    # Pad the borders using the 'edge' values to handle edge cases
    padded = np.pad(rgb_array, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='edge')
    output = np.zeros_like(rgb_array, dtype=np.float64)
    
    # Vectorized convolution: sum shifted versions of the image multiplied by kernel weights
    for i in range(kh):
        for j in range(kw):
            output += padded[i:i+h, j:j+w] * kernel[i, j]
            
    return output

@app.route("/")
def home():
    """Renders the main image editor webpage."""
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process_image():
    """
    Main API endpoint. Accepts an image file and processing parameters.
    Performs cropping, filters (NumPy), stats analysis (Pandas), and histogram plotting (Matplotlib).
    Returns the processed image, channel histogram, and statistics table as a JSON object.
    """
    try:
        # 1. Parse Input Parameters
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "No image file provided"}), 400
            
        filter_name = request.form.get("filter", "original")
        brightness = int(request.form.get("brightness", 0))
        contrast = int(request.form.get("contrast", 0))
        saturation = int(request.form.get("saturation", 0))
        
        # Crop parameters (optional)
        crop_x = request.form.get("crop_x")
        crop_y = request.form.get("crop_y")
        crop_w = request.form.get("crop_w")
        crop_h = request.form.get("crop_h")
        
        # Load image with Pillow and convert to numpy array
        img = Image.open(file.stream)
        # Convert to RGBA to preserve transparency, or RGB if transparency is not needed
        img_rgba = img.convert("RGBA")
        arr = np.array(img_rgba)
        
        # Separate RGB (color) and Alpha (transparency) channels
        # Cast RGB to float64 to perform arithmetic without overflow/underflow issues
        rgb = arr[:, :, :3].astype(np.float64)
        alpha = arr[:, :, 3:4]
        
        # 2. CROP OPERATION (NumPy Array Slicing)
        if all(v is not None and v != "" for v in [crop_x, crop_y, crop_w, crop_h]):
            h_orig, w_orig, _ = rgb.shape
            cx = max(0, min(int(crop_x), w_orig - 1))
            cy = max(0, min(int(crop_y), h_orig - 1))
            cw = max(1, min(int(crop_w), w_orig - cx))
            ch = max(1, min(int(crop_h), h_orig - cy))
            
            # Slicing the numpy array for cropping
            rgb = rgb[cy:cy+ch, cx:cx+cw]
            alpha = alpha[cy:cy+ch, cx:cx+cw]
            
        # Get current image dimensions
        img_h, img_w, _ = rgb.shape
        
        # 3. FILTER OPERATIONS (NumPy Matrix Operations & Convolution)
        if filter_name == "grayscale":
            # standard ITU-R 601 grayscale weights
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            rgb = np.stack([gray, gray, gray], axis=2)
            
        elif filter_name == "invert":
            # Subtract pixel value from max value (255)
            rgb = 255.0 - rgb
            
        elif filter_name == "sepia":
            # Apply sepia weights matrix multiplication
            r = rgb[:, :, 0] * 0.393 + rgb[:, :, 1] * 0.769 + rgb[:, :, 2] * 0.189
            g = rgb[:, :, 0] * 0.349 + rgb[:, :, 1] * 0.686 + rgb[:, :, 2] * 0.168
            b = rgb[:, :, 0] * 0.272 + rgb[:, :, 1] * 0.534 + rgb[:, :, 2] * 0.131
            rgb = np.stack([r, g, b], axis=2)
            
        elif filter_name == "blur":
            # 5x5 Box Blur Kernel
            kernel = np.ones((5, 5), dtype=np.float64) / 25.0
            rgb = apply_convolution(rgb, kernel)
            
        elif filter_name == "sharpen":
            # High-pass sharpening kernel
            kernel = np.array([
                [ 0, -1,  0],
                [-1,  5, -1],
                [ 0, -1,  0]
            ], dtype=np.float64)
            rgb = apply_convolution(rgb, kernel)
            
        elif filter_name == "edge":
            # Laplacian edge detection kernel
            kernel = np.array([
                [-1, -1, -1],
                [-1,  8, -1],
                [-1, -1, -1]
            ], dtype=np.float64)
            rgb = apply_convolution(rgb, kernel)
            # Edge results can be grayscale
            # Clip and average
            rgb = np.clip(rgb, 0, 255)
            edge_gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            rgb = np.stack([edge_gray, edge_gray, edge_gray], axis=2)
            
        elif filter_name == "emboss":
            # Relief embossing kernel
            kernel = np.array([
                [-2, -1,  0],
                [-1,  1,  1],
                [ 0,  1,  2]
            ], dtype=np.float64)
            rgb = apply_convolution(rgb, kernel) + 128.0 # Offset to reveal grey relief
            
        elif filter_name == "warm":
            # Boost red, decrease blue
            rgb[:, :, 0] = rgb[:, :, 0] * 1.15
            rgb[:, :, 2] = rgb[:, :, 2] * 0.85
            
        elif filter_name == "cool":
            # Decrease red, boost blue
            rgb[:, :, 0] = rgb[:, :, 0] * 0.85
            rgb[:, :, 2] = rgb[:, :, 2] * 1.15

        # 4. SLIDER ADJUSTMENTS (NumPy Vectorized Math)
        # Brightness adjustment
        if brightness != 0:
            rgb = rgb + brightness
            
        # Contrast adjustment
        if contrast != 0:
            factor = (259.0 * (contrast + 255.0)) / (255.0 * (259.0 - contrast))
            rgb = factor * (rgb - 128.0) + 128.0
            
        # Saturation adjustment
        if saturation != 0:
            gray = 0.299 * rgb[:, :, 0:1] + 0.587 * rgb[:, :, 1:2] + 0.114 * rgb[:, :, 2:3]
            gray = np.concatenate([gray, gray, gray], axis=2)
            factor = 1.0 + (saturation / 100.0)
            rgb = gray + factor * (rgb - gray)

        # Clamp pixels to [0, 255] and cast back to uint8 (standard image pixel format)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        # Re-attach alpha channel
        final_arr = np.concatenate([rgb, alpha], axis=2)
        
        # Convert processed array back to PIL Image and save to a base64 string
        result_img = Image.fromarray(final_arr, "RGBA")
        img_buf = io.BytesIO()
        result_img.save(img_buf, format="PNG")
        img_buf.seek(0)
        img_base64 = base64.b64encode(img_buf.read()).decode("utf-8")
        
        # 5. STATISTICAL ANALYSIS (Pandas DataFrame)
        # Flatten image array from (H, W, 3) to (H*W, 3) representing a table of pixels
        flat_pixels = rgb.reshape(-1, 3)
        df = pd.DataFrame(flat_pixels, columns=["Red", "Green", "Blue"])
        
        # Compute summary stats (count, mean, std, min, 25%, 50%, 75%, max)
        desc = df.describe()
        
        # Convert stats table to dictionary for JSON delivery
        # We round values for cleaner display
        stats_dict = desc.round(2).to_dict()
        
        # Extract top 5 dominant binned colors using Pandas groupby & sort
        # Binned to nearest 32 to group similar shades together
        binned_df = (df / 32).round().astype(int) * 32
        color_counts = binned_df.groupby(["Red", "Green", "Blue"]).size().reset_index(name="count")
        top_colors = color_counts.sort_values(by="count", ascending=False).head(5)
        
        total_pixels = len(df)
        dominant_colors = []
        for _, row in top_colors.iterrows():
            r, g, b, count = int(row["Red"]), int(row["Green"]), int(row["Blue"]), int(row["count"])
            percentage = (count / total_pixels) * 100
            hex_code = f"#{r:02X}{g:02X}{b:02X}"
            dominant_colors.append({
                "r": r, "g": g, "b": b,
                "hex": hex_code,
                "percentage": round(percentage, 1)
            })
            
        # 6. COLOR HISTOGRAM (Matplotlib plotting)
        fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
        
        # Set dark-themed styling to fit beautifully with our UI
        fig.patch.set_facecolor("#16161A")
        ax.set_facecolor("#16161A")
        ax.spines['bottom'].set_color('#2a2a35')
        ax.spines['top'].set_color('#2a2a35')
        ax.spines['left'].set_color('#2a2a35')
        ax.spines['right'].set_color('#2a2a35')
        ax.tick_params(colors='#e8e8f0', which='both')
        ax.yaxis.label.set_color('#e8e8f0')
        ax.xaxis.label.set_color('#e8e8f0')
        ax.title.set_color('#e8e8f0')
        
        # Plot distribution curves for each color channel
        ax.hist(df["Red"], bins=256, range=(0, 256), color="#ef4444", alpha=0.5, label="Red", histtype="stepfilled")
        ax.hist(df["Green"], bins=256, range=(0, 256), color="#22c55e", alpha=0.5, label="Green", histtype="stepfilled")
        ax.hist(df["Blue"], bins=256, range=(0, 256), color="#3b82f6", alpha=0.5, label="Blue", histtype="stepfilled")
        
        ax.set_title("Color Intensity Distribution", fontsize=10, pad=10)
        ax.set_xlabel("Pixel Value (0 - 255)", fontsize=8)
        ax.set_ylabel("Pixel Frequency", fontsize=8)
        ax.legend(facecolor='#1e1e24', edgecolor='#2a2a35', labelcolor='#e8e8f0', fontsize=8)
        plt.tight_layout()
        
        # Save matplotlib figure to base64 buffer
        plot_buf = io.BytesIO()
        plt.savefig(plot_buf, format="PNG", facecolor=fig.get_facecolor(), edgecolor='none')
        plot_buf.seek(0)
        plot_base64 = base64.b64encode(plot_buf.read()).decode("utf-8")
        plt.close(fig) # Prevent memory leaks
        
        # 7. Assemble JSON Response
        return jsonify({
            "image": f"data:image/png;base64,{img_base64}",
            "histogram": f"data:image/png;base64,{plot_base64}",
            "stats": stats_dict,
            "dominant_colors": dominant_colors,
            "width": img_w,
            "height": img_h
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
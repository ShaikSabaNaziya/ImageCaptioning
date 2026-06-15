import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from transformers import BlipProcessor, BlipForConditionalGeneration

# -------------------------------
# Load AI Model
# -------------------------------

print("Loading AI Model... Please wait.")

processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

print("Model Loaded Successfully!")

# -------------------------------
# Generate Caption Function
# -------------------------------

def generate_caption():

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not file_path:
        return

    image = Image.open(file_path).convert("RGB")

    display_image(image)

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    output = model.generate(
        **inputs,
        max_length=50
    )

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    caption_label.config(
        text=f"Generated Caption:\n\n{caption}"
    )

# -------------------------------
# Display Image
# -------------------------------

def display_image(image):

    image.thumbnail((500, 400))

    photo = ImageTk.PhotoImage(image)

    image_label.config(image=photo)

    image_label.image = photo

# -------------------------------
# GUI
# -------------------------------

root = tk.Tk()

root.title("AI Image Caption Generator")
root.geometry("700x700")

title = tk.Label(
    root,
    text="GenAI Image Caption Generator",
    font=("Arial", 18, "bold")
)

title.pack(pady=10)

btn = tk.Button(
    root,
    text="Upload Image",
    font=("Arial", 14),
    command=generate_caption
)

btn.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

caption_label = tk.Label(
    root,
    text="Upload an image to generate caption",
    wraplength=600,
    font=("Arial", 12)
)

caption_label.pack(pady=20)

root.mainloop()
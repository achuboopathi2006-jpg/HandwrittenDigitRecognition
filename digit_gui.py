import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model (you can also reuse your previous model)
import digit_recognition as dr  # use the model from your previous code
model = dr.model  # the trained model

# Create main window
window = tk.Tk()
window.title("Draw a digit")

# Create canvas
canvas_width = 200
canvas_height = 200
canvas = tk.Canvas(window, width=canvas_width, height=canvas_height, bg='white')
canvas.pack()

# Create PIL image to draw on
image = Image.new("L", (canvas_width, canvas_height), 'white')
draw = ImageDraw.Draw(image)

# Drawing functions
def paint(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='black', width=0)
    draw.ellipse([x1, y1, x2, y2], fill='black')

canvas.bind("<B1-Motion>", paint)

# Predict function
def predict_digit():
    # Resize image to 28x28 like MNIST
    img = image.resize((28,28))
    img = ImageOps.invert(img)  # invert colors (MNIST is white on black)
    img_array = np.array(img)/255.0
    img_array = img_array.reshape(1,28,28)
    prediction = model.predict(img_array)
    digit = np.argmax(prediction)
    result_label.config(text=f"Predicted Digit: {digit}")

# Buttons
predict_button = tk.Button(window, text="Predict", command=predict_digit)
predict_button.pack()

clear_button = tk.Button(window, text="Clear", command=lambda: canvas.delete("all"))
clear_button.pack()

result_label = tk.Label(window, text="Draw a digit and click Predict", font=("Helvetica", 16))
result_label.pack()

window.mainloop()

# simple_parking_tester_yolo.py
import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
import cv2
from PIL import Image, ImageTk
import os
import threading

class SimpleParkingTester:
    def __init__(self, root):
        self.root = root
        self.root.title("Parking Slot Detector")
        self.root.geometry("1000x700")
        
        # Class mapping
        self.class_names = {
            0: "🟢 Parking 1 AVAILABLE",
            1: "🟢 Parking 2 AVAILABLE",
            2: "🟢 Parking 3 AVAILABLE",
            3: "🔴 FULL - No parking available"
        }
        
        # Colors for visualization
        self.colors = {
            0: (0, 255, 0),  # Green
            1: (0, 255, 0),  # Green
            2: (0, 255, 0),  # Green
            3: (0, 0, 255)   # Red
        }
        
        # Variables
        self.model = None
        self.image_path = None
        self.detect_btn = None
        
        # Setup UI
        self.setup_ui()
    
    def setup_ui(self):
        # Title
        title = tk.Label(self.root, text="Parking Slot Detector", 
                        font=('Arial', 18, 'bold'))
        title.pack(pady=10)
        
        # Model selection frame
        model_frame = tk.Frame(self.root)
        model_frame.pack(pady=5)
        
        tk.Label(model_frame, text="Model Path:").pack(side=tk.LEFT)
        self.model_path = tk.Entry(model_frame, width=50)
        self.model_path.insert(0, "runs/detect/parking_detector/weights/best.pt")
        self.model_path.pack(side=tk.LEFT, padx=5)
        
        tk.Button(model_frame, text="Browse", command=self.browse_model).pack(side=tk.LEFT)
        tk.Button(model_frame, text="Load Model", command=self.load_model).pack(side=tk.LEFT, padx=5)
        
        # Model status
        self.status_label = tk.Label(self.root, text="⚠️ Model not loaded", fg="orange")
        self.status_label.pack()
        
        # Image selection frame
        image_frame = tk.Frame(self.root)
        image_frame.pack(pady=10)
        
        tk.Button(image_frame, text="Select Image", command=self.select_image).pack(side=tk.LEFT, padx=5)
        
        # Detect button - initially disabled
        self.detect_btn = tk.Button(image_frame, text="Detect", command=self.detect, 
                                   state='disabled', bg='#4CAF50', fg='white', padx=20)
        self.detect_btn.pack(side=tk.LEFT, padx=5)
        
        self.image_label_text = tk.Label(self.root, text="No image selected")
        self.image_label_text.pack()
        
        # Image display
        self.image_label = tk.Label(self.root, bg='white', width=80, height=30)
        self.image_label.pack(pady=10, padx=10, expand=True, fill='both')
        
        # Results text
        self.results_text = tk.Text(self.root, height=8, width=60)
        self.results_text.pack(pady=10)
        
        # Class info
        info_text = "\n".join([f"{v}" for v in self.class_names.values()])
        info_label = tk.Label(self.root, text=info_text, justify='left', font=('Arial', 9))
        info_label.pack()
    
    def browse_model(self):
        filename = filedialog.askopenfilename(filetypes=[("Model files", "*.pt")])
        if filename:
            self.model_path.delete(0, tk.END)
            self.model_path.insert(0, filename)
    
    def load_model(self):
        try:
            self.status_label.config(text="⏳ Loading model...", fg="blue")
            self.root.update()
            
            self.model = YOLO(self.model_path.get())
            
            self.status_label.config(text="✅ Model loaded successfully", fg="green")
            
            # Check if we should enable detect button
            self.check_detect_button_state()
            
            messagebox.showinfo("Success", "Model loaded successfully!")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.status_label.config(text="❌ Failed to load model", fg="red")
    
    def select_image(self):
        filename = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if filename:
            self.image_path = filename
            self.image_label_text.config(text=os.path.basename(filename))
            self.show_image(filename)
            
            # Check if detect button should be enabled
            self.check_detect_button_state()
    
    def check_detect_button_state(self):
        """Enable detect button only if both model and image are loaded"""
        if self.model is not None and self.image_path is not None:
            self.detect_btn.config(state='normal')
        else:
            self.detect_btn.config(state='disabled')
    
    def show_image(self, path):
        image = Image.open(path)
        # Resize to fit display
        display_size = (800, 500)
        image.thumbnail(display_size, Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(image)
        self.image_label.config(image=photo)
        self.image_label.image = photo
    
    def detect(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Please load a model first")
            return
        
        if not self.image_path:
            messagebox.showwarning("Warning", "Please select an image first")
            return
        
        # Disable detect button during processing
        self.detect_btn.config(state='disabled')
        self.status_label.config(text="⏳ Processing...", fg="blue")
        
        def process():
            try:
                # Read image
                img = cv2.imread(self.image_path)
                
                # Run detection
                results = self.model.predict(
                    source=img,
                    conf=0.25,
                    verbose=False
                )
                
                # Process results
                annotated = results[0].plot()
                
                # Get detections
                boxes = results[0].boxes
                parking_status = {0: False, 1: False, 2: False, 3: False}
                detection_count = {0: 0, 1: 0, 2: 0, 3: 0}
                
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        class_id = int(box.cls[0])
                        parking_status[class_id] = True
                        detection_count[class_id] += 1
                
                # Update GUI
                self.root.after(0, self.display_results, annotated, parking_status, detection_count)
                
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self.status_label.config(text="❌ Detection failed", fg="red"))
                self.root.after(0, lambda: self.check_detect_button_state())
        
        threading.Thread(target=process).start()
    
    def display_results(self, image, status, counts):
        # Convert and show image
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # Resize to fit display
        display_size = (800, 500)
        pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
        
        photo = ImageTk.PhotoImage(pil_image)
        self.image_label.config(image=photo)
        self.image_label.image = photo
        
        # Update results text
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "🎯 DETECTION RESULTS\n")
        self.results_text.insert(tk.END, "="*40 + "\n\n")
        
        if status[3]:
            self.results_text.insert(tk.END, "🔴 FULL - No parking available\n")
            self.results_text.insert(tk.END, f"   All spots occupied ({counts[3]} detections)\n")
        else:
            available = []
            if status[0]:
                available.append(f"Parking 1 ({counts[0]})")
            if status[1]:
                available.append(f"Parking 2 ({counts[1]})")
            if status[2]:
                available.append(f"Parking 3 ({counts[2]})")
            
            if available:
                self.results_text.insert(tk.END, "🟢 AVAILABLE PARKING:\n")
                for spot in available:
                    self.results_text.insert(tk.END, f"   • {spot}\n")
            else:
                self.results_text.insert(tk.END, "No parking spots detected\n")
        
        self.results_text.insert(tk.END, "\n" + "="*40)
        self.results_text.insert(tk.END, "\n\n📊 Detection Summary:")
        for class_id, name in self.class_names.items():
            if counts[class_id] > 0:
                self.results_text.insert(tk.END, f"\n   {name}: {counts[class_id]}")
        
        # Update status
        self.status_label.config(text="✅ Detection complete", fg="green")
        
        # Re-enable detect button
        self.check_detect_button_state()

def main():
    root = tk.Tk()
    app = SimpleParkingTester(root)
    root.mainloop()

if __name__ == "__main__":
    main()

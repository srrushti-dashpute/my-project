# parking_slot_video_tester_with_audio.py
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO
import cv2
from PIL import Image, ImageTk
import os
import threading
import time
from collections import defaultdict
import numpy as np
import datetime
import pyttsx3
import queue

class ParkingSlotVideoTester:
    def __init__(self, root, model_path='runs/detect/parking_detector/weights/best.pt'):
        self.root = root
        self.root.title("Parking Slot Video Detection System with Audio")
        self.root.geometry("1400x850")
        self.root.configure(bg='#f0f0f0')
        
        # Load YOLO model
        self.model_path = model_path
        self.model = None
        self.video_path = None
        self.is_webcam = False
        
        # Class mapping for parking slots
        self.class_names = {
            0: "Parking 1 AVAILABLE",
            1: "Parking 2 AVAILABLE", 
            2: "Parking 3 AVAILABLE",
            3: "FULL - No parking available"
        }
        
        # Class colors for visualization
        self.class_colors = {
            0: (0, 255, 0),    # Green for available
            1: (0, 255, 0),    # Green for available
            2: (0, 255, 0),    # Green for available
            3: (0, 0, 255)     # Red for full
        }
        
        # Initialize Text-to-Speech engine
        self.tts_engine = pyttsx3.init()
        self.tts_engine.setProperty('rate', 150)  # Speed of speech
        self.tts_engine.setProperty('volume', 0.9)  # Volume (0.0 to 1.0)
        
        # Get available voices and set a nice one
        voices = self.tts_engine.getProperty('voices')
        if len(voices) > 1:
            # Try to select a female voice if available
            for voice in voices:
                if 'female' in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
            else:
                self.tts_engine.setProperty('voice', voices[1].id)
        
        # Audio settings
        self.audio_enabled = tk.BooleanVar(value=True)
        self.last_audio_time = 0
        self.audio_cooldown = 5  # Seconds between audio announcements
        self.last_parking_status = None
        self.audio_queue = queue.Queue()
        self.audio_thread_running = True
        
        # Start audio processing thread
        self.audio_thread = threading.Thread(target=self.process_audio_queue, daemon=True)
        self.audio_thread.start()
        
        # Detection settings
        self.confidence_threshold = 0.25
        self.iou_threshold = 0.45
        self.detection_history = []
        self.parking_history = []
        self.stats = {
            'total_frames': 0,
            'detections': defaultdict(int),
            'parking_available_count': defaultdict(int)
        }
        
        # Video control variables
        self.detection_active = False
        self.paused = False
        self.video_capture = None
        self.video_fps = 30
        self.video_total_frames = 0
        self.current_frame_number = 0
        self.processing_thread = None
        
        # Setup GUI
        self.setup_gui()
        
        # Try to load model automatically
        self.load_model()
    
    def setup_gui(self):
        """Setup the GUI layout"""
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Controls
        left_panel = ttk.Frame(main_frame, width=350)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Title
        title_label = ttk.Label(left_panel, text="Parking Slot Detector", 
                                font=('Arial', 18, 'bold'))
        title_label.pack(pady=10)
        
        # Model status
        self.model_status = ttk.Label(left_panel, text="⚠️ Loading model...", 
                                      font=('Arial', 10))
        self.model_status.pack(pady=5)
        
        # Model selection
        model_frame = ttk.Frame(left_panel)
        model_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(model_frame, text="Model:").pack(side=tk.LEFT)
        self.model_path_var = tk.StringVar(value=self.model_path)
        model_entry = ttk.Entry(model_frame, textvariable=self.model_path_var, width=25)
        model_entry.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(model_frame, text="Browse", command=self.browse_model).pack(side=tk.LEFT)
        ttk.Button(left_panel, text="Load Model", command=self.load_model).pack(pady=5)
        
        # Separator
        ttk.Separator(left_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # Audio Control
        audio_frame = ttk.LabelFrame(left_panel, text="Audio Settings", padding=5)
        audio_frame.pack(fill=tk.X, pady=5)
        
        # Audio toggle
        audio_toggle_frame = ttk.Frame(audio_frame)
        audio_toggle_frame.pack(fill=tk.X, pady=5)
        
        ttk.Checkbutton(audio_toggle_frame, text="Enable Audio Announcements", 
                       variable=self.audio_enabled).pack(side=tk.LEFT)
        
        # Audio cooldown
        cooldown_frame = ttk.Frame(audio_frame)
        cooldown_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(cooldown_frame, text="Announcement Interval:").pack(side=tk.LEFT)
        self.audio_cooldown_var = tk.IntVar(value=5)
        cooldown_spinbox = ttk.Spinbox(cooldown_frame, from_=1, to=30, 
                                       textvariable=self.audio_cooldown_var, width=5)
        cooldown_spinbox.pack(side=tk.LEFT, padx=5)
        ttk.Label(cooldown_frame, text="seconds").pack(side=tk.LEFT)
        
        # Test audio button
        ttk.Button(audio_frame, text="Test Audio", 
                  command=self.test_audio).pack(pady=5)
        
        # Input selection
        input_frame = ttk.LabelFrame(left_panel, text="Video Input", padding=5)
        input_frame.pack(fill=tk.X, pady=5)
        
        # Video file selection
        video_file_frame = ttk.Frame(input_frame)
        video_file_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(video_file_frame, text="Select Video File", 
                  command=self.select_video).pack(side=tk.LEFT, padx=5)
        ttk.Button(video_file_frame, text="Start Webcam", 
                  command=self.start_webcam).pack(side=tk.LEFT, padx=5)
        
        self.video_path_label = ttk.Label(input_frame, text="No video selected", 
                                          wraplength=300)
        self.video_path_label.pack(pady=5)
        
        # Detection settings
        settings_frame = ttk.LabelFrame(left_panel, text="Detection Settings", padding=5)
        settings_frame.pack(fill=tk.X, pady=10)
        
        # Confidence threshold
        ttk.Label(settings_frame, text="Confidence Threshold:").pack(anchor=tk.W)
        self.confidence_var = tk.DoubleVar(value=0.25)
        self.confidence_scale = ttk.Scale(settings_frame, from_=0.1, to=0.9, 
                                          orient='horizontal', 
                                          variable=self.confidence_var,
                                          command=self.update_confidence)
        self.confidence_scale.pack(fill=tk.X, pady=5)
        self.confidence_label = ttk.Label(settings_frame, text="0.25")
        self.confidence_label.pack()
        
        # IOU threshold
        ttk.Label(settings_frame, text="IOU Threshold:").pack(anchor=tk.W)
        self.iou_var = tk.DoubleVar(value=0.45)
        self.iou_scale = ttk.Scale(settings_frame, from_=0.1, to=0.9, 
                                   orient='horizontal', 
                                   variable=self.iou_var,
                                   command=self.update_iou)
        self.iou_scale.pack(fill=tk.X, pady=5)
        self.iou_label = ttk.Label(settings_frame, text="0.45")
        self.iou_label.pack()
        
        # Detection interval
        ttk.Label(settings_frame, text="Process every N frames:").pack(anchor=tk.W)
        self.frame_skip_var = tk.IntVar(value=3)
        frame_skip_spinbox = ttk.Spinbox(settings_frame, from_=1, to=10, 
                                         textvariable=self.frame_skip_var, width=10)
        frame_skip_spinbox.pack(anchor=tk.W, pady=5)
        
        # Video controls
        controls_frame = ttk.LabelFrame(left_panel, text="Video Controls", padding=5)
        controls_frame.pack(fill=tk.X, pady=10)
        
        button_frame = ttk.Frame(controls_frame)
        button_frame.pack(fill=tk.X, pady=5)
        
        self.play_btn = ttk.Button(button_frame, text="▶ Play", 
                                   command=self.start_detection, state='disabled')
        self.play_btn.pack(side=tk.LEFT, padx=2)
        
        self.pause_btn = ttk.Button(button_frame, text="⏸ Pause", 
                                    command=self.pause_detection, state='disabled')
        self.pause_btn.pack(side=tk.LEFT, padx=2)
        
        self.stop_btn = ttk.Button(button_frame, text="⏹ Stop", 
                                   command=self.stop_detection, state='disabled')
        self.stop_btn.pack(side=tk.LEFT, padx=2)
        
        # Progress bar
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(controls_frame, variable=self.progress_var,
                                            maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        self.time_label = ttk.Label(controls_frame, text="00:00 / 00:00")
        self.time_label.pack()
        
        # Webcam test button
        ttk.Button(controls_frame, text="Test Webcam", 
                  command=self.test_webcam).pack(pady=5)
        
        # Class information
        ttk.Separator(left_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        info_frame = ttk.LabelFrame(left_panel, text="Class Information", padding=5)
        info_frame.pack(fill=tk.X, pady=5)
        
        info_text = """
        🟢 Class 0: Parking 1 AVAILABLE
        🟢 Class 1: Parking 2 AVAILABLE
        🟢 Class 2: Parking 3 AVAILABLE
        🔴 Class 3: FULL - No parking available
        
        Green boxes = Available parking
        Red box = Parking lot full
        """
        
        info_display = ttk.Label(info_frame, text=info_text, 
                                 justify='left', wraplength=300)
        info_display.pack()
        
        # Statistics panel
        stats_frame = ttk.LabelFrame(left_panel, text="Live Statistics", padding=5)
        stats_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.stats_text = tk.Text(stats_frame, height=12, width=40, wrap=tk.WORD)
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        
        # Right panel - Video display
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Video display area
        self.video_label = ttk.Label(right_panel, text="No video loaded", 
                                     background='black', foreground='white',
                                     relief='solid', anchor='center')
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Status bar
        self.status_bar = ttk.Label(self.root, text="Ready", relief='sunken')
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Audio status in status bar
        self.audio_status = ttk.Label(self.root, text="🔊 Audio: ON", relief='sunken')
        self.audio_status.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Control variables
        self.detection_active = False
        self.paused = False
        self.current_frame = None
        
        # Bind audio toggle to update status
        self.audio_enabled.trace('w', self.update_audio_status)
    
    def update_audio_status(self, *args):
        """Update audio status display"""
        if self.audio_enabled.get():
            self.audio_status.config(text="🔊 Audio: ON")
        else:
            self.audio_status.config(text="🔇 Audio: OFF")
    
    def test_audio(self):
        """Test audio output"""
        self.speak_text("This is a test of the parking slot detection audio system. Parking one available. Parking two available. Parking three available. Parking full.")
    
    def speak_text(self, text):
        """Add text to audio queue"""
        if self.audio_enabled.get():
            self.audio_queue.put(text)
    
    def process_audio_queue(self):
        """Process audio queue in background thread"""
        while self.audio_thread_running:
            try:
                # Get text from queue with timeout
                text = self.audio_queue.get(timeout=1)
                if text:
                    # Speak the text
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Audio error: {e}")
    
    def announce_parking_status(self, parking_status):
        """Announce parking status with cooldown"""
        current_time = time.time()
        cooldown = self.audio_cooldown_var.get()
        
        # Check if enough time has passed since last announcement
        if current_time - self.last_audio_time > cooldown:
            announcement = None
            
            if parking_status['Full']:
                announcement = "Warning. Parking lot is full. No spaces available."
            else:
                available_spots = []
                if parking_status['Parking 1']:
                    available_spots.append("Parking one")
                if parking_status['Parking 2']:
                    available_spots.append("Parking two")
                if parking_status['Parking 3']:
                    available_spots.append("Parking three")
                
                if available_spots:
                    if len(available_spots) == 1:
                        announcement = f"{available_spots[0]} is available."
                    elif len(available_spots) == 2:
                        announcement = f"{available_spots[0]} and {available_spots[1]} are available."
                    else:
                        announcement = f"{available_spots[0]}, {available_spots[1]}, and {available_spots[2]} are available."
            
            if announcement and announcement != self.last_parking_status:
                self.speak_text(announcement)
                self.last_audio_time = current_time
                self.last_parking_status = announcement
    
    def test_webcam(self):
        """Test if webcam is accessible"""
        try:
            # Try different camera indices
            for camera_id in [0, 1, -1]:
                try:
                    cap = cv2.VideoCapture(camera_id)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            cap.release()
                            messagebox.showinfo("Webcam Test", 
                                              f"✅ Webcam found at index {camera_id}\n"
                                              f"Resolution: {frame.shape[1]}x{frame.shape[0]}")
                            return
                        cap.release()
                except:
                    continue
            
            messagebox.showerror("Webcam Test", 
                               "❌ No webcam found.\n\n"
                               "Troubleshooting:\n"
                               "1. Check if webcam is connected\n"
                               "2. Check if webcam is being used by another app\n"
                               "3. Try running as administrator\n"
                               "4. Check camera permissions")
        except Exception as e:
            messagebox.showerror("Webcam Test", f"Error testing webcam: {str(e)}")
    
    def update_confidence(self, val):
        """Update confidence threshold label"""
        self.confidence_label.config(text=f"{float(val):.2f}")
        self.confidence_threshold = float(val)
    
    def update_iou(self, val):
        """Update IOU threshold label"""
        self.iou_label.config(text=f"{float(val):.2f}")
        self.iou_threshold = float(val)
    
    def browse_model(self):
        """Browse for model file"""
        file_path = filedialog.askopenfilename(
            title="Select YOLO Model",
            filetypes=[("PyTorch files", "*.pt"), ("All files", "*.*")]
        )
        if file_path:
            self.model_path_var.set(file_path)
            self.model_path = file_path
    
    def load_model(self):
        """Load YOLO model"""
        try:
            self.model_status.config(text="⏳ Loading model...")
            self.root.update()
            
            self.model = YOLO(self.model_path)
            
            self.model_status.config(text="✅ Model loaded successfully", foreground='green')
            
            # Enable play button if video is selected
            self.check_play_button_state()
            
            self.status_bar.config(text=f"Model loaded from {self.model_path}")
            self.speak_text("Model loaded successfully")
            
            # Display model info
            print(f"\n📊 Model Information:")
            print(f"   Model path: {self.model_path}")
            print(f"   Classes: {self.model.names}")
            
        except Exception as e:
            self.model_status.config(text=f"❌ Failed to load model", foreground='red')
            messagebox.showerror("Model Error", f"Failed to load model:\n{str(e)}")
    
    def select_video(self):
        """Select video file"""
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv")]
        )
        
        if file_path:
            self.video_path = file_path
            self.is_webcam = False
            self.video_path_label.config(text=f"Video: {os.path.basename(file_path)}")
            
            # Get video info
            cap = cv2.VideoCapture(file_path)
            if cap.isOpened():
                self.video_fps = cap.get(cv2.CAP_PROP_FPS)
                self.video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                video_duration = self.video_total_frames / self.video_fps if self.video_fps > 0 else 0
                
                # Update time label
                total_time_str = time.strftime('%M:%S', time.gmtime(video_duration))
                self.time_label.config(text=f"00:00 / {total_time_str}")
                
                # Show first frame
                self.show_video_preview(file_path)
                
                self.speak_text(f"Video loaded. Duration {total_time_str} minutes.")
            else:
                messagebox.showerror("Error", "Failed to open video file")
            
            cap.release()
            
            # Check if play button should be enabled
            self.check_play_button_state()
    
    def start_webcam(self):
        """Start webcam mode"""
        # Test webcam first
        cap = None
        camera_id = 0
        
        try:
            # Try camera 0
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    self.video_path = camera_id
                    self.is_webcam = True
                    self.video_path_label.config(text=f"Webcam (Camera {camera_id})")
                    self.video_fps = 30  # Assume 30fps for webcam
                    self.time_label.config(text="Live")
                    
                    # Show live preview
                    self.show_webcam_preview()
                    
                    # Check if play button should be enabled
                    self.check_play_button_state()
                    
                    self.speak_text("Webcam initialized successfully")
                    messagebox.showinfo("Webcam", f"✅ Webcam initialized successfully at index {camera_id}")
                else:
                    messagebox.showerror("Webcam Error", "Failed to read from webcam")
            else:
                # Try other camera indices
                for camera_id in [1, 2]:
                    cap = cv2.VideoCapture(camera_id)
                    if cap.isOpened():
                        ret, frame = cap.read()
                        if ret:
                            self.video_path = camera_id
                            self.is_webcam = True
                            self.video_path_label.config(text=f"Webcam (Camera {camera_id})")
                            self.video_fps = 30
                            self.time_label.config(text="Live")
                            self.show_webcam_preview()
                            self.check_play_button_state()
                            self.speak_text("Webcam initialized successfully")
                            messagebox.showinfo("Webcam", f"✅ Webcam initialized successfully at index {camera_id}")
                            return
                        cap.release()
                
                messagebox.showerror("Webcam Error", 
                                   "❌ Could not access webcam.\n\n"
                                   "Troubleshooting:\n"
                                   "1. Check if webcam is connected\n"
                                   "2. Close other apps using camera\n"
                                   "3. Check camera permissions\n"
                                   "4. Try running as administrator")
        except Exception as e:
            messagebox.showerror("Webcam Error", f"Error accessing webcam: {str(e)}")
        finally:
            if cap:
                cap.release()
    
    def show_webcam_preview(self):
        """Show live webcam preview"""
        try:
            cap = cv2.VideoCapture(self.video_path)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Convert to PIL Image
                    image = Image.fromarray(frame_rgb)
                    
                    # Resize to fit display
                    display_size = (900, 600)
                    image.thumbnail(display_size, Image.Resampling.LANCZOS)
                    
                    # Convert to PhotoImage
                    photo = ImageTk.PhotoImage(image)
                    
                    # Update label
                    self.video_label.config(image=photo, text='')
                    self.video_label.image = photo
                    
                    self.status_bar.config(text="Webcam preview ready")
                cap.release()
        except Exception as e:
            print(f"Webcam preview error: {e}")
    
    def show_video_preview(self, video_path):
        """Show first frame of video as preview"""
        try:
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL Image
                image = Image.fromarray(frame_rgb)
                
                # Resize to fit display
                display_size = (900, 600)
                image.thumbnail(display_size, Image.Resampling.LANCZOS)
                
                # Convert to PhotoImage
                photo = ImageTk.PhotoImage(image)
                
                # Update label
                self.video_label.config(image=photo, text='')
                self.video_label.image = photo
                
        except Exception as e:
            print(f"Preview error: {e}")
    
    def check_play_button_state(self):
        """Check if play button should be enabled"""
        if self.model is not None and self.video_path is not None:
            self.play_btn.config(state='normal')
        else:
            self.play_btn.config(state='disabled')
    
    def start_detection(self):
        """Start video detection"""
        if self.model is None:
            messagebox.showerror("Error", "Please load a model first")
            return
        
        if self.video_path is None:
            messagebox.showerror("Error", "Please select a video file or start webcam")
            return
        
        # Stop any existing detection thread
        if self.processing_thread and self.processing_thread.is_alive():
            self.detection_active = False
            time.sleep(0.5)
        
        self.detection_active = True
        self.paused = False
        self.last_audio_time = 0  # Reset audio timer
        self.last_parking_status = None
        
        # Update button states
        self.play_btn.config(state='disabled')
        self.pause_btn.config(state='normal')
        self.stop_btn.config(state='normal')
        
        # Start detection thread
        self.processing_thread = threading.Thread(target=self.process_video, daemon=True)
        self.processing_thread.start()
        
        self.speak_text("Detection started")
        self.status_bar.config(text="Detection started")
    
    def pause_detection(self):
        """Pause video detection"""
        self.paused = not self.paused
        if self.paused:
            self.pause_btn.config(text="▶ Resume")
            self.status_bar.config(text="Paused")
            self.speak_text("Detection paused")
        else:
            self.pause_btn.config(text="⏸ Pause")
            self.status_bar.config(text="Resumed")
            self.speak_text("Detection resumed")
    
    def stop_detection(self):
        """Stop video detection"""
        self.detection_active = False
        self.paused = False
        
        # Wait for thread to finish
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        
        # Update button states
        self.play_btn.config(state='normal')
        self.pause_btn.config(state='disabled', text="⏸ Pause")
        self.stop_btn.config(state='disabled')
        
        # Reset progress
        self.progress_var.set(0)
        
        self.speak_text("Detection stopped")
        self.status_bar.config(text="Detection stopped")
        
        # Show statistics summary
        if self.stats['total_frames'] > 0:
            self.show_statistics_summary()
    
    def process_video(self):
        """Process video frames with detection"""
        # Open video capture
        try:
            if self.is_webcam:
                print(f"Opening webcam with ID: {self.video_path}")
                cap = cv2.VideoCapture(self.video_path)
                if not cap.isOpened():
                    # Try alternative indices
                    for camera_id in [0, 1, 2]:
                        cap = cv2.VideoCapture(camera_id)
                        if cap.isOpened():
                            self.video_path = camera_id
                            print(f"Using camera ID: {camera_id}")
                            break
                
                # Set webcam properties
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
            else:
                cap = cv2.VideoCapture(self.video_path)
            
            if not cap.isOpened():
                self.root.after(0, lambda: messagebox.showerror("Error", 
                               "Failed to open video source"))
                self.root.after(0, self.stop_detection)
                return
            
            frame_count = 0
            frame_skip = self.frame_skip_var.get()
            
            # Reset statistics
            self.stats = {
                'total_frames': 0,
                'detections': defaultdict(int),
                'parking_available_count': defaultdict(int)
            }
            self.parking_history = []
            
            prev_time = time.time()
            fps_display = 0
            
            while self.detection_active:
                if self.paused:
                    time.sleep(0.1)
                    continue
                
                ret, frame = cap.read()
                if not ret:
                    if self.is_webcam:
                        # For webcam, just wait and retry
                        time.sleep(0.01)
                        continue
                    else:
                        break
                
                frame_count += 1
                
                # Update progress for video files
                if not self.is_webcam and self.video_total_frames > 0:
                    progress = (frame_count / self.video_total_frames) * 100
                    self.progress_var.set(progress)
                    
                    # Update time display
                    current_time = frame_count / self.video_fps if self.video_fps > 0 else 0
                    total_time = self.video_total_frames / self.video_fps if self.video_fps > 0 else 0
                    time_str = f"{time.strftime('%M:%S', time.gmtime(current_time))} / {time.strftime('%M:%S', time.gmtime(total_time))}"
                    self.root.after(0, lambda: self.time_label.config(text=time_str))
                
                # Process every N frames for performance
                if frame_count % frame_skip == 0:
                    # Calculate FPS
                    current_time = time.time()
                    fps_display = 1 / (current_time - prev_time) if prev_time > 0 else 0
                    prev_time = current_time
                    
                    try:
                        # Run detection
                        results = self.model.predict(
                            source=frame,
                            conf=self.confidence_threshold,
                            iou=self.iou_threshold,
                            verbose=False,
                            device='cpu'  # Use CPU for stability
                        )
                        
                        # Process results
                        processed_frame, parking_status, detection_counts = self.process_detections(
                            results, frame, fps_display, frame_count
                        )
                        
                        # Update statistics
                        self.stats['total_frames'] += 1
                        for class_name, count in detection_counts.items():
                            self.stats['detections'][class_name] += count
                        
                        # Track parking availability history
                        self.parking_history.append(parking_status)
                        if len(self.parking_history) > 100:  # Keep last 100 frames
                            self.parking_history.pop(0)
                        
                        # Announce parking status with audio
                        self.announce_parking_status(parking_status)
                        
                        # Update display
                        self.root.after(0, self.update_display, processed_frame)
                        self.root.after(0, self.update_statistics)
                        
                    except Exception as e:
                        print(f"Detection error: {e}")
                
                # Small delay to prevent overwhelming the GUI
                time.sleep(0.01)
            
            cap.release()
            
        except Exception as e:
            print(f"Video processing error: {e}")
            self.root.after(0, lambda: messagebox.showerror("Error", 
                           f"Video processing error: {str(e)}"))
        
        self.root.after(0, self.stop_detection)
    
    def process_detections(self, results, frame, fps, frame_count):
        """Process YOLO detection results"""
        # Get annotated frame
        annotated_frame = results[0].plot()
        
        # Add information overlay
        cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        source_text = "WEBCAM" if self.is_webcam else "VIDEO"
        cv2.putText(annotated_frame, f"Source: {source_text}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add audio status
        audio_text = "Audio: ON" if self.audio_enabled.get() else "Audio: OFF"
        audio_color = (0, 255, 0) if self.audio_enabled.get() else (0, 0, 255)
        cv2.putText(annotated_frame, audio_text, (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, audio_color, 2)
        
        # Extract detection information
        boxes = results[0].boxes
        detection_counts = defaultdict(int)
        parking_status = {
            'Parking 1': False,
            'Parking 2': False,
            'Parking 3': False,
            'Full': False
        }
        
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls[0])
                class_name = self.class_names.get(class_id, f"Class {class_id}")
                confidence = float(box.conf[0])
                
                detection_counts[class_name] += 1
                
                # Update parking status
                if class_id == 0:
                    parking_status['Parking 1'] = True
                elif class_id == 1:
                    parking_status['Parking 2'] = True
                elif class_id == 2:
                    parking_status['Parking 3'] = True
                elif class_id == 3:
                    parking_status['Full'] = True
        
        # Store current detections for statistics
        self.current_detection_count = detection_counts
        
        # Add status indicator
        if parking_status['Full']:
            status_text = "PARKING FULL"
            status_color = (0, 0, 255)
        elif any([parking_status['Parking 1'], parking_status['Parking 2'], parking_status['Parking 3']]):
            status_text = "PARKING AVAILABLE"
            status_color = (0, 255, 0)
        else:
            status_text = "NO DETECTIONS"
            status_color = (128, 128, 128)
        
        # Add status to frame
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = annotated_frame.shape[1] - text_size[0] - 20
        cv2.putText(annotated_frame, status_text, (text_x, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        return annotated_frame, parking_status, detection_counts
    
    def update_display(self, frame):
        """Update video display with new frame"""
        try:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            image = Image.fromarray(frame_rgb)
            
            # Resize to fit display while maintaining aspect ratio
            display_size = (1000, 700)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Update label
            self.video_label.config(image=photo, text='')
            self.video_label.image = photo
            
        except Exception as e:
            print(f"Display update error: {e}")
    
    def update_statistics(self):
        """Update statistics display"""
        self.stats_text.delete(1.0, tk.END)
        
        self.stats_text.insert(tk.END, "📊 LIVE STATISTICS\n")
        self.stats_text.insert(tk.END, "=" * 40 + "\n\n")
        
        # Source info
        source = "Webcam" if self.is_webcam else "Video File"
        self.stats_text.insert(tk.END, f"Source: {source}\n")
        self.stats_text.insert(tk.END, f"Frames: {self.stats['total_frames']}\n\n")
        
        # Current detections
        self.stats_text.insert(tk.END, "Current Detections:\n")
        if hasattr(self, 'current_detection_count') and self.current_detection_count:
            for class_name, count in self.current_detection_count.items():
                if count > 0:
                    emoji = "🟢" if "AVAILABLE" in class_name else "🔴"
                    self.stats_text.insert(tk.END, f"{emoji} {class_name}: {count}\n")
        else:
            self.stats_text.insert(tk.END, "   No detections\n")
        
        self.stats_text.insert(tk.END, "\n")
        
        # Parking availability trend
        if self.parking_history:
            self.stats_text.insert(tk.END, "Parking Trend (last 10 frames):\n")
            
            # Show last 10 frames as a simple bar
            recent = self.parking_history[-10:]
            
            if recent:
                full_count = sum(1 for p in recent if p['Full'])
                p1_count = sum(1 for p in recent if p['Parking 1'])
                p2_count = sum(1 for p in recent if p['Parking 2'])
                p3_count = sum(1 for p in recent if p['Parking 3'])
                
                self.stats_text.insert(tk.END, f"   Full: {'█' * full_count}{'░' * (10-full_count)}\n")
                self.stats_text.insert(tk.END, f"   P1:   {'█' * p1_count}{'░' * (10-p1_count)}\n")
                self.stats_text.insert(tk.END, f"   P2:   {'█' * p2_count}{'░' * (10-p2_count)}\n")
                self.stats_text.insert(tk.END, f"   P3:   {'█' * p3_count}{'░' * (10-p3_count)}\n")
        
        self.stats_text.insert(tk.END, "\n" + "=" * 40)
    
    def show_statistics_summary(self):
        """Show summary statistics when detection stops"""
        summary = tk.Toplevel(self.root)
        summary.title("Detection Summary")
        summary.geometry("500x450")
        
        text_widget = tk.Text(summary, wrap=tk.WORD, padx=10, pady=10)
        text_widget.pack(fill=tk.BOTH, expand=True)
        
        text_widget.insert(tk.END, "📊 DETECTION SUMMARY\n")
        text_widget.insert(tk.END, "=" * 50 + "\n\n")
        
        text_widget.insert(tk.END, f"Total frames processed: {self.stats['total_frames']}\n")
        text_widget.insert(tk.END, f"Source: {'Webcam' if self.is_webcam else 'Video file'}\n\n")
        
        text_widget.insert(tk.END, "Detection Counts:\n")
        if self.stats['detections']:
            for class_name, count in self.stats['detections'].items():
                if count > 0:
                    emoji = "🟢" if "AVAILABLE" in class_name else "🔴"
                    text_widget.insert(tk.END, f"{emoji} {class_name}: {count}\n")
        else:
            text_widget.insert(tk.END, "   No detections recorded\n")
        
        # Calculate average parking availability
        if self.parking_history:
            text_widget.insert(tk.END, "\nParking Availability (%):\n")
            
            full_pct = sum(1 for p in self.parking_history if p['Full']) / len(self.parking_history) * 100
            p1_pct = sum(1 for p in self.parking_history if p['Parking 1']) / len(self.parking_history) * 100
            p2_pct = sum(1 for p in self.parking_history if p['Parking 2']) / len(self.parking_history) * 100
            p3_pct = sum(1 for p in self.parking_history if p['Parking 3']) / len(self.parking_history) * 100
            
            text_widget.insert(tk.END, f"   Full: {full_pct:.1f}%\n")
            text_widget.insert(tk.END, f"   P1 Available: {p1_pct:.1f}%\n")
            text_widget.insert(tk.END, f"   P2 Available: {p2_pct:.1f}%\n")
            text_widget.insert(tk.END, f"   P3 Available: {p3_pct:.1f}%\n")
        
        text_widget.insert(tk.END, "\n" + "=" * 50)
        text_widget.config(state='disabled')
        
        # Add close button
        ttk.Button(summary, text="Close", command=summary.destroy).pack(pady=10)
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        self.audio_thread_running = False
        if hasattr(self, 'audio_thread'):
            self.audio_thread.join(timeout=1.0)
        if hasattr(self, 'tts_engine'):
            self.tts_engine.stop()

def main():
    root = tk.Tk()
    
    # Update model path to your trained model
    model_path = 'runs/detect/parking_detector/weights/best.pt'  # Change this to your model path
    
    app = ParkingSlotVideoTester(root, model_path)
    root.mainloop()

if __name__ == "__main__":
    main()

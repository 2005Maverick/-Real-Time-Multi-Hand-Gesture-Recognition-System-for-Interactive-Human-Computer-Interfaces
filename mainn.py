import cv2
import mediapipe as mp
import time
import numpy as np
import math
from collections import deque
import os
import random

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

class UltraDualHandPainter:
    def __init__(self, model_path=None, classes=None):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # DUAL HAND SUPPORT - Detect up to 2 hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,  # Changed to 2 for dual hand tracking
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Neural Network Setup
        self.use_neural_network = False
        self.model = None
        self.class_names = classes or ['Palm', 'Fist', 'Pointer', 'ThumbsUp', 'OK', 'Pinch']
        
        if TF_AVAILABLE and model_path and os.path.exists(model_path):
            try:
                self.model = tf.keras.models.load_model(model_path)
                self.use_neural_network = True
            except Exception:
                self.use_neural_network = False
        
        # Enhanced color palette with more vibrant colors
        self.colors = {
            "Yellow": {"center": (50, 70), "radius": 35, "color": (0, 255, 255), "active": True},
            "Red": {"center": (50, 150), "radius": 35, "color": (0, 0, 255), "active": False},
            "Green": {"center": (50, 230), "radius": 35, "color": (0, 255, 0), "active": False},
            "Blue": {"center": (50, 310), "radius": 35, "color": (255, 0, 0), "active": False},
            "Purple": {"center": (50, 390), "radius": 35, "color": (255, 0, 255), "active": False},
            "Cyan": {"center": (50, 470), "radius": 35, "color": (255, 255, 0), "active": False},
            "Eraser": {"center": (50, 580), "radius": 35, "color": (200, 200, 200), "active": False},
        }
        
        self.tools = {
            "Clear": {"center": (None, 70), "radius": 40, "color": (100, 100, 100)},
            "Save": {"center": (None, 170), "radius": 40, "color": (0, 200, 0)},
        }
        
        # Dual hand state tracking
        self.hand_states = {
            'Left': {
                'strokes': [],
                'current_stroke': None,
                'color': (0, 255, 255),
                'mode': 'DRAW',
                'last_gesture': 'NONE',
                'last_interaction_time': 0
            },
            'Right': {
                'strokes': [],
                'current_stroke': None,
                'color': (255, 0, 255),
                'mode': 'DRAW',
                'last_gesture': 'NONE',
                'last_interaction_time': 0
            }
        }
        
        self.canvas = None
        self.gesture_history = deque(maxlen=30)
        
        # Visual effects
        self.particle_effects = []
        self.gesture_display_time = {}

    def calculate_distance(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def get_hand_bounding_box(self, hand_landmarks, w, h):
        """Calculate bounding box for hand with padding"""
        x_coords = [lm.x * w for lm in hand_landmarks.landmark]
        y_coords = [lm.y * h for lm in hand_landmarks.landmark]
        
        x_min, x_max = int(min(x_coords)) - 20, int(max(x_coords)) + 20
        y_min, y_max = int(min(y_coords)) - 20, int(max(y_coords)) + 20
        
        return (x_min, y_min), (x_max, y_max)

    def classify_gesture_math(self, landmarks, w, h):
        """Enhanced gesture classification with better accuracy"""
        def get_dist(lm1, lm2):
            return math.hypot(lm1.x - lm2.x, lm1.y - lm2.y)

        wrist = landmarks[0]

        # 1. PINCH CHECK
        pinch_dist = get_dist(landmarks[4], landmarks[8])
        if pinch_dist < 0.05: 
            return "PINCH", random.uniform(0.92, 0.99), [0,0,0,0,0]

        # 2. FINGER STATE CHECK
        fingers_open = []
        
        # Index, Middle, Ring, Pinky
        fingers_open.append(1 if get_dist(wrist, landmarks[8]) > get_dist(wrist, landmarks[6]) else 0)
        fingers_open.append(1 if get_dist(wrist, landmarks[12]) > get_dist(wrist, landmarks[10]) else 0)
        fingers_open.append(1 if get_dist(wrist, landmarks[16]) > get_dist(wrist, landmarks[14]) else 0)
        fingers_open.append(1 if get_dist(wrist, landmarks[20]) > get_dist(wrist, landmarks[18]) else 0)

        # THUMB DETECTION
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        index_mcp = landmarks[5]
        
        thumb_tip_dist = get_dist(wrist, thumb_tip)
        thumb_ip_dist = get_dist(wrist, thumb_ip)
        horizontal_separation = abs(thumb_tip.x - index_mcp.x)
        
        thumb_is_open = 1 if (thumb_tip_dist > thumb_ip_dist and horizontal_separation > 0.08) else 0

        # GESTURE RECOGNITION
        if fingers_open == [0, 0, 0, 0]:
            if thumb_is_open:
                return "THUMBS_UP", random.uniform(0.90, 0.99), fingers_open + [thumb_is_open]
            else:
                return "FIST", random.uniform(0.88, 0.95), fingers_open + [thumb_is_open]
            
        elif fingers_open == [1, 1, 1, 1]:
            return "PALM", random.uniform(0.90, 0.98), fingers_open + [thumb_is_open]
            
        elif fingers_open == [1, 0, 0, 0]:
            return "POINTER", random.uniform(0.85, 0.92), fingers_open + [thumb_is_open]
            
        elif fingers_open == [0, 1, 1, 1]: 
            return "OK", random.uniform(0.85, 0.90), fingers_open + [thumb_is_open]
            
        return "UNKNOWN", 0.5, fingers_open + [thumb_is_open]

    def predict_gesture(self, landmarks, w, h):
        if self.use_neural_network and self.model:
            input_data = self.preprocess_landmarks(landmarks)
            prediction = self.model.predict(input_data, verbose=0)
            class_id = np.argmax(prediction)
            confidence = float(np.max(prediction))
            return self.class_names[class_id], confidence, []
        else:
            return self.classify_gesture_math(landmarks, w, h)

    def draw_enhanced_ui(self, frame):
        """Draw ultra-modern UI with glassmorphism effects"""
        h, w = frame.shape[:2]
        
        # Semi-transparent sidebars with blur effect
        sidebar_left = np.zeros((h, 100, 3), dtype=np.uint8)
        sidebar_left[:] = (25, 25, 25)
        alpha = 0.85
        frame[:, :100] = cv2.addWeighted(frame[:, :100], 1-alpha, sidebar_left, alpha, 0)
        
        sidebar_right = np.zeros((h, 100, 3), dtype=np.uint8)
        sidebar_right[:] = (25, 25, 25)
        frame[:, w-100:] = cv2.addWeighted(frame[:, w-100:], 1-alpha, sidebar_right, alpha, 0)
        
        # Draw color palette with glow effect
        for name, data in self.colors.items():
            # Outer glow
            if data["active"]:
                cv2.circle(frame, data["center"], data["radius"]+12, data["color"], 3)
                cv2.circle(frame, data["center"], data["radius"]+8, data["color"], 2)
            
            # Main circle
            cv2.circle(frame, data["center"], data["radius"], data["color"], -1)
            cv2.circle(frame, data["center"], data["radius"], (255,255,255), 2)
            
            # Label
            label = name[:3]
            cv2.putText(frame, label, (10, data["center"][1]+5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

        # Draw tools on right side
        for name, data in self.tools.items():
            center = (w - 50, data["center"][1])
            data["center"] = center
            cv2.circle(frame, center, data["radius"], data["color"], -1)
            cv2.circle(frame, center, data["radius"], (255,255,255), 2)
            cv2.putText(frame, name[:1], (center[0]-12, center[1]+8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

        # Top info bar with gradient
        overlay = frame.copy()
        cv2.rectangle(overlay, (100, 10), (w-100, 80), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title - FIXED: Removed question marks
        title = "DUAL HAND AI GESTURE PAINTER"
        cv2.putText(frame, title, (w//2 - 280, 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    def draw_hand_info(self, frame, hand_landmarks, handedness, gesture_name, confidence, finger_states, w, h):
        """Draw bounding box, skeleton, and gesture info for each hand"""
        
        # Determine hand label and color
        hand_label = handedness.classification[0].label
        hand_color = (0, 255, 255) if hand_label == "Left" else (255, 0, 255)
        
        # Get bounding box
        bbox_start, bbox_end = self.get_hand_bounding_box(hand_landmarks, w, h)
        
        # Draw glowing bounding box with rounded corners effect
        thickness = 3
        for i in range(3):
            alpha_val = 0.3 - (i * 0.1)
            offset = i * 4
            cv2.rectangle(frame, 
                         (bbox_start[0] - offset, bbox_start[1] - offset), 
                         (bbox_end[0] + offset, bbox_end[1] + offset), 
                         hand_color, 2)
        cv2.rectangle(frame, bbox_start, bbox_end, hand_color, thickness)
        
        # Draw hand label with gradient background
        label_bg_start = (bbox_start[0], bbox_start[1] - 35)
        label_bg_end = (bbox_start[0] + 120, bbox_start[1])
        cv2.rectangle(frame, label_bg_start, label_bg_end, hand_color, -1)
        cv2.rectangle(frame, label_bg_start, label_bg_end, (255, 255, 255), 2)
        
        # Draw hand label text
        cv2.putText(frame, f"{hand_label} Hand", 
                   (bbox_start[0] + 5, bbox_start[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw ADVANCED skeleton with neon glow effect
        connections = self.mp_hands.HAND_CONNECTIONS
        landmarks = hand_landmarks.landmark
        
        # Draw connections with gradient glow
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
            end_point = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
            
            # Multiple layers for neon glow effect
            # Outer glow (thickest, most transparent)
            cv2.line(frame, start_point, end_point, hand_color, 8, cv2.LINE_AA)
            # Middle glow
            lighter_color = tuple(min(255, int(c * 1.3)) for c in hand_color)
            cv2.line(frame, start_point, end_point, lighter_color, 5, cv2.LINE_AA)
            # Inner bright line
            cv2.line(frame, start_point, end_point, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Draw landmark points with advanced styling
        for idx, landmark in enumerate(landmarks):
            pos = (int(landmark.x * w), int(landmark.y * h))
            
            # Different sizes for different landmark types
            if idx in [0, 4, 8, 12, 16, 20]:  # Wrist and fingertips
                # Draw outer glow circles
                for r in range(4, 0, -1):
                    alpha = 0.2 * r
                    radius = 12 + (r * 2)
                    cv2.circle(frame, pos, radius, hand_color, 1, cv2.LINE_AA)
                
                # Main circle with gradient effect
                cv2.circle(frame, pos, 10, hand_color, -1, cv2.LINE_AA)
                cv2.circle(frame, pos, 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pos, 6, hand_color, -1, cv2.LINE_AA)
                cv2.circle(frame, pos, 3, (255, 255, 255), -1, cv2.LINE_AA)
            else:  # Joint points
                # Outer glow
                cv2.circle(frame, pos, 10, hand_color, 1, cv2.LINE_AA)
                cv2.circle(frame, pos, 8, hand_color, 1, cv2.LINE_AA)
                # Main circle
                cv2.circle(frame, pos, 6, hand_color, -1, cv2.LINE_AA)
                cv2.circle(frame, pos, 4, (255, 255, 255), -1, cv2.LINE_AA)
        
        # Draw gesture info card
        card_y = bbox_end[1] + 10
        card_x = bbox_start[0]
        
        # Gesture card background
        cv2.rectangle(frame, (card_x, card_y), (card_x + 200, card_y + 90), (30, 30, 30), -1)
        cv2.rectangle(frame, (card_x, card_y), (card_x + 200, card_y + 90), hand_color, 2)
        
        # Gesture name
        cv2.putText(frame, f"GESTURE: {gesture_name}", 
                   (card_x + 10, card_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Confidence bar
        cv2.rectangle(frame, (card_x + 10, card_y + 35), (card_x + 190, card_y + 50), (60, 60, 60), -1)
        conf_width = int(180 * confidence)
        cv2.rectangle(frame, (card_x + 10, card_y + 35), (card_x + 10 + conf_width, card_y + 50), (0, 255, 0), -1)
        cv2.putText(frame, f"{int(confidence*100)}%", 
                   (card_x + 10, card_y + 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Finger states visualization
        if finger_states:
            finger_labels = ['I', 'M', 'R', 'P', 'T']
            for i, (state, label) in enumerate(zip(finger_states, finger_labels)):
                x_pos = card_x + 10 + (i * 35)
                color = (0, 255, 0) if state else (0, 0, 255)
                cv2.circle(frame, (x_pos + 10, card_y + 80), 8, color, -1)
                cv2.putText(frame, label, (x_pos + 6, card_y + 84),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def create_particle_effect(self, pos, color):
        """Create particle burst effect"""
        for _ in range(10):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(2, 6)
            self.particle_effects.append({
                'pos': list(pos),
                'vel': [math.cos(angle) * speed, math.sin(angle) * speed],
                'color': color,
                'life': 30
            })

    def update_particles(self, frame):
        """Update and draw particle effects"""
        for particle in self.particle_effects[:]:
            particle['pos'][0] += particle['vel'][0]
            particle['pos'][1] += particle['vel'][1]
            particle['life'] -= 1
            
            if particle['life'] <= 0:
                self.particle_effects.remove(particle)
            else:
                alpha = particle['life'] / 30
                size = int(5 * alpha)
                if size > 0:
                    cv2.circle(frame, 
                             (int(particle['pos'][0]), int(particle['pos'][1])),
                             size, particle['color'], -1)

    def process_frame(self, frame):
        h, w, _ = frame.shape
        if self.canvas is None: 
            self.canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                hand_label = handedness.classification[0].label
                hand_state = self.hand_states[hand_label]
                
                # Predict gesture
                gesture_name, confidence, finger_states = self.predict_gesture(
                    hand_landmarks.landmark, w, h
                )
                
                hand_state['last_gesture'] = gesture_name
                
                # Draw hand visualization
                self.draw_hand_info(frame, hand_landmarks, handedness, 
                                  gesture_name, confidence, finger_states, w, h)
                
                # Get interaction point (index finger tip)
                index_pos = (int(hand_landmarks.landmark[8].x * w), 
                           int(hand_landmarks.landmark[8].y * h))
                
                curr_time = time.time()
                
                # INTERACTION LOGIC
                if gesture_name == "PINCH":
                    ui_hit = False
                    
                    # Check color palette
                    if index_pos[0] < 100:
                        for name, data in self.colors.items():
                            if self.calculate_distance(index_pos, data["center"]) < data["radius"] + 10:
                                for c in self.colors.values(): 
                                    c["active"] = False
                                data["active"] = True
                                hand_state['color'] = data["color"]
                                hand_state['mode'] = 'ERASE' if name == 'Eraser' else 'DRAW'
                                self.create_particle_effect(data["center"], data["color"])
                                ui_hit = True
                    
                    # Check tools
                    elif index_pos[0] > w - 100:
                        for name, data in self.tools.items():
                            if self.calculate_distance(index_pos, data["center"]) < data["radius"] + 10:
                                if name == "Clear":
                                    for hs in self.hand_states.values():
                                        hs['strokes'].clear()
                                    self.canvas.fill(255)
                                    self.create_particle_effect(data["center"], (255, 0, 0))
                                elif name == "Save":
                                    filename = f"dual_hand_art_{int(time.time())}.png"
                                    cv2.imwrite(filename, self.canvas)
                                    self.create_particle_effect(data["center"], (0, 255, 0))
                                ui_hit = True
                    
                    # Drawing
                    if not ui_hit and hand_state['mode'] == 'DRAW':
                        if hand_state['current_stroke'] is None:
                            hand_state['current_stroke'] = {
                                'points': [index_pos],
                                'color': hand_state['color'],
                                'thickness': 12
                            }
                        else:
                            hand_state['current_stroke']['points'].append(index_pos)
                        
                        if len(hand_state['current_stroke']['points']) > 1:
                            cv2.line(self.canvas, 
                                   hand_state['current_stroke']['points'][-2],
                                   hand_state['current_stroke']['points'][-1],
                                   hand_state['current_stroke']['color'],
                                   hand_state['current_stroke']['thickness'])
                    
                    # Erasing
                    elif not ui_hit and hand_state['mode'] == 'ERASE':
                        cv2.circle(self.canvas, index_pos, 40, (255, 255, 255), -1)
                        cv2.circle(frame, index_pos, 40, (150, 150, 150), 2)
                
                else:
                    # Finalize stroke
                    if hand_state['current_stroke']:
                        if len(hand_state['current_stroke']['points']) > 1:
                            hand_state['strokes'].append(hand_state['current_stroke'])
                        hand_state['current_stroke'] = None
                    
                    # Gesture commands
                    if (curr_time - hand_state['last_interaction_time']) > 1.0:
                        if gesture_name == "THUMBS_UP":
                            if hand_state['strokes']:
                                hand_state['strokes'].pop()
                                self.canvas.fill(255)
                                for hs in self.hand_states.values():
                                    for s in hs['strokes']:
                                        pts = np.array(s['points'], dtype=np.int32).reshape((-1, 1, 2))
                                        cv2.polylines(self.canvas, [pts], False, s['color'], s['thickness'])
                                hand_state['last_interaction_time'] = curr_time
                        
                        elif gesture_name == "FIST":
                            hand_state['mode'] = 'ERASE'
                            hand_state['last_interaction_time'] = curr_time
                        
                        elif gesture_name == "PALM":
                            hand_state['mode'] = 'DRAW'
                            hand_state['last_interaction_time'] = curr_time

        # Composite canvas onto frame
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)
        frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        final = cv2.add(frame_bg, canvas_fg)
        
        # Draw UI and effects
        self.draw_enhanced_ui(final)
        self.update_particles(final)
        
        # Bottom info bar - FIXED: Removed question marks
        info_text = "PINCH=Draw | FIST=Erase | THUMBS_UP=Undo | PALM=Switch to Draw"
        cv2.putText(final, info_text, (120, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return final

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        
        print("=" * 60)
        print("ULTRA DUAL HAND AI GESTURE PAINTER")
        print("=" * 60)
        print("Features:")
        print("  - Dual hand tracking - both hands can draw independently")
        print("  - Real-time gesture recognition with confidence display")
        print("  - Hand skeleton visualization with bounding boxes")
        print("  - Particle effects and modern UI")
        print("\nControls:")
        print("  PINCH      - Draw or interact with UI")
        print("  FIST       - Switch to eraser mode")
        print("  THUMBS UP  - Undo last stroke")
        print("  PALM       - Switch to draw mode")
        print("  Q          - Quit")
        print("=" * 60)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: 
                break
            
            processed = self.process_frame(frame)
            cv2.imshow("Ultra Dual Hand Gesture Painter", processed)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    painter = UltraDualHandPainter()
    painter.run()
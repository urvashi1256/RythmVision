import socket
import cv2
import mediapipe as mp
import json
import numpy as np
import time
import math
from collections import deque

class DancingAI:
    def __init__(self):
        # MediaPipe setup
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.mp_face = mp.solutions.face_mesh
        
        self.pose = self.mp_pose.Pose(
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_mesh = self.mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5
        )
        
        # UDP socket for Unity integration
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server_address = ('127.0.0.1', 5050)
        
        # Movement analysis variables
        self.movement_history = deque(maxlen=30)  # Store last 30 frames
        self.pose_history = deque(maxlen=10)
        self.energy_level = 0
        self.rhythm_score = 0
        self.balance_score = 0
        self.movement_count = 0
        
        # Dance move classification
        self.dance_moves = []
        self.current_emotion = "😊"
        
        # Visualization modes
        self.visualization_mode = 0  # 0: skeleton, 1: cartoon, 2: mesh, 3: artistic
        self.show_metrics = True
        
        print("🎭 Dancing AI Initialized!")
        print("Controls:")
        print("  'q' - Quit")
        print("  'v' - Switch visualization mode")
        print("  'm' - Toggle metrics display")
        print("  'r' - Reset movement counters")

    def calculate_movement_metrics(self, current_landmarks, previous_landmarks):
        """Calculate energy, rhythm, and balance scores"""
        if not previous_landmarks:
            return
            
        total_movement = 0
        left_movement = 0
        right_movement = 0
        
        # Calculate total movement
        for i, (curr, prev) in enumerate(zip(current_landmarks, previous_landmarks)):
            dx = curr.x - prev.x
            dy = curr.y - prev.y
            dz = curr.z - prev.z
            movement = math.sqrt(dx*dx + dy*dy + dz*dz)
            total_movement += movement
            
            # Track left vs right movement for balance
            if i in [11, 13, 15, 23, 25, 27, 29, 31]:  # Left side joints
                left_movement += movement
            elif i in [12, 14, 16, 24, 26, 28, 30, 32]:  # Right side joints
                right_movement += movement
        
        # Store movement history
        self.movement_history.append(total_movement)
        
        # Calculate energy level (0-100)
        self.energy_level = min(100, int(total_movement * 1000))
        
        # Calculate rhythm score (consistency of movement)
        if len(self.movement_history) >= 10:
            recent_movements = list(self.movement_history)[-10:]
            avg_movement = sum(recent_movements) / len(recent_movements)
            variance = sum((m - avg_movement) ** 2 for m in recent_movements) / len(recent_movements)
            self.rhythm_score = max(0, min(100, int(100 - variance * 10000)))
        
        # Calculate balance score (symmetry)
        if left_movement + right_movement > 0:
            balance_ratio = min(left_movement, right_movement) / max(left_movement, right_movement)
            self.balance_score = int(balance_ratio * 100)
        
        # Count significant movements
        if total_movement > 0.02:
            self.movement_count += 1

    def classify_dance_moves(self):
        """Classify current movement into dance categories"""
        moves = []
        
        if self.energy_level > 80:
            moves.append(("High Energy Dance", min(100, self.energy_level + 10)))
            moves.append(("Dynamic Jumps", self.energy_level))
        elif self.energy_level > 60:
            moves.append(("Moderate Flow", self.energy_level))
            moves.append(("Rhythmic Steps", self.rhythm_score))
        elif self.energy_level > 30:
            moves.append(("Gentle Movement", self.energy_level))
            moves.append(("Controlled Poses", self.balance_score))
        elif self.energy_level > 10:
            moves.append(("Subtle Motion", self.energy_level))
            moves.append(("Preparation Stance", max(30, self.balance_score)))
        else:
            moves.append(("Static Position", 100 - self.energy_level))
            moves.append(("Rest Pose", max(20, self.balance_score)))
        
        self.dance_moves = moves

    def detect_face_emotion(self, face_landmarks, w, h):
        """Detect basic emotions from face landmarks"""
        if not face_landmarks or len(face_landmarks.landmark) < 15:
            return "😊"
            
        # Get mouth landmarks (simplified)
        try:
            # Upper and lower lip center points
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]
            lip_distance = abs(upper_lip.y - lower_lip.y)
            
            # Left and right mouth corners
            left_mouth = face_landmarks.landmark[61]
            right_mouth = face_landmarks.landmark[291]
            mouth_width = abs(right_mouth.x - left_mouth.x)
            
            # Simple emotion detection based on mouth shape
            if lip_distance > 0.02:
                return "😮"  # Surprised/Open mouth
            elif mouth_width > 0.03:
                return "😄"  # Happy/Smiling
            else:
                return "😊"  # Neutral/Slight smile
        except:
            return "😊"

    def draw_skeleton_view(self, image, landmarks, w, h):
        """Draw traditional skeleton pose"""
        skeleton = np.zeros_like(image)
        
        # Draw pose connections
        self.mp_drawing.draw_landmarks(
            skeleton,
            landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
            self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
        )
        
        return skeleton

    def draw_cartoon_view(self, image, landmarks, w, h):
        """Draw cartoon-style avatar"""
        cartoon = np.full_like(image, 255)  # White background
        points = {}
        
        # Extract key points
        for idx, lm in enumerate(landmarks.landmark):
            if idx in [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
                x, y = int(lm.x * w), int(lm.y * h)
                points[idx] = (x, y)
        
        # Draw cartoon head
        if 0 in points:
            head_pos = points[0]
            cv2.circle(cartoon, head_pos, 40, (255, 220, 177), -1)  # Head
            cv2.circle(cartoon, (head_pos[0] - 12, head_pos[1] - 8), 5, (0, 0, 0), -1)  # Left eye
            cv2.circle(cartoon, (head_pos[0] + 12, head_pos[1] - 8), 5, (0, 0, 0), -1)  # Right eye
            cv2.ellipse(cartoon, (head_pos[0], head_pos[1] + 10), (15, 8), 0, 0, 180, (255, 0, 0), 2)  # Smile
        
        # Draw body connections with thick colorful lines
        connections = [
            (11, 12, (0, 255, 255)),  # Shoulders
            (11, 23, (0, 255, 0)),    # Left torso
            (12, 24, (0, 255, 0)),    # Right torso  
            (23, 24, (255, 255, 0)),  # Hips
            (11, 13, (255, 0, 255)),  # Left upper arm
            (13, 15, (255, 0, 255)),  # Left forearm
            (12, 14, (255, 0, 255)),  # Right upper arm
            (14, 16, (255, 0, 255)),  # Right forearm
            (23, 25, (0, 100, 255)),  # Left thigh
            (25, 27, (0, 100, 255)),  # Left shin
            (24, 26, (0, 100, 255)),  # Right thigh
            (26, 28, (0, 100, 255)),  # Right shin
        ]
        
        for start_idx, end_idx, color in connections:
            if start_idx in points and end_idx in points:
                cv2.line(cartoon, points[start_idx], points[end_idx], color, 8)
        
        # Draw joints as circles
        for idx, pos in points.items():
            cv2.circle(cartoon, pos, 6, (50, 50, 50), -1)
            
        return cartoon

    def draw_mesh_view(self, image, landmarks, w, h):
        """Draw mesh-style visualization"""
        mesh = np.zeros_like(image)
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark]
        
        # Draw connections with gradient colors
        for i, connection in enumerate(self.mp_pose.POSE_CONNECTIONS):
            p1, p2 = connection
            if p1 < len(points) and p2 < len(points):
                # Color gradient based on connection type
                color_intensity = (i * 255) // len(self.mp_pose.POSE_CONNECTIONS)
                color = (color_intensity, 255 - color_intensity, 128)
                cv2.line(mesh, points[p1], points[p2], color, 3)
        
        # Fill torso area
        torso_indices = [11, 12, 24, 23]
        torso_points = [points[i] for i in torso_indices if i < len(points)]
        if len(torso_points) == 4:
            cv2.fillPoly(mesh, [np.array(torso_points)], (32, 178, 170, 100))
        
        return mesh

    def draw_artistic_view(self, image, landmarks, w, h):
        """Draw artistic particle/trail visualization"""
        artistic = np.zeros_like(image)
        
        # Store current pose for trail effect
        current_pose = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark]
        self.pose_history.append(current_pose)
        
        # Draw trails for key points (hands and feet)
        trail_points = [15, 16, 27, 28]  # Wrists and ankles
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        
        for point_idx, color in zip(trail_points, colors):
            if point_idx < len(current_pose):
                # Draw trail
                for i, pose in enumerate(self.pose_history):
                    if point_idx < len(pose):
                        alpha = i / len(self.pose_history)
                        radius = int(3 + alpha * 7)
                        cv2.circle(artistic, pose[point_idx], radius, color, -1)
        
        # Add energy visualization
        if len(current_pose) > 0:
            center = current_pose[0]  # Use nose as center
            energy_radius = int(self.energy_level)
            cv2.circle(artistic, center, energy_radius, (255, 255, 255), 2)
        
        return artistic

    def draw_metrics_overlay(self, image):
        """Draw movement metrics on image"""
        if not self.show_metrics:
            return image
            
        h, w = image.shape[:2]
        
        # Semi-transparent overlay
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (300, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
        
        # Metrics text
        metrics = [
            f"Energy Level: {self.energy_level}%",
            f"Rhythm Score: {self.rhythm_score}%", 
            f"Balance: {self.balance_score}%",
            f"Movements: {self.movement_count}",
            f"Emotion: {self.current_emotion}"
        ]
        
        for i, metric in enumerate(metrics):
            cv2.putText(image, metric, (20, 40 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Dance moves
        cv2.putText(image, "Current Moves:", (20, 170), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        for i, (move, confidence) in enumerate(self.dance_moves[:2]):
            text = f"{move}: {confidence}%"
            cv2.putText(image, text, (20, 195 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return image

    def send_to_unity(self, landmarks):
        """Send pose data to Unity via UDP"""
        try:
            data = {}
            for i, lm in enumerate(landmarks.landmark):
                data[str(i)] = {'x': lm.x, 'y': lm.y, 'z': lm.z}
            
            message = json.dumps(data).encode()
            self.sock.sendto(message, self.server_address)
            
        except Exception as e:
            print(f"Unity send error: {e}")

    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Cannot open webcam")
            return
        
        print("🎭 Dancing AI is running! Press 'q' to quit")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            
            # Process pose and face
            pose_results = self.pose.process(rgb_frame)
            face_results = self.face_mesh.process(rgb_frame)
            
            # Prepare visualization
            rgb_frame.flags.writeable = True
            original = frame.copy()
            
            if pose_results.pose_landmarks:
                landmarks = pose_results.pose_landmarks
                
                # Calculate movement metrics
                if self.pose_history:
                    self.calculate_movement_metrics(
                        landmarks.landmark, 
                        self.pose_history[-1] if len(self.pose_history) > 0 else None
                    )
                
                # Classify dance moves
                self.classify_dance_moves()
                
                # Detect emotion
                if face_results.multi_face_landmarks:
                    self.current_emotion = self.detect_face_emotion(
                        face_results.multi_face_landmarks[0], w, h
                    )
                
                # Send to Unity
                self.send_to_unity(landmarks)
                
                # Create visualization based on mode
                if self.visualization_mode == 0:
                    viz = self.draw_skeleton_view(frame, landmarks, w, h)
                elif self.visualization_mode == 1:
                    viz = self.draw_cartoon_view(frame, landmarks, w, h)
                elif self.visualization_mode == 2:
                    viz = self.draw_mesh_view(frame, landmarks, w, h)
                else:  # mode 3
                    viz = self.draw_artistic_view(frame, landmarks, w, h)
                
            else:
                # No pose detected
                viz = np.zeros_like(frame)
                cv2.putText(viz, "No pose detected", (50, h//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                print("❌ No pose detected - please step into camera view")
            
            # Add metrics overlay
            original = self.draw_metrics_overlay(original)
            
            # Combine original and visualization
            mode_names = ["Skeleton", "Cartoon", "Mesh", "Artistic"]
            mode_text = f"Mode: {mode_names[self.visualization_mode]} (Press 'v' to switch)"
            cv2.putText(viz, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            combined = np.hstack((original, viz))
            cv2.imshow("Dancing AI - You (Left) vs AI Visualization (Right)", combined)
            
            # Handle keyboard input
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q'):
                print("👋 Exiting Dancing AI...")
                break
            elif key == ord('v'):
                self.visualization_mode = (self.visualization_mode + 1) % 4
                print(f"🎨 Switched to {mode_names[self.visualization_mode]} mode")
            elif key == ord('m'):
                self.show_metrics = not self.show_metrics
                print(f"📊 Metrics {'enabled' if self.show_metrics else 'disabled'}")
            elif key == ord('r'):
                self.movement_count = 0
                self.movement_history.clear()
                print("🔄 Reset movement counters")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.sock.close()
        print("✅ Dancing AI session ended")

if __name__ == "__main__":
    # Create and run Dancing AI
    dancing_ai = DancingAI()
    dancing_ai.run()
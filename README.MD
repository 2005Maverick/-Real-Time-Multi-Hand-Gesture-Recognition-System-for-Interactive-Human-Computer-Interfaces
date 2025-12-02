# 🎨 Real-Time Multi-Hand Gesture Recognition for Digital Painting

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)

> A touchless, interactive digital painting interface powered by MediaPipe and MobileNetV2

![Demo GIF Placeholder](demo.gif)
*Paint, erase, and create using only your hands – no stylus required*

---

## 🌟 Overview

This project implements a **real-time dual-hand gesture recognition system** that transforms natural hand movements into digital art. By combining MediaPipe's robust hand tracking with a fine-tuned MobileNetV2 classifier, users can draw and interact with a digital canvas using intuitive gestures – making creative expression more accessible and immersive.

**Perfect for:**
- 🎨 Digital artists seeking touchless interfaces
- ♿ Accessibility-focused applications
- 🎓 Educational demonstrations of HCI
- 🧪 Computer vision research and prototyping

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **⚡ Real-Time Performance** | Achieves 25–30 FPS on standard CPUs (Intel Core i5) |
| **🙌 Dual-Hand Support** | Track and use both hands independently – draw with one, select tools with the other |
| **🎯 High Accuracy** | 92% classification accuracy with <20ms inference latency |
| **🧘 Smooth Interaction** | Temporal filtering eliminates jitter for fluid drawing |
| **🎨 Rich Toolset** | Drawing, erasing, color selection, undo, and canvas clearing |
| **💻 CPU-Friendly** | No GPU required – runs on everyday hardware |

---

## 🏗️ System Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐      ┌──────────┐
│   Webcam    │ ───> │   MediaPipe  │ ───> │ MobileNetV2 │ ───> │  Canvas  │
│   Input     │      │  Hand Track  │      │ Classifier  │      │ Renderer │
└─────────────┘      └──────────────┘      └─────────────┘      └──────────┘
                           21 landmarks         5 gestures         OpenCV
```

### Pipeline Components

1. **Hand Detection**: MediaPipe Hands extracts 21 3D landmarks per hand
2. **Preprocessing**: Landmarks cropped to ROI and resized to 224×224
3. **Classification**: MobileNetV2 model identifies gesture type
4. **Action Mapping**: Finite State Machine translates gestures to canvas operations
5. **Rendering**: Multi-layered compositing with alpha blending

---

## ✋ Gesture Vocabulary

| Gesture | Action | Visual |
|---------|--------|--------|
| ✊ **Fist** | Draw / Active stroke | ![Fist](assets/fist.png) |
| ✋ **Palm** | Hover / Stop drawing | ![Palm](assets/palm.png) |
| 👌 **OK** | Select tool/color | ![OK](assets/ok.png) |
| 👍 **Thumbs Up** | Undo last action | ![Thumbs](assets/thumbs.png) |
| 🤙 **Call** | Clear canvas | ![Call](assets/call.png) |

*Trained on the HaGRID dataset with ~1,000 balanced images per class*

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Webcam
- 8GB RAM (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/hand-gesture-painting.git
cd hand-gesture-painting

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**
```
opencv-python>=4.5.0
mediapipe>=0.8.0
tensorflow>=2.8.0
numpy>=1.21.0
```

### Running the Application

```bash
python main.py
```

The application will:
1. Initialize your webcam
2. Load the trained model
3. Open an interactive window with live video feed and drawing overlay

**Controls:**
- Make a **fist** to start drawing
- Open your **palm** to stop
- Use other gestures for tools and actions

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| Validation Accuracy | **92.1%** |
| Training Accuracy | 94.2% |
| Inference Latency | ~15ms per frame |
| End-to-End Latency | 35–45ms |
| Frame Rate | 25–30 FPS |
| Precision (avg) | >0.88 |
| Recall (avg) | >0.88 |

### Confusion Matrix Analysis

Minor misclassifications:
- Palm vs. Call: 8% overlap
- OK vs. Fist: 5% overlap

*Tested on Intel Core i5, 8GB RAM, standard webcam*

---

## 🛠️ Technical Details

### Model Architecture

- **Base**: MobileNetV2 (Inverted Residual Blocks)
- **Transfer Learning**: Pre-trained on ImageNet, fine-tuned on HaGRID
- **Optimizer**: Adam (α = 10⁻⁴)
- **Loss Function**: Categorical Cross-Entropy
- **Input Size**: 224×224×3

### Preprocessing Pipeline

1. **Normalization**: Pixel values scaled to [0, 1]
2. **Temporal Smoothing**: Moving average filter reduces landmark jitter
3. **ROI Extraction**: Bounding box computed from landmark coordinates
4. **Data Augmentation**: Applied during training (rotation, scaling, brightness)

### Rendering Strategy

Multi-layered compositing prevents thread conflicts:
- **Layer 1**: Raw video feed
- **Layer 2**: Transparent drawing mask (persistent)
- **Compositing**: Weighted alpha blending for final output

---

## 📁 Project Structure

```
hand-gesture-painting/
├── main.py                 # Entry point
├── src/
│   ├── detector.py         # MediaPipe hand detection
│   ├── classifier.py       # MobileNetV2 model wrapper
│   ├── state_machine.py    # Gesture-to-action FSM
│   └── canvas.py           # Drawing and rendering
├── models/
│   └── mobilenet_hagrid.h5 # Trained model weights
├── data/
│   └── hagrid_subset/      # Training dataset (optional)
├── docs/
│   ├── references.txt      # Citations
│   └── architecture.md     # Detailed design docs
├── requirements.txt
└── README.md
```

---

## 🎯 Use Cases

- **Accessibility**: Hands-free interface for users with limited mobility
- **Education**: Interactive teaching tool for gesture recognition concepts
- **Art Therapy**: Engaging creative outlet for rehabilitation programs
- **Prototyping**: Foundation for advanced HCI research projects

---

## 🔮 Future Roadmap

- [ ] Expand gesture vocabulary (10+ gestures)
- [ ] Dynamic gesture recognition (motion-based actions)
- [ ] Mobile deployment (Android/iOS via TensorFlow Lite)
- [ ] Multi-user collaborative canvas
- [ ] 3D depth-based interaction using stereo cameras
- [ ] Integration with VR/AR platforms

---

## 📚 References

1. F. Zhang et al., "MediaPipe Hands: On-device Real-time Hand Tracking," *arXiv:2006.10214*, 2020
2. A. G. Howard et al., "MobileNets: Efficient CNNs for Mobile Vision," *arXiv:1704.04861*, 2017
3. S. Kapitanov et al., "HaGRID – HAnd Gesture Recognition Image Dataset," *arXiv:2206.08219*, 2022

*Full bibliography available in `docs/references.txt`*

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- Google MediaPipe team for the hand tracking framework
- HaGRID dataset creators for gesture training data
- TensorFlow team for MobileNetV2 architecture

---

<div align="center">

**⭐ Star this repo if you find it useful! ⭐**

Made with ❤️ and Python

</div>

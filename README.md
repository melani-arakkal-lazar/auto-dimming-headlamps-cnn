<p align="center"><img src="assets/banner.svg" alt="Auto-dimming headlamps" width="100%"></p>

> A deep-learning headlamp system that detects oncoming vehicles with a CNN and automatically dims, steers and adjusts headlamp brightness.

## 🌙 The problem
Reduce glare for oncoming drivers and improve night-time visibility without manual switching.

## 🔦 How it works

```mermaid
stateDiagram-v2
    [*] --> HighBeam
    HighBeam --> LowBeam: CNN sees oncoming car (p ≥ 0.7)
    LowBeam --> HighBeam: road clear (p ≤ 0.3) for 1 s
    note right of LowBeam
        Beam swivels with steering (max ±15°)
        Brightness grows with GPS speed
    end note
```

- 13-layer CNN (convolution, pooling, dropout and dense layers; ReLU and softmax) for oncoming-vehicle detection from camera images
- Image preprocessing, train/validation split and accuracy visualisation
- Automatic dimming when an oncoming vehicle is detected
- Headlamp direction following the steering angle
- Speed-dependent brightness based on GPS speed

## 🧰 Stack
Python · TensorFlow · pandas · Matplotlib · seaborn

## 📊 Results from the original project
- 95.7% validation accuracy for oncoming-vehicle detection

## 💻 Code
A clean reimplementation (2026) of the method above, written with AI assistance. It is not the originally submitted code, and the accuracy above comes from the original project, not from this code. The original dataset is not included.

```
headlamps/model.py        13-layer CNN (3 x Conv-Conv-MaxPool, Dropout, Flatten, Dense, Dense-softmax)
headlamps/controller.py   dimming with hysteresis, steering swivel, speed-based brightness
train.py                  training from an image folder, with augmentation and accuracy plot
run_video.py              runs model + controller on a dash-cam video
tests/                    unit tests for the model and the control logic
```

### How it works
1. Each camera frame is resized to 128×128 and classified as `clear` or `oncoming` by the CNN.
2. The controller switches to low beam as soon as the oncoming probability exceeds 0.7, and back to high beam only after it stays below 0.3 for one second, so the lamps do not flicker.
3. The beam swivels with the steering angle (limited to ±15°), and high-beam brightness rises with GPS speed.

### Run
```bash
pip install -r requirements.txt
python train.py --data data --epochs 25        # data/clear and data/oncoming image folders
python run_video.py --model headlamp_cnn.keras --video night_drive.mp4 --speed 60
pytest tests
```

*B.Tech. Computer Science and Engineering final project, Adi Shankara Institute of Engineering and Technology, 2023–2024*

# Auto-Dimming Headlamps for Cars (CNN)

A deep-learning headlamp system that detects oncoming vehicles with a CNN and automatically dims, steers and adjusts headlamp brightness.

## Goal
Reduce glare for oncoming drivers and improve night-time visibility without manual switching.

## Methods
- 13-layer CNN (convolution, pooling, dropout and dense layers; ReLU and softmax) for oncoming-vehicle detection from camera images
- Image preprocessing, train/validation split and accuracy visualisation
- Automatic dimming when an oncoming vehicle is detected
- Headlamp direction following the steering angle
- Speed-dependent brightness based on GPS speed

## Tools
Python · TensorFlow · pandas · Matplotlib · seaborn

## Results
- 95.7% validation accuracy for oncoming-vehicle detection

*B.Tech. Computer Science and Engineering final project, Adi Shankara Institute of Engineering and Technology, 2023–2024*

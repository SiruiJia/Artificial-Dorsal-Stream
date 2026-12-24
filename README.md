# Modeling an Artificial Dorsal Stream for Event-Based Vision

![fk](https://github.com/user-attachments/assets/fd8fca1d-96bb-4e37-933b-cef65bd0c37d)

Event cameras are bio-inspired vision sensors that encode visual information with high dynamic range, high temporal resolution, and low latency. Current state-of-the-art event stream processing methods rely on end-to-end deep learning techniques. However, these models are heavily dependent on data structures, limiting their stability and generalization capabilities across tasks, thereby hindering their deployment in real-world scenarios. To address this issue, we propose a chaotic dynamics event signal processing framework inspired by the dorsal visual pathway of the brain. Specifically, we utilize Continuous-coupled Neural Network (CCNN) to encode the event stream. CCNN encodes polarity-invariant event sequences as periodic signals and polarity-changing event sequences as chaotic signals. We then use continuous wavelet transforms to analyze the dynamical states of CCNN neurons and establish the high-order mappings of the event stream. The effectiveness of our method is validated through integration with conventional classification networks, achieving state-of-the-art (SOTA) classification accuracy on the N-Caltech101 and N-CARS datasets, with results of 84.4% and 99.9%. Moreover, our method also achieves SOTA performance on event-based motion segmentation, event-based object detection and monocular depth estimation. Our method improves the accuracy of event camera-based object classification while significantly enhancing the generalization and stability of event representation. 

## Visualization
![vis](https://github.com/user-attachments/assets/2c4fa26f-03fa-4c64-94f7-eea2eab3b512)

## Installation
• Python 3.9+ and CUDA 12.0

• PyTorch 2.4.1+ and corresponding torchvision

## Quick Start
with data:
```python
python datasets/N-CAR.py
```

with train:
```python
 python demo/train.py
```

with test:
```python
 python demo/test.py
```

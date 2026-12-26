# Modeling an Artificial Dorsal Stream for Event-Based Vision

![fk](https://github.com/user-attachments/assets/fd8fca1d-96bb-4e37-933b-cef65bd0c37d)

Event cameras are bio-inspired vision sensors that encode visual information with high dynamic range, high temporal resolution, and low latency. Current state-of-the-art event stream processing methods rely on end-to-end deep learning techniques. However, these models are heavily dependent on data structures, limiting their stability and generalization capabilities across tasks, thereby hindering their deployment in real-world scenarios. To address this issue, we propose a chaotic dynamics event signal processing framework inspired by the dorsal visual pathway of the brain. Specifically, we utilize Continuous-coupled Neural Network (CCNN) to encode the event stream. CCNN encodes polarity-invariant event sequences as periodic signals and polarity-changing event sequences as chaotic signals. We then use continuous wavelet transforms to analyze the dynamical states of CCNN neurons and establish the high-order mappings of the event stream. The effectiveness of our method is validated through integration with conventional classification networks, achieving state-of-the-art (SOTA) classification accuracy on the N-Caltech101 and N-CARS datasets, with results of 84.4% and 99.9%. Moreover, our method also achieves SOTA performance on event-based motion segmentation, event-based object detection and monocular depth estimation. Our method improves the accuracy of event camera-based object classification while significantly enhancing the generalization and stability of event representation. 

## Visualization
![vis](https://github.com/user-attachments/assets/2c4fa26f-03fa-4c64-94f7-eea2eab3b512)

## Installation
• Python 3.9+ and CUDA 12.0

• PyTorch 2.4.1+ and corresponding torchvision

## Experiment directories

| Task | Code |
| --- | --- |
| Object classification | [Object_Classification](Object_Classification/) — event preprocessing and classification demo |
| Object detection | [Object_Detection](Object_Detection/) — [N-Caltech101 Full detector](Object_Detection/NCaltech101_Detection/) and [original IoU utilities](Object_Detection/IoU/) |
| Motion segmentation | [Motion_Segmentation/EVIMO2](Motion_Segmentation/EVIMO2/) |
| Monocular depth estimation | [Monocular_Depth_Estimation/DENSE](Monocular_Depth_Estimation/DENSE/) |

## Quick Start

Run the classification scripts from the classification directory (configure the original data paths before execution):

```bash
cd Object_Classification
python Datasets/N-CAR.py
python demo/train.py
python demo/test.py
```

The N-CARS sample-order verification script is also available in this directory:

```bash
python Datasets/verify_ncars_order_invariance.py --data-root PATH_TO_Prophesee_Dataset_n_cars
```

For the three downstream tasks, follow the individual READMEs linked above. The legacy IoU utilities import `read_dataset` from the classification preprocessing directory; include `Object_Classification/Datasets` on Python's module search path if running those utilities. The original experimental source files and their relative subdirectory structure have been preserved.

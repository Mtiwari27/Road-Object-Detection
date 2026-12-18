# Road Object Detection 🚗

A deep learning-based Road Object Detection application built using **YOLOv8** and **Streamlit**. The application detects and identifies road objects in uploaded images and videos using a custom-trained model.

## Features

- **Image Detection:** Upload an image and detect road objects with bounding boxes.
- **Video Detection:** Process uploaded videos and visualize detected objects frame by frame.
- **Adjustable Confidence:** Configure detection confidence and IoU thresholds.
- **Inference Time:** View the time taken for image detection.
- **Download Results:** Download annotated images and processed videos.

## Model Information

- **Architecture:** YOLOv8 Nano
- **Framework:** Ultralytics
- **Task:** Object Detection
- **Dataset Configuration:** KITTI (`kitti.yaml`)
- **Input Image Size:** 640 × 640

### Object Classes

The model identifies eight classes:

- Car
- Pedestrian
- Van
- Cyclist
- Truck
- Misc
- Tram
- Person_sitting

## Tech Stack

- Python
- YOLOv8
- PyTorch
- Streamlit
- OpenCV
- NumPy
- Pillow

## Project Structure

```text
Road-Object-Detection/
│
├── app.py                 # Streamlit application
├── best.pt                # Trained YOLOv8 model weights
├── kitti.yaml             # Dataset configuration
├── requirements.txt       # Project dependencies
├── test_model.py          # Model testing script
├── README.md
├── LICENSE
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Road-Object-Detection.git
cd Road-Object-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Application Workflow

1. Upload an image or video.
2. Configure detection parameters.
3. Run the YOLOv8 detection model.
4. View the annotated detection results.
5. Download the processed output.

## License

This project is distributed under the license included in the repository.

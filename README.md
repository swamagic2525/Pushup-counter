# Push-up Counter & Form Checker

A real-time push-up counter that uses pose estimation AI to track reps and flag form issues. Built as a CS50AI side project.

## How it works

MediaPipe's pre-trained pose model detects 33 body landmarks per frame. The code then measures joint angles and geometric deviations to count reps and check form — no custom ML training involved.

**Rep counting:** tracks elbow angle. Below 110° triggers "down", above 140° completes a rep.

**Form checks:**
- Hip sag / pike — measures how far your hip deviates from the shoulder-ankle line
- Elbow flare — angle at the shoulder between hip-shoulder-elbow
- Depth — checks if your elbow angle actually reached below 90° during the rep

## Setup

```bash
pip install -r requirements.txt
```

The pose model (~25MB) is auto-downloaded on first run.

## Usage

```bash
# Webcam
python pushup_counter.py --source webcam

# Phone IP camera (DroidCam / EpocCam)
python pushup_counter.py --source ip --url http://192.168.1.x:4747/video

# Pre-recorded video
python pushup_counter.py --source video --file /path/to/video.mp4

# Instagram/Shorts-ready output (1080x1920, metrics kept in the safe zone)
python pushup_counter.py --source webcam --portrait
```

**Controls:** `r` to reset counter, `q` to quit.

Each session is saved as a `.mp4` with the HUD overlay.

## Stack

- [MediaPipe](https://developers.google.com/mediapipe) — pose landmark detection
- OpenCV — video capture, drawing, output
- NumPy — angle and deviation math

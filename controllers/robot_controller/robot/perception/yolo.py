"""YOLO person check: a pre-trained YOLO model looks for people in the camera image and boxes them on the display.

It runs alongside the camera's Recognition node (victims.py) as a cross-check: the controller counts how often
YOLO also sees a person while a victim is in view.
"""
import cv2
import numpy as np
from ultralytics import YOLO

# COCO dataset class index for a person is 0
PERSON_CLASS_ID = 0


class YoloPersonCheck:
    model_path = "yolov8n.pt"
    confidence_threshold = 0.65
    every = 10  # run YOLO every 10 steps (~0.16 s), it's too slow to run every step

    def __init__(self, camera):
        self.camera = camera
        self.display = None
        # Pre-trained YOLO Model for Object Detection and Classification
        self.model = YOLO(self.model_path)
        self.checks = 0  # YOLO checked while a victim was in view ...
        self.hits = 0    # ... and YOLO saw a person

    def attach_display(self, display) -> None:
        """Draw onto display, with the camera view overlaid."""
        self.display = display
        display.attachCamera(self.camera)

    def due(self, step_count: int) -> bool:
        return self.camera is not None and step_count % self.every == 0

    def record(self, victims_in_view: int, saw_person: bool) -> None:
        """Count a check, but only while the camera's recognition sees a victim."""
        if victims_in_view:
            self.checks += 1
            self.hits += int(saw_person)

    def draw_victim_bounding_boxes(self) -> bool:
        """Run YOLO on the camera image and draw a box round the most confident person; whether one was found."""
        camera, display = self.camera, self.display
        width = camera.getWidth()
        height = camera.getHeight()
        image = camera.getImage()

        if not image:
            return False

        image_np = np.frombuffer(image, dtype=np.uint8).reshape((height, width, 4))
        image_BGR = cv2.cvtColor(image_np, cv2.COLOR_BGRA2BGR) # Convert from BGRA to BGR for YOLO processing
        model_results = self.model(image_BGR, iou=0.3, verbose=False)

        # Clear display
        clearing_image = display.imageNew(image, display.BGRA, width, height)
        display.imagePaste(clearing_image, 0, 0, False)
        display.imageDelete(clearing_image)

        found = False
        for result in model_results:
            # The most confident person in this result, if confident enough
            people = [(float(box.conf[0]), box) for box in result.boxes if int(box.cls[0]) == PERSON_CLASS_ID]
            if not people:
                continue
            confidence, box = max(people, key=lambda p: p[0])
            if confidence <= self.confidence_threshold:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # bounding box corners (pixels)
            found = True

            # Draw green bounding box
            display.setColor(0x00FF00)
            display.drawRectangle(x1, y1, x2 - x1, y2 - y1)

        return found

Detects seven specific hand gestures using MediaPipe's built in model that positions markers on the wrist, each joint and the fingertips. A skeleton is then created by drawing vectors to connect the joints. The data for the gesture is collected by taking 100 pictures of each in one sitting and trained using a random forest.

packages to install: pip install mediapipe opencv-contrib-python scikit-learn pandas joblib pillow pyobjc-framework-Vision (the last one is macOS only, for solid_script.py)

MediaPipe → 21 landmarks → normalize → random forest.

hand_landmarker.task can be found here: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker

usage order: 
1. collect_data.py
2. train.py
3. live_predict.py

Air Forge (write words in the air and they turn solid): python3 solid_script.py (add --camera 1 for a second camera)
pinch thumb and index = write, open the pinch = lift the pen, hold an open hand still = cast, push the open hand forward = throw, hold thumbs up = clear

Letter shapes: Luckiest Guy by Astigmatic, Apache License 2.0 (licence in fonts/).

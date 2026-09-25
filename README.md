Detects seven specific hand gestures using MediaPipe's built in model that positions markers on the wrist, each joint and the fingertips. A skeleton is then created by drawing vectors to connect the joints. The data for the gesture is collected by taking 100 pictures of each in one sitting and trained using a random forest.

MediaPipe → 21 landmarks → normalize → random forest.

hand_landmarker.task can be found here: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker

usage order: collect_data.py -> train.py.py -> live_predict.py
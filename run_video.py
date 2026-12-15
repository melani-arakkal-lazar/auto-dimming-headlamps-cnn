"""Run the trained CNN and the headlamp controller on a dash-cam video.

    python run_video.py --model headlamp_cnn.keras --video night_drive.mp4 --speed 60
Shows the beam state on each frame; press q to quit.
"""
import argparse

import cv2
import numpy as np
import tensorflow as tf

from headlamps.controller import HeadlampController


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="headlamp_cnn.keras")
    p.add_argument("--video", required=True)
    p.add_argument("--speed", type=float, default=60.0, help="vehicle speed in km/h (GPS in the car)")
    p.add_argument("--steering", type=float, default=0.0, help="steering angle in degrees")
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)
    size = model.input_shape[1:3]
    ctrl = HeadlampController()
    cap = cv2.VideoCapture(args.video)
    dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(cv2.resize(frame, size[::-1]), cv2.COLOR_BGR2RGB) / 255.0
        p_oncoming = float(model.predict(rgb[np.newaxis], verbose=0)[0][1])
        state = ctrl.update(p_oncoming, args.steering, args.speed, dt)
        label = f"{'LOW' if state.low_beam else 'HIGH'} beam  p={p_oncoming:.2f}  bright={state.brightness:.2f}"
        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255) if state.low_beam else (0, 255, 0), 2)
        cv2.imshow("Auto-dimming headlamps", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

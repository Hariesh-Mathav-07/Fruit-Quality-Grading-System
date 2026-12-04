from pathlib import Path
from datetime import datetime
import time

import cv2
import serial

from prediction import load_models, predict_fruit
from database import create_table, save_prediction


SERIAL_PORT = "COM11"
BAUD_RATE = 9600

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "captured_images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)


print("Creating database table...")

create_table()

print("Database ready")


print("\nLoading ML models...")

models = load_models()

print("All three ML models loaded")


print("\nOpening webcam...")

camera = cv2.VideoCapture(1)

if not camera.isOpened():

    print("Could not open webcam")
    exit()


print("Webcam connected")


print("\nConnecting to Arduino...")

arduino = serial.Serial(
    SERIAL_PORT,
    BAUD_RATE,
    timeout=1
)

time.sleep(2)

print("Arduino connected")

print("Starting motor...")

arduino.write(
    b"START_MOTOR\n"
)

print("Motor started")

print("\n===================================")
print("Fruit Quality IoT System")
print("===================================")
print("System ready")
print("Waiting for fruit...\n")


try:

    while True:

        if arduino.in_waiting:

            message = arduino.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if message:

                print("Arduino:", message)


            if message == "FRUIT_DETECTED":

                print("\n-----------------------------------")
                print("FRUIT DETECTED")
                print("Motor is stopped")
                print("-----------------------------------")

                time.sleep(0.5)

                print("Capturing image...")

                ret, frame = camera.read()

                if not ret:

                    print("Camera capture failed")

                    arduino.write(
                        b"START_MOTOR\n"
                    )

                    continue


                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )


                image_path = (
                    IMAGE_DIR /
                    f"fruit_{timestamp}.png"
                )


                cv2.imwrite(
                    str(image_path),
                    frame
                )


                print(
                    f"Image saved: {image_path}"
                )


                print("\nRunning three ML models...")


                try:

                    results = predict_fruit(
                        str(image_path),
                        models
                    )


                    print("\nPrediction Results")


                    for model_name, result in results.items():

                        print(
                            f"{model_name}: "
                            f"{result['fruit']} - "
                            f"{result['quality']} - "
                            f"{result['confidence']:.2f}%"
                        )


                    print(
                        "\nSaving prediction to MySQL..."
                    )


                    save_prediction(
                        str(image_path),
                        results
                    )


                    print(
                        "Prediction saved to MySQL"
                    )


                    print(
                        "\nProcessing completed"
                    )


                except Exception as error:

                    print(
                        f"Processing failed: {error}"
                    )


                print(
                    "\nStarting motor..."
                )


                arduino.write(
                    b"START_MOTOR\n"
                )


                print(
                    "Motor restart command sent"
                )


                print(
                    "\nWaiting for next fruit...\n"
                )


        time.sleep(0.05)


except KeyboardInterrupt:

    print("\nSystem stopped by user")


finally:

    try:

        arduino.write(
            b"STOP_MOTOR\n"
        )

        time.sleep(0.5)

    except:

        pass


    camera.release()

    arduino.close()

    print("Camera closed")
    print("Arduino disconnected")
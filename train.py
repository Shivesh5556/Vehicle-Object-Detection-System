from ultralytics import YOLO

def train(data_yaml, model_size="n", epochs=50, imgsz=640, batch=16):
    """
    data_yaml : path to your data.yaml
    model_size: n / s / m / l / x  (nano → xlarge)
    """
    model = YOLO(f"yolov8{model_size}.pt")   # starts from pretrained weights
    results = model.train(
        data    = data_yaml,
        epochs  = epochs,
        imgsz   = imgsz,
        batch   = batch,
        name    = "vehicle_detection",
        patience= 20,
        save    = True,
    )
    metrics = model.val()
    print(f"\nmAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    model.export(format="onnx")
    print("Model exported to ONNX.")

if __name__ == "__main__":
    train("data.yaml", model_size="s", epochs=50)
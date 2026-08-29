import sys
from pathlib import Path

# Allow the file to be run either as `python app/app.py` or as a package module.
_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gradio as gr
from model_loader import load_model
from predictor import predict

model = load_model()


def classify(image):
    if image is None:
        return "Please upload an image.", ""

    result = predict(model, image)

    top5 = "\n".join(
        f"{item['character']}: {item['confidence']:.2%}"
        for item in result["top_predictions"]
    )

    prediction = (
        f"Predicted character: {result['character']}\n"
        f"Confidence: {result['confidence']:.2%}"
    )

    return prediction, top5


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="numpy", label="Upload an Arabic character"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Textbox(label="Top 5 predictions")
    ],
    title="Arabic Handwritten Character Recognition",
    description=(
        "Upload one isolated handwritten Arabic character image. "
        "The model will identify which of the 28 Arabic characters it is."
    )
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")

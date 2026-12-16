import os
import requests
import gradio as gr

API_URL = os.getenv("EMOTION_API_URL", "http://127.0.0.1:8000")
MODEL_CHOICES = ["albert_base", "roberta_base", "distilbert", "bert_base", "deberta_v3_small"]


def switch_model(model_name: str) -> str:
    try:
        resp = requests.post(f"{API_URL}/select_model", json={"model_name": model_name}, timeout=30)
        if resp.status_code == 200:
            return f"Active model: `{resp.json()['loaded_model']}`"
        return f"Error ({resp.status_code}): {resp.text}"
    except Exception as e:
        return f"Connection error: {e}"


def predict_emotion(text: str, model_name: str):
    if not text or not text.strip():
        return {}, "Please enter some text."
    try:
        # Ensure selected model is active
        switch_model(model_name)
        resp = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=30)
        if resp.status_code != 200:
            return {}, f"API Error ({resp.status_code}): {resp.text}"
        data = resp.json()
        summary = f"**Predicted Emotion:** `{data['label']}` (Confidence: `{data['confidence']:.2%}` | Model: `{data['model']}`)"
        return data["probabilities"], summary
    except Exception as e:
        return {}, f"Connection error: {e}"


with gr.Blocks(title="English Emotion Classifier") as demo:
    gr.Markdown("# English Emotion Classification (6-Class)")
    gr.Markdown("Enter an English sentence to predict its emotion (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).")

    with gr.Row():
        model_dropdown = gr.Dropdown(choices=MODEL_CHOICES, value="albert_base", label="Select Model")
        model_status = gr.Markdown("Active model: `albert_base`")

    text_input = gr.Textbox(lines=3, placeholder="Type an English sentence here...", label="Input Text")
    submit_btn = gr.Button("Analyze Emotion", variant="primary")

    result_md = gr.Markdown()
    prob_plot = gr.Label(num_top_classes=6, label="Emotion Probabilities")

    model_dropdown.change(fn=switch_model, inputs=[model_dropdown], outputs=[model_status])
    submit_btn.click(fn=predict_emotion, inputs=[text_input, model_dropdown], outputs=[prob_plot, result_md])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

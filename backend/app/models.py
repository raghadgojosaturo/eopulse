from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
from PIL import Image
import requests
from io import BytesIO

# Initialize models (lazy loading for performance)
qwen_model = None
llama_model = None
llama_tokenizer = None

def load_qwen_model():
    global qwen_model
    if qwen_model is None:
        # Note: Qwen-Image-2512 might need specific loading, using generic VQA pipeline for now
        qwen_model = pipeline("visual-question-answering", model="Salesforce/blip-vqa-base")
    return qwen_model

def load_llama_model():
    global llama_model, llama_tokenizer
    if llama_model is None:
        model_name = "meta-llama/Llama-2-7b-chat-hf"  # Using Llama-2 as placeholder for Llama-3.3-8B
        llama_tokenizer = AutoTokenizer.from_pretrained(model_name)
        llama_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    return llama_model, llama_tokenizer

def analyze_satellite_image(image_url: str, question: str) -> str:
    """
    Analyze satellite image using Qwen-Image-2512 (placeholder with BLIP-VQA).
    """
    try:
        model = load_qwen_model()
        # Download image
        response = requests.get(image_url)
        image = Image.open(BytesIO(response.content))
        # Perform VQA
        result = model(question=question, image=image)
        return result[0]['answer'] if result else "Unable to analyze image"
    except Exception as e:
        return f"Error analyzing image: {str(e)}"

def summarize_news(news_text: str) -> str:
    """
    Summarize environmental news using Llama-3.3-8B (placeholder with Llama-2).
    """
    try:
        model, tokenizer = load_llama_model()
        prompt = f"Summarize the following environmental news article, focusing on ESG implications:\n\n{news_text}\n\nSummary:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.7)
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return summary.split("Summary:")[-1].strip()
    except Exception as e:
        return f"Error summarizing news: {str(e)}"

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

app = FastAPI()

MODEL_NAME = "t5-small"  # easier to deploy, smaller than t5-base
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

class TextInput(BaseModel):
    text: str

@app.post("/correct")
async def correct_text(input: TextInput):
    inputs = tokenizer(input.text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(**inputs)
    corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"corrected_text": corrected_text}

@app.get("/")
async def root():
    return {"message": "Grammar Correction API running!"}

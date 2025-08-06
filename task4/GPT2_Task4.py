import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
model.eval()
if torch.cuda.is_available():
    model.to("cuda")

def build_prompt(review, n_shots):
    prompt = """You are a sentiment classifier for movie reviews.
only output one word: positive or negative. no punctuation, no explanation, no extra words
FORMAT:
Review: <text>
Sentiment: <Positive or Negative>

"""
    few_shot_examples = [
        ("I absolutely loved this movie. It was thrilling from start to finish.", "Positive"),
        ("I absolutely loved this movie. The storyline was engaging, and I found myself really loving the performances throughout.", "Positive"),
        ("What a masterpiece! Great performances and stunning visuals.", "Positive")
    ]
    for i in range(n_shots):
        text, sentiment = few_shot_examples[i]
        prompt += f"Review: {text}\nSentiment: {sentiment}\n\n"
    prompt += f"Review: {review}\nSentiment:"
    return prompt

def parse_output(output_text):
    ot = output_text.strip().lower()
    if ot.startswith("positive"):
        return "Positive"
    elif ot.startswith("negative"):
        return "Negative"

def classify_review(review, n_shots, max_new_tokens=5):
    prompt = build_prompt(review, n_shots)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id
        )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    resp = full[len(prompt):]
    return parse_output(resp)
def final_prediction(predictions):
    positive_count = predictions.count("Positive")
    negative_count = predictions.count("Negative")
    if positive_count > negative_count:
        return "Positive"
    else:
        return "Negative"
if __name__ == "__main__":
    print("Examples you can use: \n1.I love this \n2.I hate this \n3.the polt twist was poor")
    review = input("\nEnter a review: ")
    if review=="1":
        review="i love this"
    if review=="2":
        review="I hate this"
    if review=="3":
        review="the polt twist was poor"
    predictions=[]
    for n in range(1, 4):
        sentiment = classify_review(review, n_shots=n)
        predictions.append(sentiment)
        print(f"{n}-shot: {sentiment}")
    print(f"Final prediction:{final_prediction(predictions)}")

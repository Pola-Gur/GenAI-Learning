import os
import time
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY не найден в окружении")

# Инициализируем клиента с API ключом
client = OpenAI(api_key=api_key)

# Pricing for calculating ($/1M tokens)
MODEL_PRICES = {
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
}

# Function for choosing model
def choose_model(prompt: str):
    """
    - short prompts <100 tokens → nano
    - long → mini
    """
    approx_tokens = len(prompt.split())  # 1 word ≈ 1 token
    if approx_tokens < 100:
        return "gpt-5-nano"
    else:
        return "gpt-5-mini"

# Main function for asking the model
def ask(prompt: str):
    model_to_use = choose_model(prompt)

    t0 = time.perf_counter()

    # Используем client.chat.completions.create
    r = client.chat.completions.create(  # Новый метод для мигрированного кода
        model=model_to_use,
        messages=[{"role": "user", "content": prompt}]
    )

    latency_ms = (time.perf_counter() - t0) * 1000

    # Получаем ответ от модели
    msg = r.choices[0].message.content  # Извлекаем ответ

    # Токены
    in_toks = r.usage.total_tokens  # Извлекаем количество токенов

    # Цена за запрос
    price_per_million = MODEL_PRICES[model_to_use]
    cost = (in_toks / 1_000_000) * price_per_million["input"]  # Цена за входящие токены

    return msg, latency_ms, in_toks, cost, model_to_use

# Launch
if __name__ == "__main__":
    try:
        prompt = "Say hello to me in 5 popular languages"
        ans, lat, tin, cost, model_used = ask(prompt)

        print("Answer:", ans)
        print(f"Model: {model_used}")
        print(f"Latency: {lat:.1f} ms")
        print(f"Tokens (input): {tin}")
        print(f"Request cost: ${cost:.6f}")

    except Exception as ex:
        print('Error:', ex)

from dotenv import load_dotenv
import os, time
from openai import OpenAI

load_dotenv() 
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")  

def ask(prompt: str):
    t0 = time.perf_counter()

    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    latency_ms = (time.perf_counter() - t0) * 1000
    msg = r.choices[0].message.content
    usage = getattr(r, "usage", None)
    in_toks  = getattr(usage, "prompt_tokens", None)
    out_toks = getattr(usage, "completion_tokens", None)
    tot_toks = getattr(usage, "total_tokens", None)
    return msg, latency_ms, in_toks, out_toks, tot_toks

if __name__ == "__main__":
    ans, lat, tin, tout, ttot = ask("Скажи «привет» на иврите.")
    print("Answer:", ans)
    print(f"Latency: {lat:.1f} ms | tokens in/out/total:", tin, tout, ttot)
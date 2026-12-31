from transformers import AutoModelForCausalLM, AutoTokenizer

name = "gpt2"  # or "meta-llama/Llama-3.2-1B", "Qwen/Qwen2.5-0.5B", ...
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")

inputs = tok("The transformer architecture is", return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.8)
print(tok.decode(out[0], skip_special_tokens=True))

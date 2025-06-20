class OpenAIWrapper:
    def __init__(self, api_key, model="gpt-3.5-turbo"):
        import openai, os
        os.environ["OPENAI_API_KEY"] = api_key
        self.client = openai.OpenAI()
        self.model = model

    def invoke(self, prompt, *, expect_json=False, **kw):
        extra = {}
        if expect_json:
            extra["response_format"] = {"type": "json_object"}

        rsp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            **extra,
            **kw
        )
        return rsp.choices[0].message.content


class HFWrapper:
    def __init__(self, model_path, dtype="fp16", device="auto"):
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype="auto", device_map=device,
            trust_remote_code=True)
        self.pipe = pipeline(
            "text-generation", model=model, tokenizer=tok,
            max_new_tokens=512, do_sample=False
        )

    def invoke(self, prompt, *, expect_json=False, **kw):
        if expect_json:
            prompt = prompt.rstrip() + "\n\n(Respond in pure JSON only.)"
        gen = self.pipe(prompt, **kw)[0]["generated_text"]
        return gen[len(prompt):].strip()


def get_llm(backend, **p):
    return {"openai": OpenAIWrapper, "hf_local": HFWrapper}[backend](**p)

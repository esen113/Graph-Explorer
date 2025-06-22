from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from accelerate import init_empty_weights, infer_auto_device_map
import torch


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
    def __init__(self, model_path, fp16=True, max_gpu_mem="24GiB"):
        dtype = torch.float16 if fp16 else torch.bfloat16

        self.tok = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )

        with init_empty_weights():
            _tmp = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=dtype, trust_remote_code=True
            )

        device_map = infer_auto_device_map(
            _tmp,
            max_memory={0: max_gpu_mem, "cpu": "48GiB"},
            no_split_module_classes=["LlamaDecoderLayer"],
        )
        del _tmp

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tok,
            max_new_tokens=256,
            do_sample=False,
            return_full_text=False,
        )

    def invoke(self, prompt, *, expect_json=False, **kw):
        # —— DEBUG 打印 prompt & 原始输出 —— #
        print(">>> [HFWrapper] prompt:", prompt.replace("\n", "\\n")[:200])
        if expect_json:
            prompt = prompt.rstrip() + "\n\n(Respond in pure JSON only.)"
        out = self.pipe(prompt, **kw)[0]["generated_text"]
        print("<<< [HFWrapper] raw out:", out.replace("\n", "\\n")[:200])
        # —— end DEBUG —— #
        return out[len(prompt):].strip()


def get_llm(backend, **p):
    return {"openai": OpenAIWrapper, "hf_local": HFWrapper}[backend](**p)

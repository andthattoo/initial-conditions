"""Check the installed runtime and local pretrained weights, without network I/O."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import Qwen3Config, Qwen3ForCausalLM


def snapshot(location=None):
    if location:
        return Path(location).expanduser().resolve()
    hub = Path(os.environ.get("HF_HOME", Path.home()/".cache/huggingface"))/"hub"
    root = Path(os.environ.get("HF_HUB_CACHE", hub))/"models--Qwen--Qwen3-0.6B"/"snapshots"
    candidates = [p for p in root.glob("*") if all((p/f).is_file()
                  for f in ("config.json", "model.safetensors", "tokenizer.json"))]
    if len(candidates) != 1:
        raise ValueError(f"Expected one local checkpoint in {root}, or specify --model")
    return candidates[0]


class Vocabulary:
    def __init__(self, path):
        self.raw = Tokenizer.from_file(str(path/"tokenizer.json"))
        self.size = self.raw.get_vocab_size(with_added_tokens=False)

    def encode(self, text, add_special_tokens=False):
        return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def get_vocab(self):
        return self.raw.get_vocab(with_added_tokens=False)


def model(path, random_init=False, device="cuda"):
    dtype = torch.bfloat16 if device=="cuda" else torch.float32
    config = Qwen3Config.from_pretrained(path, local_files_only=True)
    config._attn_implementation = "sdpa"
    if random_init:
        # Draw once on CPU in fp32, then use the same inference precision.
        net = Qwen3ForCausalLM(config).to(dtype=dtype)
    else:
        net = Qwen3ForCausalLM.from_pretrained(
            path, dtype=dtype, local_files_only=True, use_safetensors=True,
            attn_implementation="sdpa")
    return net.to(device).eval().requires_grad_(False)


if __name__=="__main__":
    print(torch.__version__, torch.cuda.is_available())
    print(torch.cuda.get_device_name(),torch.cuda.get_arch_list())
    path = snapshot()
    print(path.name)
    tok = Vocabulary(path)
    net = model(path)
    ids = tok.encode("The capital of France is")
    print(net.config.num_hidden_layers, tok.size, net.dtype, net.config._attn_implementation)
    with torch.inference_mode():
        out = net(torch.tensor([ids],device="cuda"), logits_to_keep=1)
        print("Top 3 completions:",[tok.raw.decode([i]) for i in out.logits[0,0].float().topk(3).indices.tolist()])

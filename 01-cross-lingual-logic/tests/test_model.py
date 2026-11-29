import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from logic_study.model import Runner


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        if text in (" A", " B", " C"):
            return [2 + "ABC".index(text[-1])]
        if text.endswith((" A", " B", " C")):
            return self.encode(text[:-2]) + self.encode(text[-2:])
        return [5 + ord(c) % 50 for c in text]


def test_hook_parity_and_causal_prefix():
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8, pad_token_id=0)
    model = Qwen3ForCausalLM(config).eval()
    runner = Runner(model, TinyTokenizer(), "cpu")
    a = runner.prepare({"id": "a", "language": "en", "prefix": "abc\n", "prompt": "abc\nrule?"})
    b = runner.prepare({"id": "a", "language": "en", "prefix": "abc\n", "prompt": "abc\nother rule?"})
    c = runner.prepare({"id": "a", "language": "en", "prefix": "xyz\n", "prompt": "xyz\nrule?"})
    logits, cache = runner.forward([a, b, c], capture=[0, 1, 2])
    with torch.no_grad():
        direct = model(input_ids=torch.tensor([a["ids"]]), use_cache=False).logits[0, -1, runner.label_ids]
    torch.testing.assert_close(logits[0], direct, atol=1e-5, rtol=1e-5)
    for layer in range(3):
        torch.testing.assert_close(cache[layer][0], cache[layer][1], atol=1e-5, rtol=1e-5)
        identity, _ = runner.forward([a], patch_layer=layer, replacements=cache[layer][0:1])
        torch.testing.assert_close(identity[0], logits[0], atol=1e-5, rtol=1e-5)
    changed, _ = runner.forward([a], patch_layer=0, replacements=cache[0][2:3])
    assert not torch.allclose(changed[0], logits[0])
    last, _ = runner.forward([a], patch_layer=2, replacements=cache[2][2:3])
    torch.testing.assert_close(last[0], logits[0], atol=1e-5, rtol=1e-5)

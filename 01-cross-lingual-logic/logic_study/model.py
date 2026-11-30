import torch

from .data import LABELS


class Runner:
    def __init__(self, model, tokenizer, device):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.layers = model.model.layers
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id
        if self.pad_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        self.label_ids = []
        for label in LABELS:
            anchor = tokenizer.encode("Answer:", add_special_tokens=False)
            full = tokenizer.encode("Answer: " + label, add_special_tokens=False)
            ids = full[len(anchor):]
            if full[:len(anchor)] != anchor or len(ids) != 1:
                raise ValueError(f"Answer {label} is not a single token")
            self.label_ids.append(ids[0])
        if len(set(self.label_ids)) != len(LABELS):
            raise ValueError("Answer tokens are not distinct")

    @classmethod
    def load(cls, name, revision, device, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, dtype=getattr(torch, dtype),
            attn_implementation="sdpa",
        )
        if model.config.model_type not in ("qwen3", "llama", "mistral"):
            raise ValueError("Unsupported decoder architecture")
        return cls(model.to(device), tokenizer, device)

    def prepare(self, row):
        encode = self.tokenizer.encode
        prefix = encode(row["prefix"], add_special_tokens=False)
        ids = encode(row["prompt"], add_special_tokens=False)
        if not prefix or ids[:len(prefix)] != prefix or len(prefix) >= len(ids):
            raise ValueError(f"Unstable premise boundary: {row['id']} {row['language']}")
        for label, label_id in zip(LABELS, self.label_ids):
            if encode(row["prompt"] + " " + label, add_special_tokens=False) != ids + [label_id]:
                raise ValueError(f"Unstable answer boundary: {row['id']} {row['language']} {label}")
        prepared = {**row, "ids": ids, "position": len(prefix) - 1}
        if "word_span" in row:
            offsets = self.tokenizer(row["prompt"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            start, end = row["word_span"]
            word_positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
            if not word_positions:
                raise ValueError("No token overlaps the annotated word")
            prepared["word_tokens"] = len(word_positions)
            focus = word_positions[-1]
            if row.get("marker_span"):
                start, end = row["marker_span"]
                overlap = [(a, b) for a, b in offsets if a < end and b > start]
                prepared["marker_tokens"] = len(overlap)
                prepared["marker_crossing"] = int(any(a < start < b or a < end < b for a, b in overlap))
                prepared["marker_aligned"] = int(bool(overlap) and not prepared["marker_crossing"])
                marker_positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
                if not marker_positions:
                    raise ValueError("No token overlaps the annotated marker")
                focus = marker_positions[-1]
            if row.get("position_mode") == "focus":
                if focus >= len(prefix):
                    raise ValueError("Focus position outside premise")
                prepared["position"] = focus
        return prepared

    @torch.inference_mode()
    def forward(self, items, capture=(), patch_layer=None, replacements=None):
        if not items:
            raise ValueError("Empty batch")
        if (patch_layer is None) != (replacements is None):
            raise ValueError("Supply both patch layer and replacements")
        lengths = [len(item["ids"]) for item in items]
        batch = len(items)
        width = max(lengths)
        ids = torch.full((batch, width), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(ids)
        for i, item in enumerate(items):
            ids[i, :lengths[i]] = torch.tensor(item["ids"], device=self.device)
            mask[i, :lengths[i]] = 1
        index = torch.arange(batch, device=self.device)
        pos = torch.tensor([item["position"] for item in items], device=self.device)
        cache = {}
        handles = []

        def hook(layer):
            def apply(_module, _inputs, output):
                state = output[0] if isinstance(output, tuple) else output
                if layer in capture:
                    cache[layer] = state[index, pos].detach().cpu()
                if layer == patch_layer:
                    state = state.clone()
                    state[index, pos] = replacements.to(device=state.device, dtype=state.dtype)
                    return (state, *output[1:]) if isinstance(output, tuple) else state
            return apply

        try:
            for layer in sorted(set(capture) | ({patch_layer} if patch_layer is not None else set())):
                handles.append(self.layers[layer].register_forward_hook(hook(layer)))
            hidden = self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            final = hidden[index, torch.tensor(lengths, device=self.device) - 1]
            logits = self.model.lm_head(final)[:, self.label_ids].float().cpu()
        finally:
            for handle in handles:
                handle.remove()
        return logits, cache


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

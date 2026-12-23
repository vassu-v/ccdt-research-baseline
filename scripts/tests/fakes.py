"""Tiny stand-ins for the Hub so E1 can run end to end on a CPU with no network:
a 3-layer random Qwen2, a character tokenizer with the R1 chat layout, and fake datasets.
"""
import string

import datasets
import torch

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
TEMPLATE = ("{{bos_token}}{% for m in messages %}{{'<｜User｜>' + m['content']}}{% endfor %}"
            "{% if add_generation_prompt %}{{'<｜Assistant｜><think>\\n'}}{% endif %}")


def make_model(out_dir: str):
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    chars = list(string.printable) + ["｜", "▁", "<unk>"]
    tk = Tokenizer(models.WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex("[\\s\\S]"), behavior="isolated")
    tk.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token=BOS, eos_token=EOS, pad_token=EOS)
    tok.add_tokens(["<think>", "</think>", "<｜User｜>", "<｜Assistant｜>"])
    tok.chat_template = TEMPLATE
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=96, intermediate_size=224, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
    Qwen2ForCausalLM(cfg).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)


def fake_load_dataset(name, *args, **kwargs):
    if "wikitext" in name:
        return {"text": ["the quick brown fox jumps over the lazy dog. " * 40] * 40}
    if "OpenR1" in name:
        return [{"problem": f"What is {i} + {i}?", "generations": [f"<think>\nWe add {i} and {i}. " * 6]}
                for i in range(20100)]
    if "MATH-500" in name:
        return [{"problem": f"Compute {i}*3.", "answer": str(3 * i), "level": 1 + i % 5, "unique_id": f"m{i}"}
                for i in range(40)]
    if "gsm8k" in name:
        return [{"question": f"Tom has {i} apples.", "answer": f"... #### {i}"} for i in range(12)]
    raise ValueError(name)


datasets.load_dataset = fake_load_dataset

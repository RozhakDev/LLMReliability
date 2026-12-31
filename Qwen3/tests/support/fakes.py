"""Menyediakan stub modul serta objek tiruan model dan tokenizer."""

import importlib
import sys
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence


def ensure_datasets_stub(monkeypatch: Any) -> None:
    """Memasang stub ``datasets`` jika paket tidak terpasang."""
    if "datasets" in sys.modules:
        return
    try:
        importlib.import_module("datasets")
    except ModuleNotFoundError:
        stub = ModuleType("datasets")
        setattr(stub, "load_dataset", lambda *args, **kwargs: None)
        monkeypatch.setitem(sys.modules, "datasets", stub)


class FakeTokenizer:
    """Meniru tokenizer dengan output tensor untuk uji tanpa unduhan."""

    pad_token_id: int = 0
    eos_token_id: int = 1

    def __init__(
        self,
        reject_thinking_kwarg: bool = False,
        decoded_text: str = "A",
        decode_fn: Optional[Callable[[Sequence[int]], str]] = None,
    ) -> None:
        """Menyiapkan perilaku template chat dan decode tiruan."""
        self.last_add_special_tokens: Optional[bool] = None
        self.last_decoded_tokens: Optional[List[int]] = None
        self.last_skip_special_tokens: Optional[bool] = None
        self.reject_thinking_kwarg = reject_thinking_kwarg
        self.decoded_text = decoded_text
        self.decode_fn = decode_fn

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: Any = None,
    ) -> str:
        """Merender pesan chat menjadi string penanda uji."""
        if tokenize:
            raise AssertionError("Expected tokenize=False during prompt formatting.")
        if not add_generation_prompt:
            raise AssertionError("Expected add_generation_prompt=True.")
        if self.reject_thinking_kwarg and enable_thinking is not None:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        return f"SYS:{messages[0]['content']}|USR:{messages[1]['content']}|THINK:{enable_thinking}"

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
    ) -> Dict[str, Any]:
        """Mengembalikan token ID tiruan berupa tensor atau list."""
        import torch

        if not text:
            raise ValueError("Input text must not be empty.")
        self.last_add_special_tokens = add_special_tokens
        if return_tensors != "pt":
            return {"input_ids": [101, 102, 103]}
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
            "token_type_ids": torch.tensor([[0, 0, 0]]),
        }

    def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
        """Mencatat token input dan mengembalikan teks tiruan."""
        token_list = [int(t) for t in tokens]
        self.last_decoded_tokens = token_list
        self.last_skip_special_tokens = skip_special_tokens
        if self.decode_fn is not None:
            return self.decode_fn(token_list)
        return self.decoded_text


class ListTokenizer:
    """Meniru tokenizer yang mengembalikan daftar token ID."""

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: Any = None,
    ) -> str:
        """Merender chat template menyerupai format non-thinking."""
        if tokenize or not add_generation_prompt:
            raise AssertionError("Unexpected chat template flags.")
        _ = enable_thinking
        return (
            f"<|im_start|>system\n{messages[0]['content']}\n"
            f"<|im_start|>user\n{messages[1]['content']}\n<think>\n\n</think>\n"
        )

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, Any]:
        """Mengembalikan daftar tetap empat token ID tiruan."""
        _ = (text, add_special_tokens)
        return {"input_ids": [101, 102, 103, 104]}


class FakeGenerationConfig:
    """Menyimpan parameter sampling awal untuk uji reset greedy."""

    def __init__(self) -> None:
        """Menginisialisasi nilai sampling default non-deterministik."""
        self.do_sample: bool = True
        self.temperature: Optional[float] = 0.6
        self.top_p: Optional[float] = 0.95
        self.top_k: Optional[int] = 20
        self.min_p: Optional[float] = 0.0
        self.eos_token_id: List[int] = [151645, 151643]


class FakeCausalModel:
    """Meniru LLM untuk uji loader dan runner."""

    def __init__(
        self,
        fail_on_call: int = -1,
        device_map: Optional[Dict[str, Any]] = None,
        generated_token_ids: Sequence[int] = (42,),
    ) -> None:
        """Menyiapkan state pelacakan panggilan dan skenario gagal."""
        import torch

        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16
        self.calls: int = 0
        self.fail_on_call = fail_on_call
        self.hf_device_map = device_map
        self.generated_token_ids = list(generated_token_ids)
        self.eval_called: bool = False
        self.last_generate_kwargs: Dict[str, Any] = {}
        self.all_generate_kwargs: List[Dict[str, Any]] = []
        self.generation_config = FakeGenerationConfig()

    def eval(self) -> "FakeCausalModel":
        """Menandai model telah dialihkan ke mode evaluasi."""
        self.eval_called = True
        return self

    def get_input_embeddings(self) -> Any:
        """Mengembalikan objek embedding tiruan di CPU."""
        from types import SimpleNamespace

        import torch

        return SimpleNamespace(weight=torch.zeros(1, device=self.device))

    def generate(
        self,
        input_ids: Any,
        attention_mask: Any = None,
        max_new_tokens: int = 10,
        do_sample: bool = False,
        pad_token_id: int = 0,
    ) -> Any:
        """Mencatat parameter ``generate()`` dan menambahkan token baru."""
        import torch

        self.calls += 1
        call_record = {
            "prompt_len": int(input_ids.shape[1]),
            "has_attention_mask": attention_mask is not None,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_token_id,
        }
        self.last_generate_kwargs = call_record
        self.all_generate_kwargs.append(call_record)
        if self.fail_on_call > 0 and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated mid-run crash")
        suffix = torch.tensor([self.generated_token_ids], dtype=input_ids.dtype)
        return torch.cat([input_ids, suffix], dim=1)

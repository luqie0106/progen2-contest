"""ProGen2-medium FP32 generation with reusable, request-local KV views."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


class Solution:
    """FP32 static-KV implementation of the competition API."""

    team_name = "kv_static_fp32"

    def __init__(self, model_dir: str, tokenizer_path: str, device: str = "cuda:0"):
        # Heavy initialization is intentionally done here.  The evaluator creates
        # one Solution object and does not include construction/model loading in
        # the measured generation time.
        import torch
        from tokenizers import Tokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.model_dir = Path(model_dir).resolve()

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DCU/HIP is not visible through torch.cuda")

        # The official model implementation is beside tokenizer.json.  Append it
        # rather than prepending it, so a team may provide its own models/ package
        # inside the submission directory when optimizing the network code.
        asset_root = self.tokenizer_path.parent
        if str(asset_root) not in sys.path:
            sys.path.append(str(asset_root))

        from kv_static_model.modeling_progen import ProGenForCausalLM

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        token_ids = [self.tokenizer.token_to_id(letter) for letter in AMINO_ACIDS]
        if any(token_id is None for token_id in token_ids):
            raise RuntimeError("Tokenizer is missing a canonical amino-acid token")
        self.allowed_ids = torch.tensor(
            [int(token_id) for token_id in token_ids],
            dtype=torch.long,
            device=self.device,
        )

        self.model = ProGenForCausalLM.from_pretrained(
            str(self.model_dir),
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        self.model.eval().to(self.device)

    def reset(self) -> None:
        """Invalidate cache use while retaining storage for later requests.

        Each generate starts with past_key_values=None and overwrites its valid
        prefix. Old buffer contents are never used as a new request's history.
        """
        for block in self.model.transformer.h:
            block.attn.kv_capacity = 0

    @staticmethod
    def _check_prefixes(prefixes: Sequence[str]) -> list[str]:
        if not isinstance(prefixes, (list, tuple)) or not prefixes:
            raise ValueError("prefixes must be a non-empty list of strings")
        values = [str(prefix) for prefix in prefixes]
        if any(not value for value in values):
            raise ValueError("prefixes cannot contain an empty string")
        return values

    @property
    def metadata(self) -> dict:
        return {
            "team_name": self.team_name,
            "precision": "fp32",
            "description": "FP32 reusable KV buffers with direct strided views",
        }

    def generate(self, prefixes: list[str], max_new_tokens: int) -> list[str]:
        """Generate only the new amino-acid suffix for every input prefix.

        Args:
            prefixes: Raw ProGen2 prefix strings. Batch size is ``len(prefixes)``.
            max_new_tokens: Exact number of new amino-acid letters to return.

        Returns:
            ``list[str]`` in the same order as ``prefixes``. Every string has
            exactly ``max_new_tokens`` uppercase canonical amino-acid letters.
        """

        torch = self.torch
        prefixes = self._check_prefixes(prefixes)
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        if len({len(row) for row in encoded}) != 1:
            raise ValueError("all prefixes in one request must have equal token length")
        input_ids = torch.tensor(encoded, dtype=torch.long, device=self.device)

        # 首次 Prefill 生成第一个字母，之后再执行 G-1 次 Decode。
        capacity = input_ids.shape[1] + max_new_tokens - 1
        max_positions = self.model.config.max_position_embeddings
        if capacity > max_positions:
            raise ValueError(
                f"Required cache length {capacity} exceeds "
                f"model context limit {max_positions}"
            )

        # Retain storage across warmup/requests. Every request supplies its own
        # past=None at prefill, so no prior request's valid history survives.
        # A one-token request never reads KV again and needs no cache writes.
        use_cache = max_new_tokens > 1
        for block in self.model.transformer.h:
            block.attn.kv_capacity = capacity if use_cache else 0
        # Keep the reference FP32 greedy selection over canonical amino acids.
        generated_steps: list[object] = []
        past_key_values = None
        next_input = input_ids

        with torch.inference_mode():
            for _ in range(max_new_tokens):
                outputs = self.model(
                    input_ids=next_input,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                logits = outputs.logits[:, -1, :]
                restricted = logits.index_select(-1, self.allowed_ids)
                local_index = restricted.argmax(dim=-1)
                next_token = self.allowed_ids.index_select(0, local_index).unsqueeze(-1)
                generated_steps.append(next_token)
                past_key_values = outputs.past_key_values
                next_input = next_token

        generated = torch.cat(generated_steps, dim=1).detach().cpu().tolist()
        return [
            "".join(self.tokenizer.id_to_token(int(token_id)) for token_id in row)
            for row in generated
        ]

"""学生作品入口：ProGen2-medium 在 DCU 上的推理优化实现 v4（等价重写 + CUDA Graph + 合并 GEMM）。

v3 → v4 的变化：

  每步解码必须完整读取 3.05 GB FP32 权重，这个量无法再降（FP16 权重版本实测
  速度只快 8%、且一致性跌到 68.60%，已放弃）。既然单次读取省不掉，就把
  **读取次数变少、每次读取变长**：

  - qkv_proj 与 mlp.fc_in 共享同一个输入（都是 ln_1 的输出），把两个权重沿
    输出维拼接成 (1536, 10752) 一次算完再切开使用。每层 GEMM 由 4 个降为 3 个，
    单次 kernel 的 N 从 4608/6144 变成 10752，访存并行度更高。

数值等价性：
  - 拼接只改变 N 维，每个输出元素对 K 的归约仍是同样的 1536 项、同样的顺序，
    因此逐元素结果与分开计算一致。
  - fc_in 的 bias 仍以 FP32 在矩阵乘之后相加，顺序与 nn.Linear 一致。
  - 全程 FP32，不改变权重值、Tokenizer 与确定性贪心规则。

若当前环境不支持 CUDA Graph，会自动回退到即时解码路径，功能不受影响。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import torch


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# ProGenAttention.forward 中硬编码的 mp_num：qkv 输出按 8 个逻辑分片组织，
# 每个分片内依次为 query/value/key 三段。
_MP_NUM = 8
# 与基准 masked_bias 相同的掩码值；加 -1e9 后 exp 下溢为 0，等价于不可见。
_MASK_VALUE = -1e9


def _rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    """相邻两维旋转，与 modeling_progen.rotate_every_two 逐元素等价。

    原始实现是 stack((-x2, x1), -1).flatten(-2)，展开后最后一维的元素顺序为
        -x2[0], x1[0], -x2[1], x1[1], ...
    即偶数位取 -x2、奇数位取 x1。这里用 clone + 两次步长切片写入得到同样顺序。
    """
    out = x.clone()
    out[..., 0::2] = x[..., 1::2].neg()
    out[..., 1::2] = x[..., 0::2]
    return out


class Solution:
    """统一接口要求的 Solution 实现。"""

    # 参赛队伍名称（与报告首页一致）。
    team_name = "Wandering Cloud"

    def __init__(self, model_dir: str, tokenizer_path: str, device: str = "cuda:0"):
        """加载公共模型并准备与输入无关的资源（不计入推理时间）。

        Args:
            model_dir: 评测程序传入的 ProGen2-medium 权重与配置目录。
            tokenizer_path: 评测程序传入的 tokenizer.json 文件路径。
            device: 分配的计算设备；DCU 版 PyTorch 仍使用 cuda:0 等名称。
        """
        from tokenizers import Tokenizer

        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.model_dir = Path(model_dir).resolve()

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DCU/HIP is not visible through torch.cuda")

        # 公共模型代码位于 tokenizer.json 同级目录；用 append 便于本作品自带的
        # models/ 包在需要时优先被导入。
        asset_root = self.tokenizer_path.parent
        if str(asset_root) not in sys.path:
            sys.path.append(str(asset_root))

        from models.progen.modeling_progen import ProGenForCausalLM

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.allowed_ids = self._canonical_amino_acid_ids()

        model = ProGenForCausalLM.from_pretrained(
            str(self.model_dir),
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        model.eval().to(self.device)
        self.model = model

        cfg = model.config
        self.n_layer = cfg.n_layer
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        # 自回归位置上限即 config.n_positions（max_position_embeddings 是其别名）。
        self.max_len = cfg.n_positions

        self.wte = model.transformer.wte
        self.ln_f = model.transformer.ln_f
        self.lm_head = model.lm_head
        self.blocks = list(model.transformer.h)
        # 注意力层实际使用的旋转维度（ProGenAttention.__init__ 中由 config.rotary_dim 得来）。
        self.rotary_dim = int(self.blocks[0].attn.rotary_dim)
        # 基准使用 scale_attn = sqrt(head_dim)，注意力权重按除法缩放，逐位保持同一顺序。
        self.scale_attn = self.blocks[0].attn.scale_attn

        self._build_rope_tables()

        # qkv_proj 与 mlp.fc_in 共享同一个输入（ln_1 的输出），把两者权重沿
        # 输出维拼接成 (n_embd, 4608+6144)，一次矩阵乘算完再切开使用。
        self.fused_width = int(self.blocks[0].attn.qkv_proj.weight.shape[0])
        self.fused_weight = [
            torch.cat([block.attn.qkv_proj.weight, block.mlp.fc_in.weight], dim=0)
            for block in self.blocks
        ]
        self.fused_bias = [block.mlp.fc_in.bias for block in self.blocks]

        # KV 缓冲区（输入无关的容量，内容在 reset()/generate() 中被覆盖）
        self._cache_key = None
        self._k_cache = None
        self._v_cache = None

        # CUDA Graph 状态
        self._graph = None
        self._graph_key = None
        self._graph_supported = True
        self._input_buf = None
        self._pos_buf = None
        self._counter = None
        self._mask_buf = None
        self._tokens_out = None

    # ------------------------------------------------------------------ #
    # 初始化辅助
    # ------------------------------------------------------------------ #
    def _canonical_amino_acid_ids(self) -> torch.Tensor:
        ids = [self.tokenizer.token_to_id(letter) for letter in AMINO_ACIDS]
        if any(token_id is None for token_id in ids):
            raise RuntimeError("Tokenizer is missing a canonical amino-acid token")
        self.token_ids = [int(token_id) for token_id in ids]
        self.token_chars = {token_id: letter for token_id, letter in zip(self.token_ids, AMINO_ACIDS)}
        return torch.tensor(self.token_ids, dtype=torch.long, device=self.device)

    def _build_rope_tables(self) -> None:
        """预计算整个上下文长度内的 sin/cos 表，结果与 fixed_pos_embedding 逐位相同。"""
        dim = self.rotary_dim
        with torch.no_grad():
            inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2) / dim))
            sinusoid = torch.einsum(
                "i , j -> i j", torch.arange(self.max_len), inv_freq
            ).float()
            cos = torch.cos(sinusoid)
            sin = torch.sin(sinusoid)
            # apply_rotary_pos_emb 对每个位置做 repeat_interleave(2)。
            self.cos_tab = cos[None, :, None, :].repeat_interleave(2, 3).contiguous().to(self.device)
            self.sin_tab = sin[None, :, None, :].repeat_interleave(2, 3).contiguous().to(self.device)
            # 只在 Prefill 使用，且是布尔掩码，避免 float 掩码的额外内存与转换。
            self.causal = torch.tril(
                torch.ones(self.max_len, self.max_len, dtype=torch.bool, device=self.device)
            )
        self.masked_bias = self.blocks[0].attn.masked_bias

    # ------------------------------------------------------------------ #
    # 请求间状态
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """清除上一请求的输入相关数据。

        模型、RoPE 表、因果掩码、KV 容量与已捕获的 Graph 属输入无关资源，
        按 docs/INTERFACE.md 第 5 节可以保留；这里把缓冲区内容清空，
        避免上一请求的数据残留。本方法在计时区间之外调用。
        """
        if self._k_cache is not None:
            for tensor in self._k_cache:
                tensor.zero_()
            for tensor in self._v_cache:
                tensor.zero_()
        if self._mask_buf is not None:
            self._mask_buf.fill_(_MASK_VALUE)

    @property
    def metadata(self) -> dict:
        return {
            "team_name": self.team_name,
            "precision": "fp32",
            "description": "precomputed RoPE + static KV + fused qkv/fc_in GEMM + CUDA Graph decode",
            "graph": self._graph is not None,
        }

    # ------------------------------------------------------------------ #
    # KV Cache
    # ------------------------------------------------------------------ #
    def _ensure_cache(self, batch: int, need: int) -> None:
        """按 (batch, need) 复用 KV 缓冲区。

        形状变化时必须重新分配；已捕获的 Graph 绑定了旧张量地址，
        因此同时作废 Graph。
        """
        key = (batch, need)
        if self._cache_key == key:
            return
        shape = (batch, self.n_head, need, self.head_dim)
        self._k_cache = [
            torch.zeros(shape, device=self.device, dtype=torch.float32)
            for _ in range(self.n_layer)
        ]
        self._v_cache = [
            torch.zeros(shape, device=self.device, dtype=torch.float32)
            for _ in range(self.n_layer)
        ]
        self._cache_key = key
        self._graph = None
        self._graph_key = None

    def _clear_caches(self) -> None:
        """把 KV 缓冲区内容清零（容量与张量地址保持不变，Graph 仍可复用）。"""
        if self._k_cache is None:
            return
        for tensor in self._k_cache:
            tensor.zero_()
        for tensor in self._v_cache:
            tensor.zero_()

    # ------------------------------------------------------------------ #
    # 即时前向（Prefill 与回退路径）
    # ------------------------------------------------------------------ #
    def _forward(self, input_ids: torch.Tensor, pos: int) -> torch.Tensor:
        """处理 [pos, pos+S) 位置的 input_ids，返回最后位置的原始 logits (B, vocab)。"""
        batch, seq = input_ids.shape
        head, dim, embd = self.n_head, self.head_dim, self.n_embd
        rotary_dim = self.rotary_dim
        chunk = dim * head // _MP_NUM
        total = pos + seq
        prefill = seq > 1

        h = self.wte(input_ids)

        cos = self.cos_tab[:, pos:total]
        sin = self.sin_tab[:, pos:total]
        if prefill:
            mask = self.causal[pos:total, :total]
            masked_bias = self.masked_bias
        scale = self.scale_attn

        for index, block in enumerate(self.blocks):
            attn = block.attn
            x = block.ln_1(h)

            # 一次矩阵乘同时得到 qkv 与 fc_in 的输入投影，再沿输出维切开。
            fused = torch.nn.functional.linear(x, self.fused_weight[index])
            qkv = fused[..., : self.fused_width]
            hidden = fused[..., self.fused_width :] + self.fused_bias[index]

            # (B, S, 3E) -> (3, B, S, H, D)，与原始 split 的取值顺序（query, value, key）一致。
            qkv = qkv.reshape(batch, seq, _MP_NUM, 3, chunk).permute(3, 0, 1, 2, 4)
            qkv = qkv.reshape(3, batch, seq, head, dim)
            q, v, k = qkv[0], qkv[1], qkv[2]

            # 旋转 q/k 的前 rotary_dim 维：与原式 q*cos + rotate(q)*sin 逐项同序。
            q_head = q[..., :rotary_dim]
            k_head = k[..., :rotary_dim]
            q_rot = q_head * cos + _rotate_every_two(q_head) * sin
            k_rot = k_head * cos + _rotate_every_two(k_head) * sin
            q = torch.cat((q_rot, q[..., rotary_dim:]), dim=-1)
            k = torch.cat((k_rot, k[..., rotary_dim:]), dim=-1)

            # (B, S, H, D) -> (B, H, S, D)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            k_cache = self._k_cache[index]
            v_cache = self._v_cache[index]
            k_cache[:, :, pos:total] = k
            v_cache[:, :, pos:total] = v
            k_all = k_cache[:, :, :total]
            v_all = v_cache[:, :, :total]

            weights = torch.matmul(q, k_all.transpose(-1, -2))
            weights = weights / scale
            if prefill:
                weights = torch.where(mask, weights, masked_bias)
            weights = torch.softmax(weights, dim=-1)

            out = torch.matmul(weights, v_all)
            out = out.transpose(1, 2).reshape(batch, seq, embd)
            out = attn.out_proj(out)

            hidden = block.mlp.act(hidden)
            hidden = block.mlp.fc_out(hidden)

            h = out + hidden + h

        h = self.ln_f(h)
        return self.lm_head(h[:, -1:])[:, 0]

    # ------------------------------------------------------------------ #
    # CUDA Graph 解码步
    # ------------------------------------------------------------------ #
    def _graph_decode_step(self) -> None:
        """一次解码步的完整计算，供 CUDA Graph 捕获与重放。

        所有形状固定，所有会变化的量（位置、掩码、输出下标）都是设备张量，
        因此整步可以被捕获为一张图。函数内部不得出现任何 CPU 同步。
        """
        batch = self._graph_batch
        head, dim, embd = self.n_head, self.head_dim, self.n_embd
        rotary_dim = self.rotary_dim
        chunk = dim * head // _MP_NUM
        index1 = self._pos_buf.view(1)
        scale = self.scale_attn

        # 让当前位置对注意力可见；此前位置已在前几步置零。
        self._mask_buf.index_fill_(0, index1, 0.0)

        cos = self.cos_tab.index_select(1, index1)
        sin = self.sin_tab.index_select(1, index1)

        h = self.wte(self._input_buf)

        for index, block in enumerate(self.blocks):
            attn = block.attn
            x = block.ln_1(h)

            # 一次矩阵乘同时得到 qkv 与 fc_in 的输入投影，再沿输出维切开。
            fused = torch.nn.functional.linear(x, self.fused_weight[index])
            qkv = fused[..., : self.fused_width]
            hidden = fused[..., self.fused_width :] + self.fused_bias[index]

            qkv = qkv.reshape(batch, 1, _MP_NUM, 3, chunk).permute(3, 0, 1, 2, 4)
            qkv = qkv.reshape(3, batch, 1, head, dim)
            q, v, k = qkv[0], qkv[1], qkv[2]

            q_head = q[..., :rotary_dim]
            k_head = k[..., :rotary_dim]
            q_rot = q_head * cos + _rotate_every_two(q_head) * sin
            k_rot = k_head * cos + _rotate_every_two(k_head) * sin
            q = torch.cat((q_rot, q[..., rotary_dim:]), dim=-1)
            k = torch.cat((k_rot, k[..., rotary_dim:]), dim=-1)

            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            k_cache = self._k_cache[index]
            v_cache = self._v_cache[index]
            k_cache.index_copy_(2, index1, k)
            v_cache.index_copy_(2, index1, v)

            weights = torch.matmul(q, k_cache.transpose(-1, -2))
            weights = weights / scale
            # 未写入的位置加 -1e9，softmax 后权重为 0，等价于不可见。
            weights = weights + self._mask_buf
            weights = torch.softmax(weights, dim=-1)

            out = torch.matmul(weights, v_cache)
            out = out.transpose(1, 2).reshape(batch, 1, embd)
            out = attn.out_proj(out)

            hidden = block.mlp.act(hidden)
            hidden = block.mlp.fc_out(hidden)

            h = out + hidden + h

        h = self.ln_f(h)
        logits = self.lm_head(h)[:, -1, :]
        choice = logits.index_select(-1, self.allowed_ids).argmax(dim=-1)
        token = self.allowed_ids.index_select(0, choice).view(batch, 1)

        # 写回输出序列与下一步输入，并推进位置与计数。
        self._tokens_out.index_copy_(1, self._counter.view(1), token)
        self._input_buf.copy_(token)
        self._counter.add_(1)
        self._pos_buf.add_(1)

    def _capture_graph(self, batch: int, need: int, max_new_tokens: int) -> bool:
        """为 (batch, need) 捕获解码图；失败时返回 False 并回退到即时路径。"""
        if not self._graph_supported:
            return False
        try:
            self._graph_batch = batch
            self._graph_need = need
            self._input_buf = torch.zeros((batch, 1), dtype=torch.long, device=self.device)
            self._pos_buf = torch.zeros((), dtype=torch.long, device=self.device)
            self._counter = torch.zeros((), dtype=torch.long, device=self.device)
            self._mask_buf = torch.full(
                (need,), _MASK_VALUE, dtype=torch.float32, device=self.device
            )
            self._tokens_out = torch.zeros(
                (batch, max(need, max_new_tokens)), dtype=torch.long, device=self.device
            )

            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # 预热若干次，让所有中间张量在 Graph 专用内存池中就位。
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._graph_decode_step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            with torch.cuda.graph(graph):
                self._graph_decode_step()
            torch.cuda.synchronize()

            self._graph = graph
            self._graph_key = (batch, need)
            print(f"[solution] CUDA Graph captured: batch={batch}, need={need}", flush=True)
            return True
        except Exception as exc:
            # 环境不支持 Graph 时保持功能正确，仅损失加速。
            print(f"[solution] CUDA Graph unavailable, using eager decode: {exc}", flush=True)
            self._graph = None
            self._graph_key = None
            self._graph_supported = False
            self._mask_buf = None
            self._tokens_out = None
            self._input_buf = None
            self._pos_buf = None
            self._counter = None
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            return False

    # ------------------------------------------------------------------ #
    # 生成
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_prefixes(prefixes: Sequence[str]) -> list[str]:
        if not isinstance(prefixes, (list, tuple)) or not prefixes:
            raise ValueError("prefixes must be a non-empty list of strings")
        values = [str(prefix) for prefix in prefixes]
        if any(not value for value in values):
            raise ValueError("prefixes cannot contain an empty string")
        return values

    def generate(self, prefixes: list[str], max_new_tokens: int) -> list[str]:
        """按输入顺序返回新生成的氨基酸后缀，不包含原输入前缀。

        Args:
            prefixes: 同一请求的输入前缀列表，列表长度即本次 Batch Size。
            max_new_tokens: 每条结果必须生成的氨基酸字母数。

        Returns:
            与 prefixes 等长的 list[str]，每个字符串恰含 max_new_tokens 个
            大写氨基酸字母，字符范围为 ACDEFGHIKLMNPQRSTVWY。
        """
        prefixes = self._check_prefixes(prefixes)
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        encoded = [self.tokenizer.encode(prefix).ids for prefix in prefixes]
        if len({len(row) for row in encoded}) != 1:
            raise ValueError("all prefixes in one request must have equal token length")
        prefix_len = len(encoded[0])
        if prefix_len + max_new_tokens > self.max_len:
            raise ValueError("prefix + max_new_tokens exceeds the model context length")

        batch = len(encoded)
        need = prefix_len + max_new_tokens
        self._ensure_cache(batch, need)

        allowed = self.allowed_ids

        with torch.no_grad():
            # 先建立 Graph：捕获前的预热会真实执行若干解码步并写入 KV，
            # 必须在此之后清空，再做 Prefill，否则前缀的 KV 会被覆盖。
            if self._graph_key != (batch, need):
                self._capture_graph(batch, need, max_new_tokens)
                self._clear_caches()
            use_graph = self._graph is not None and self._graph_key == (batch, need)

            # Prefill 走即时路径：每次请求只发生一次，形状随 L 变化。
            current = torch.tensor(encoded, dtype=torch.long, device=self.device)
            logits = self._forward(current, 0)
            choice = logits.index_select(-1, allowed).argmax(dim=-1)
            first = allowed.index_select(0, choice)

            if use_graph:
                # 位置从 prefill 之后继续；掩码把已写入的 prefix 位置置零。
                self._pos_buf.fill_(prefix_len)
                self._counter.fill_(1)
                self._mask_buf.fill_(_MASK_VALUE)
                self._mask_buf[:prefix_len] = 0.0
                self._input_buf.copy_(first.view(batch, 1))
                self._tokens_out[:, 0] = first
                for _ in range(max_new_tokens - 1):
                    self._graph.replay()
                generated = self._tokens_out[:, :max_new_tokens].tolist()
            else:
                steps: list[torch.Tensor] = [first]
                position = prefix_len
                current = first.unsqueeze(1)
                for _ in range(max_new_tokens - 1):
                    logits = self._forward(current, position)
                    position += 1
                    choice = logits.index_select(-1, allowed).argmax(dim=-1)
                    token = allowed.index_select(0, choice)
                    steps.append(token)
                    current = token.unsqueeze(1)
                generated = torch.stack(steps, dim=1).tolist()

        return ["".join(self.token_chars[token_id] for token_id in row) for row in generated]

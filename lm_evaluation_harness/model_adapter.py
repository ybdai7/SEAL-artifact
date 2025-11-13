# my_model_adapter.py
from lm_eval.api.model import LM
from lm_eval.api.instance import Instance
import torch
import torch.nn.functional as F

class MyHFInMemoryLM(LM):
    def __init__(self, model, tokenizer, device="cuda", max_length=4096, max_bs=16):
        super().__init__()
        self.model = model.to(device).eval()
        self.tok = tokenizer
        self.device = device
        self.max_length = int(max_length)
        self._max_bs = int(max_bs)

        # pad/eos 兜底
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = getattr(self.tok, "eos_token_id", None)
        if getattr(self.model.generation_config, "pad_token_id", None) is None:
            self.model.generation_config.pad_token_id = self.tok.pad_token_id
        if getattr(self.model.generation_config, "eos_token_id", None) is None:
            self.model.generation_config.eos_token_id = getattr(self.tok, "eos_token_id", None)

    @property
    def max_batch_size(self):
        # 让 harness 按批次多次调用 -> 进度条逐批推进
        return self._max_bs

    @property
    def eot_token_id(self):
        return self.tok.eos_token_id

    def tok_encode(self, s: str):
        return self.tok.encode(s, add_special_tokens=False)

    def tok_decode(self, ids):
        return self.tok.decode(ids)

    def _ids(self, text: str):
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(self.device)

    # ---- helpers: 兼容 tuple / Instance 两种格式 ----
    def _get_args(self, req):
        # 返回 (args_tuple, kwargs_dict)
        if isinstance(req, Instance):
            args = tuple(getattr(req, "args", ()) or ())
            kw   = getattr(req, "kwargs", None) or {}
            if not isinstance(kw, dict):
                kw = {}
            return args, kw

        if isinstance(req, (tuple, list)):
            return tuple(req), {}

        if isinstance(req, dict):
            if "args" in req:
                return tuple(req.get("args", ())), dict(req.get("kwargs", {}) or {})
            if "context" in req or "continuation" in req:
                return (req.get("context", ""), req.get("continuation", "")), {}
            if "text" in req:
                return (req["text"],), {}

        return (str(req),), {}

    def _norm_until(self, until):
        if isinstance(until, str):
            return [until]
        return list(until or [])

    # ================== loglikelihood（批量） ==================
    def loglikelihood(self, requests):
        """
        批量：对变长样本做 padding + mask，只对 continuation 段累计 NLL。
        返回 [(-nll, True)] * B
        """
        outs = []
        B = len(requests)
        contexts, continuations = [], []

        for req in requests:
            args, _ = self._get_args(req)
            if len(args) == 2:
                ctx, cont = args
            else:
                ctx, cont = "", args[0]
            contexts.append(ctx or "")
            continuations.append(cont or "")

        # 编码并拼接 (ctx + cont)，记录各段长度
        ctx_ids_list, cont_ids_list, full_ids_list = [], [], []
        ctx_lens, cont_lens, full_lens = [], [], []
        for ctx, cont in zip(contexts, continuations):
            ctx_ids  = self._ids(ctx) if ctx else torch.tensor([], dtype=torch.long, device=self.device)
            cont_ids = self._ids(cont)
            if ctx_ids.numel() == 0:
                full = cont_ids
            else:
                full = torch.cat([ctx_ids, cont_ids], dim=0)
            ctx_ids_list.append(ctx_ids)
            cont_ids_list.append(cont_ids)
            full_ids_list.append(full)
            ctx_lens.append(ctx_ids.numel())
            cont_lens.append(cont_ids.numel())
            full_lens.append(full.numel())

        max_len = max(full_lens) if full_lens else 0
        if max_len == 0:
            return [(-0.0, True) for _ in range(B)]

        # pad 到同长度
        input_ids = torch.full((B, max_len), fill_value=self.tok.pad_token_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=self.device)
        # mask 只覆盖 continuation 段，用于累计 loss
        cont_mask = torch.zeros((B, max_len-1), dtype=torch.bool, device=self.device)  # 对应 logits 的对齐

        for i, full in enumerate(full_ids_list):
            L = full.shape[0]
            input_ids[i, :L] = full
            attn_mask[i, :L] = 1
            # 对 logits 对齐：预测位置是 [0..L-2]，其中 continuation 对应的是 [-cont_len..-1]（去掉最后一个）
            cL = cont_lens[i]
            if cL > 0:
                start_pos = (L - cL - 1)  # 在 logits 维度中的起点
                end_pos   = (L - 1)       # 不包含
                if start_pos < 0:  # 边界保护
                    start_pos = 0
                cont_mask[i, start_pos:end_pos] = True

        with torch.no_grad():
            logits = self.model(input_ids[:, :-1], attention_mask=attn_mask[:, :-1]).logits  # [B, max_len-1, V]

        # 计算逐 token 的 NLL，只取 cont_mask 的部分求和
        logit_flat = logits.reshape(-1, logits.size(-1))
        target_flat = input_ids[:, 1:].reshape(-1)

        # 全量 CE（逐 token）
        ce_all = F.cross_entropy(logit_flat, target_flat, reduction="none")  # [B*(max_len-1)]
        ce_all = ce_all.view(B, -1)  # [B, max_len-1]

        nlls = (ce_all * cont_mask.float()).sum(dim=1).tolist()
        outs = [(-nll, True) for nll in nlls]
        return outs

    # ================== loglikelihood_rolling（逐样本滑窗） ==================
    def loglikelihood_rolling(self, requests):
        results = []
        for req in requests:
            args, _ = self._get_args(req)   # (text,)
            text = args[0] if len(args) else ""
            ids = self._ids(text)
            T = ids.shape[0]
            if T <= 1:
                results.append(0.0)
                continue

            window = min(self.max_length, T)
            stride = max(1, window - 1)
            start = 0
            total_nll = 0.0

            while True:
                end = min(start + window, T)
                chunk = ids[start:end]
                if chunk.shape[0] > 1:
                    with torch.no_grad():
                        logits = self.model(chunk[:-1].unsqueeze(0)).logits  # [1, L-1, V]
                    targets = chunk[1:].unsqueeze(0)  # [1, L-1]
                    if start > 0:
                        logits  = logits[:, 1:, :]
                        targets = targets[:, 1:]
                    if targets.numel() > 0:
                        ce = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            targets.reshape(-1),
                            reduction="sum",
                        ).item()
                        total_nll += ce
                if end >= T:
                    break
                start += stride

            results.append(-total_nll)
        return results

    # ================== generate_until（批量） ==================
    def generate_until(self, requests):
        """
        批量生成：
          - 统一使用该批次的 max(max_gen_toks)，再按各自需要截断
          - per-sample until 截断
        """
        B = len(requests)
        contexts, untils = [], []
        max_new_tokens_list, do_samples, temps, top_ps = [], [], [], []

        for req in requests:
            args, kwargs = self._get_args(req)
            if len(args) == 2:
                context, until = args
            else:
                context = args[0] if len(args) else ""
                until = kwargs.get("until", [])
            contexts.append(context or "")
            untils.append(self._norm_until(until))
            max_new_tokens_list.append(int(kwargs.get("max_gen_toks", 256)))
            do_samples.append(bool(kwargs.get("do_sample", False)))
            temps.append(float(kwargs.get("temperature", 1.0)))
            top_ps.append(float(kwargs.get("top_p", 1.0)))

        max_new = int(max(max_new_tokens_list)) if max_new_tokens_list else 256
        do_sample = any(do_samples)
        temperature = max(temps) if temps else 1.0
        top_p = max(top_ps) if top_ps else 1.0

        # 批量编码
        enc = self.tok(
            contexts,
            return_tensors="pt",
            padding=True,
            truncation=False
        )
        input_ids = enc.input_ids.to(self.device)
        attention_mask = enc.attention_mask.to(self.device)
        input_lens = attention_mask.sum(dim=1)

        gen_kwargs = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=getattr(self.tok, "eos_token_id", None),
            return_dict_in_generate=False
        )

        with torch.no_grad():
            gen_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs
            )

        outs = []
        for i in range(B):
            start = int(input_lens[i].item())
            full_ids = gen_ids[i]
            new_ids = full_ids[start:]

            # 按每个样本自己的 max_gen_toks 再截长
            per_max = max_new_tokens_list[i]
            if per_max < new_ids.shape[0]:
                new_ids = new_ids[:per_max]

            text = self.tok.decode(new_ids, skip_special_tokens=True)

            # until 截断
            cut = len(text)
            for u in untils[i]:
                if not u:
                    continue
                idx = text.find(u)
                if idx != -1:
                    cut = min(cut, idx)
            outs.append(text[:cut])

        return outs

    # ================== greedy_until（批量，复用 generate_until） ==================
    def greedy_until(self, requests):
        """
        复用 batched generate_until：把 do_sample 设为 False。
        """
        # 把请求的 kwargs 改成贪心设置
        patched = []
        for req in requests:
            args, kwargs = self._get_args(req)
            kw = dict(kwargs or {})
            kw["do_sample"] = False
            kw["temperature"] = 1.0
            kw["top_p"] = 1.0
            patched.append(Instance(args=args, kwargs=kw) if isinstance(req, Instance) else {"args": args, "kwargs": kw})
        return self.generate_until(patched)

import math
import re
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Optional, List, Dict, Tuple, Union
from datasets import load_dataset
from .ft_ds import SFTConversationDataset, DataCollatorForSFT

try:
    from torch.nn.utils.stateless import functional_call
except Exception:
    try:
        from torch.func import functional_call
    except Exception:
        functional_call = None

from transformers import AutoModelForCausalLM, AutoTokenizer

def _match_lora_target_names(named_parameters, heuristics=("q_proj", "k_proj", "v_proj", "down_proj", "up_proj", "wq", "wk", "wv", ".attn.", ".mlp.")):
    names = []
    for n, p in named_parameters:
        if n.endswith(".weight") and p.ndim == 2:
            low = n.lower()
            for h in heuristics:
                if h in low:
                    names.append(n)
                    break
    return names

def _create_lora_deltas(param_shapes: Dict[str, Tuple[int,int]], rank: int, device: torch.device):
    deltas = {}
    for name, shape in param_shapes.items():
        out, inn = shape
        r = min(rank, out, inn)
        A = torch.nn.Parameter(torch.randn(out, r, device=device) * 0.01)
        B = torch.nn.Parameter(torch.randn(r, inn, device=device) * 0.01)
        deltas[name] = (A, B)
    return deltas


def distill_wmed_model(
    student_model,
    tok: Optional[object],
    hparams,
    *,
    ds: Union[str, "datasets.Dataset", list] = "alpaca",
    device: str = "cuda",
    teacher_device: Optional[str] = None,

    teacher_model_names: Optional[List[str]] = None,
    teacher_weights: Optional[List[float]] = None,
    teacher_torch_dtype: Optional[torch.dtype] = None,
    cache_dir: Optional[str] = "your_cache_dir",

    teacher_device_map: Optional[str] = "auto",
    teacher_load_in_8bit: bool = False,
    teacher_load_in_4bit: bool = False,
    teacher_microbatch: int = 0,
    teacher_autocast: bool = True,

    max_steps: int = 2000,
    batch_size: int = 8,
    lr: float = 5e-3,
    weight_decay: float = 0.0,
    temperature: float = 2.0,
    alpha_kd: float = 1.0,
    alpha_ce: float = 0.0,

    update_mode: str = "full",   # "full" | "lora" | "layer_full" | "layer_lora"
    lora_rank: int = 8,
    partial_lora_ids: Optional[List[int]] = None,

    max_length: int = 256,
    packing: bool = True,
    verbose: bool = True,
):
    import math, re, random
    from typing import List, Dict, Tuple, Optional, Union
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from datasets import load_dataset

    # ====== helpers ======
    def _match_lora_target_names(named_parameters, heuristics=("q_proj", "k_proj", "v_proj", "down_proj", "up_proj", "wq", "wk", "wv", ".attn.", ".mlp.")):
        names = []
        for n, p in named_parameters:
            if n.endswith(".weight") and p.ndim == 2:
                low = n.lower()
                for h in heuristics:
                    if h in low:
                        names.append(n); break
        return names

    def _create_lora_deltas(param_shapes: Dict[str, Tuple[int,int]], rank: int, device: torch.device):
        deltas = {}
        for name, shape in param_shapes.items():
            out, inn = shape
            r = min(rank, out, inn)
            A = nn.Parameter(torch.randn(out, r, device=device) * 0.01)
            B = nn.Parameter(torch.randn(r, inn, device=device) * 0.01)
            deltas[name] = (A, B)
        return deltas

    try:
        from torch.nn.utils.stateless import functional_call
    except Exception:
        try:
            from torch.func import functional_call
        except Exception:
            functional_call = None

    from transformers import AutoModelForCausalLM

    assert update_mode in ("full", "lora", "layer_full", "layer_lora")
    assert temperature > 0.0, "temperature must be > 0"

    device = torch.device(device)
    teacher_device = torch.device(teacher_device) if teacher_device else device

    if teacher_model_names is None or len(teacher_model_names) == 0:
        teacher_model_names = ["meta-llama/Llama-2-7b-chat-hf"]

    teachers, teacher_vocab_sizes = [], []
    for name in teacher_model_names:
        tm = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=teacher_torch_dtype or next(student_model.parameters()).dtype,
            cache_dir=cache_dir,
            device_map=teacher_device_map,
            load_in_8bit=teacher_load_in_8bit,
            load_in_4bit=teacher_load_in_4bit,
        )
        if teacher_device_map is None:
            tm.to(teacher_device)
        tm.eval()
        teachers.append(tm)
        teacher_vocab_sizes.append(tm.get_input_embeddings().num_embeddings)

    if teacher_weights is None:
        teacher_weights = [1.0 / len(teachers)] * len(teachers)
    else:
        assert len(teacher_weights) == len(teachers), "teacher_weights length mismatch"
        s = sum(teacher_weights); assert s > 0, "teacher_weights must sum > 0"
        teacher_weights = [w / s for w in teacher_weights]

    # ====== 学生与 tokenizer ======
    student_model.to(device).train()
    if tok is None:
        raise ValueError("Must pass student tokenizer tok.")
    student_tok = tok

    student_vocab = getattr(student_tok, "vocab_size", None)
    if student_vocab is None:
        try:
            student_vocab = student_model.get_input_embeddings().num_embeddings
        except Exception:
            student_vocab = len(student_tok)
    common_vocab = int(min([student_vocab] + teacher_vocab_sizes))
    if verbose:
        print(f"[vocab] student={student_vocab}, teachers={teacher_vocab_sizes} -> common={common_vocab}")

    from .ft_ds import SFTConversationDataset, DataCollatorForSFT
    def _load_raw(name_or_obj):
        try:
            from datasets import Dataset as HFDataset
        except Exception:
            HFDataset = None
        if HFDataset is not None and isinstance(name_or_obj, HFDataset):
            return name_or_obj
        name = str(name_or_obj).lower()
        if name == "alpaca":
            return load_dataset("yahma/alpaca-cleaned", split="train", cache_dir=cache_dir)
        elif name in ("ultrachat", "ultrachat200k"):
            return load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", cache_dir=cache_dir)
        elif name == "sharegpt":
            return load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered", data_files="ShareGPT_V3_unfiltered_cleaned_split.json", split="train", cache_dir=cache_dir)
        elif name in ("openorca", "open-orca"):
            return load_dataset("Open-Orca/OpenOrca", split="train", cache_dir=cache_dir)
        elif name in ("oasst1", "openassistant"):
            return load_dataset("OpenAssistant/oasst1", split="train", cache_dir=cache_dir)
        elif name in ("wizardlm_evol", "wizardlm"):
            return load_dataset("WizardLM/WizardLM_evol_instruct_V2_196k", split="train", cache_dir=cache_dir)
        elif name in ("vicuna70k", "wizard_vicuna_70k"):
            return load_dataset("ehartford/wizard_vicuna_70k", split="train", cache_dir=cache_dir)
        elif name in ("platypus", "open-platypus"):
            return load_dataset("garage-bAInd/Open-Platypus", split="train", cache_dir=cache_dir)
        elif name in ("belle", "belle-1m"):
            return load_dataset("BelleGroup/train_1M_CN", split="train", cache_dir=cache_dir)
        elif name in ("belle-0.5m", "belle-0_5m"):
            return load_dataset("BelleGroup/train_0.5M_CN", split="train[:50%]", cache_dir=cache_dir)
        elif name in ("guanaco", "oasst-guanaco"):
            return load_dataset("TimDettmers/openassistant-guanaco", split="train", cache_dir=cache_dir)
        elif name.startswith("hf:"):
            try:
                _, repo, split = str(name_or_obj).split(":", 2)
                return load_dataset(repo, split=split, cache_dir=cache_dir)
            except Exception as e:
                raise ValueError(f"Unrecognized hf spec: {name_or_obj} ({e})")
        else:
            raise ValueError(f"Unknown ds: {name_or_obj}")

    def _wrap_sft(raw_ds):
        return SFTConversationDataset(raw_ds)

    collator = DataCollatorForSFT(student_tok, max_length=max_length, packing=packing)
    multi_mode = isinstance(ds, (list, dict))

    if not multi_mode:
        raw_ds = _load_raw(ds)
        train_ds = _wrap_sft(raw_ds)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator, drop_last=True)
        if verbose:
            print(f"[data] single-dataset: {ds} (size={len(train_ds)})")
        next_mixed_batch = None
    else:
        if isinstance(ds, list):
            names_or_objs = list(ds); weights = [1.0] * len(names_or_objs)
        else:
            names_or_objs = list(ds.keys()); weights = [float(w) for w in ds.values()]
        datasets_wrapped = []
        for src in names_or_objs:
            raw = _load_raw(src); dsw = _wrap_sft(raw); datasets_wrapped.append(dsw)
            if verbose: print(f"[data] {src}: size={len(dsw)}")
        loaders = [DataLoader(dsw, batch_size=batch_size, shuffle=True, collate_fn=collator, drop_last=True) for dsw in datasets_wrapped]
        iters = [iter(ld) for ld in loaders]
        base = 100
        total_w = sum(weights) + 1e-8
        counts = [max(1, int(round(w / total_w * base))) for w in weights]
        schedule = []
        for i, c in enumerate(counts): schedule.extend([i] * c)
        random.shuffle(schedule)
        sched_len, sched_ptr = len(schedule), 0
        def next_mixed_batch():
            nonlocal sched_ptr, iters
            for _ in range(len(loaders) * 2):
                idx = schedule[sched_ptr]; sched_ptr = (sched_ptr + 1) % sched_len
                try: return next(iters[idx])
                except StopIteration:
                    iters[idx] = iter(loaders[idx]); return next(iters[idx])
            raise RuntimeError("Failed to fetch mixed batch.")
        if verbose:
            ratio = [round(c / max(1, sum(counts)), 4) for c in counts]
            print(f"[mix] weighted round-robin enabled. ratios={list(zip([str(n) for n in names_or_objs], ratio))}")

    layer_pat = re.compile(r"\.layers\.(\d+)\.")
    alt_pats = [re.compile(r"\.h\.(\d+)\."), re.compile(r"encoder\.layer\.(\d+)\.")]
    def name_belongs_to_layers(name: str, layer_ids: List[int]) -> bool:
        m = layer_pat.search(name)
        if m: return int(m.group(1)) in layer_ids
        for pat in alt_pats:
            m2 = pat.search(name)
            if m2: return int(m2.group(1)) in layer_ids
        return False

    layer_ids = partial_lora_ids if partial_lora_ids is not None else getattr(hparams, "layers", [])
    named = list(student_model.named_parameters())
    lora_param_names: List[str] = []
    lora_deltas: Dict[str, Tuple[nn.Parameter, nn.Parameter]] = {}

    if update_mode in ("lora", "layer_lora"):
        lora_param_names = _match_lora_target_names(named)
        if update_mode == "layer_lora":
            if len(layer_ids) == 0:
                raise ValueError("update_mode='layer_lora' requires hparams.layers 或 partial_lora_ids。")
            lora_param_names = [n for n in lora_param_names if name_belongs_to_layers(n, layer_ids)]
        if len(lora_param_names) == 0:
            for n, p in named:
                if n.endswith(".weight") and p.ndim == 2:
                    if update_mode == "layer_lora" and len(layer_ids) > 0 and (not name_belongs_to_layers(n, layer_ids)):
                        continue
                    lora_param_names.append(n)
                    if len(lora_param_names) >= 8: break
        if verbose:
            print(f"[distill] LoRA targets (sample up to 16): {lora_param_names[:16]} ... (total {len(lora_param_names)})")
        state = dict(student_model.named_parameters())
        shapes = {nm: (state[nm].shape[0], state[nm].shape[1]) for nm in lora_param_names if nm in state}
        lora_deltas = _create_lora_deltas(shapes, lora_rank, device)
        optim_params = [p for AB in lora_deltas.values() for p in AB]
        optimizer = torch.optim.AdamW(optim_params, lr=lr, weight_decay=weight_decay)
        for n, p in named:
            if n not in lora_param_names: p.requires_grad = False
    elif update_mode == "layer_full":
        if len(layer_ids) == 0:
            raise ValueError("update_mode='layer_full' requires hparams.layers 或 partial_lora_ids。")
        for n, p in named:
            p.requires_grad = name_belongs_to_layers(n, layer_ids)
        params = [p for p in student_model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise ValueError("No parameters found for layer_full; check layer ids.")
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        for p in student_model.parameters(): p.requires_grad = True
        optimizer = torch.optim.AdamW(student_model.parameters(), lr=lr, weight_decay=weight_decay)

    use_functional = ('functional_call' in globals() and functional_call is not None) and (update_mode in ("lora", "layer_lora"))
    base_state = dict(student_model.named_parameters()) if use_functional else None
    def student_forward_with_optional_lora(input_ids):
        if use_functional and lora_deltas:
            new_params = {}
            for name, p in base_state.items():
                if name in lora_deltas:
                    A, B = lora_deltas[name]
                    new_params[name] = p.to(device) + (A @ B)
                else:
                    new_params[name] = p.to(device)
            return functional_call(student_model, new_params, (input_ids,), {"output_hidden_states": False})
        else:
            return student_model(input_ids=input_ids, output_hidden_states=False)

    amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    log_every = max(1, math.floor(max_steps / 10))
    if not multi_mode: loader_iter = iter(loader)
    running = {"loss": 0.0, "kd": 0.0, "ce": 0.0}
    pad_id = getattr(student_tok, "pad_token_id", getattr(student_tok, "eos_token_id", 0))

    for step in range(1, max_steps + 1):
        if not multi_mode:
            try: batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(loader); batch = next(loader_iter)
        else:
            batch = next_mixed_batch()

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn_mask = batch.get("attention_mask", (input_ids != pad_id).to(input_ids.dtype)).to(device)

        with torch.no_grad():
            if teacher_microbatch and teacher_microbatch > 0:
                B = input_ids.size(0); prob_chunks = []
                for b0 in range(0, B, teacher_microbatch):
                    b1 = min(B, b0 + teacher_microbatch)
                    ids_mb = input_ids[b0:b1]
                    prob_mb_sum = None
                    for tm, w in zip(teachers, teacher_weights):
                        first_dev = next(tm.parameters()).device
                        ids_feed = ids_mb.to(first_dev) if teacher_device_map is not None else ids_mb.to(teacher_device)
                        T_V = tm.get_input_embeddings().num_embeddings
                        safe_id = getattr(tm.config, "pad_token_id", None)
                        if safe_id is None or safe_id < 0 or safe_id >= T_V:
                            safe_id = getattr(tm.config, "eos_token_id", None)
                        if safe_id is None or safe_id < 0 or safe_id >= T_V:
                            safe_id = 0
                        ids_feed_safe = ids_feed.clone()
                        oob = (ids_feed_safe >= T_V) | (ids_feed_safe < 0)
                        if oob.any(): ids_feed_safe[oob] = safe_id

                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=teacher_autocast):
                            t_out = tm(input_ids=ids_feed_safe, output_hidden_states=False)
                            t_logits = t_out.logits / temperature
                            t_prob = F.softmax(t_logits[..., :common_vocab], dim=-1)
                        prob_mb_sum = w * t_prob if prob_mb_sum is None else (prob_mb_sum + w * t_prob)
                    prob_chunks.append(prob_mb_sum.to(device))
                ensemble_prob = torch.cat(prob_chunks, dim=0)
            else:
                prob_sum = None
                for tm, w in zip(teachers, teacher_weights):
                    first_dev = next(tm.parameters()).device
                    ids_feed = input_ids.to(first_dev) if teacher_device_map is not None else input_ids.to(teacher_device)
                    T_V = tm.get_input_embeddings().num_embeddings
                    safe_id = getattr(tm.config, "pad_token_id", None)
                    if safe_id is None or safe_id < 0 or safe_id >= T_V:
                        safe_id = getattr(tm.config, "eos_token_id", None)
                    if safe_id is None or safe_id < 0 or safe_id >= T_V:
                        safe_id = 0
                    ids_feed_safe = ids_feed.clone()
                    oob = (ids_feed_safe >= T_V) | (ids_feed_safe < 0)
                    if oob.any(): ids_feed_safe[oob] = safe_id

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=teacher_autocast):
                        t_out = tm(input_ids=ids_feed_safe, output_hidden_states=False)
                        t_logits = t_out.logits / temperature
                        t_prob = F.softmax(t_logits[..., :common_vocab], dim=-1)
                    prob_sum = w * t_prob if prob_sum is None else (prob_sum + w * t_prob)
                ensemble_prob = prob_sum.to(device)

            ensemble_prob = ensemble_prob / (ensemble_prob.sum(dim=-1, keepdim=True) + 1e-12)

        s_out = student_forward_with_optional_lora(input_ids)
        s_logits = s_out.logits[..., :common_vocab]

        kd_loss = torch.tensor(0.0, device=device)
        if alpha_kd > 0.0:
            sup_mask = (labels != -100)
            if sup_mask.any():
                kd_mask = sup_mask
            else:
                kd_mask = (attn_mask > 0)
                if kd_mask.size(1) > 0: kd_mask[:, 0] = False
            if kd_mask.any():
                idx = kd_mask.view(-1)
                s_flat = (s_logits.view(-1, s_logits.size(-1))[idx]) / temperature
                t_flat = ensemble_prob.view(-1, ensemble_prob.size(-1))[idx]
                kd_loss = F.kl_div(
                    F.log_softmax(s_flat, dim=-1),
                    t_flat,
                    reduction="batchmean"
                ) * (temperature ** 2) * alpha_kd

        ce_loss = torch.tensor(0.0, device=device)
        if alpha_ce > 0.0:
            num_classes = s_logits.size(-1)
            if labels.dtype != torch.long: labels = labels.long()
            if (labels.max() >= num_classes) and (labels != -100).any():
                if verbose and (step == 1 or step % log_every == 0):
                    print(f"[align] CE: remap {int((labels >= num_classes).sum().item())} labels >= {num_classes} -> -100")
                labels = labels.clone()
                labels[(labels >= num_classes) & (labels != -100)] = -100
            ce_loss = F.cross_entropy(
                s_logits.view(-1, num_classes),
                labels.view(-1),
                ignore_index=-100
            ) * alpha_ce

        loss = kd_loss + ce_loss

        has_kd = (torch.is_tensor(kd_loss) and kd_loss.requires_grad)
        has_ce = (alpha_ce > 0.0) and (labels != -100).any().item()
        if (not has_kd) and (not has_ce):
            if verbose and (step % log_every == 0 or step == 1):
                print(f"[distill] step {step}: skipped (no supervised tokens; KD fallback mask empty)")
            continue

        optimizer.zero_grad()
        loss.backward()
        if update_mode in ("lora", "layer_lora"):
            torch.nn.utils.clip_grad_norm_([p for AB in lora_deltas.values() for p in AB], max_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_([p for p in student_model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()

        running["loss"] += float(loss.item())
        running["kd"] += float(kd_loss.item())
        running["ce"] += float(ce_loss.item())
        if verbose and (step % log_every == 0 or step == 1):
            print(f"[distill] step {step}/{max_steps} | avg_loss={running['loss']/step:.6f} | avg_kd={running['kd']/step:.6f} | avg_ce={running['ce']/step:.6f}")

    if update_mode in ("lora", "layer_lora"):
        state = dict(student_model.named_parameters())
        with torch.no_grad():
            for name, (A, B) in lora_deltas.items():
                if name in state:
                    param = state[name]
                    param.data = param.data + (A @ B).to(param.dtype).to(param.device)
        lora_deltas.clear()

    student_model.eval()
    return student_model
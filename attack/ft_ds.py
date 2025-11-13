# finetune_lora_sft_dataset.py
import json, os, io
from typing import List, Dict, Any, Optional, Union, Iterable, Tuple
import torch
from torch.utils.data import Dataset

IGNORE_INDEX = -100


def _normalize_sample(obj: Any) -> Dict[str, Any]:
    # Case A: Alpaca-style {"instruction","input","output"}
    if isinstance(obj, dict) and "instruction" in obj and "output" in obj:
        inst = str(obj.get("instruction", ""))
        inp  = str(obj.get("input", "") or "")
        user = (inst + ("\n" + inp if inp else "")).strip()
        assistant = str(obj.get("output", ""))
        sys = str(obj.get("system", "") or "")
        msgs = []
        if sys:
            msgs.append({"role":"system","content":sys})
        msgs.append({"role":"user","content":user})
        msgs.append({"role":"assistant","content":assistant})
        return {"messages": msgs}

    # Case B: ShareGPT-like {"conversations":[{"from":"human"/"gpt","value":...}, ...]}
    if isinstance(obj, dict) and "conversations" in obj and isinstance(obj["conversations"], list):
        sys = str(obj.get("system","") or "")
        msgs = []
        if sys:
            msgs.append({"role":"system","content":sys})
        for turn in obj["conversations"]:
            if not isinstance(turn, dict): continue
            frm = str(turn.get("from","")).lower()
            val = str(turn.get("value",""))
            if frm in ("human","user"):
                msgs.append({"role":"user","content":val})
            elif frm in ("gpt","assistant","bot"):
                msgs.append({"role":"assistant","content":val})
        if len(msgs)==0 or msgs[-1]["role"]!="assistant":
            msgs.append({"role":"assistant","content":""})
        return {"messages": msgs}

    # Case C: OpenAI-style {"messages":[{"role":"system"/"user"/"assistant","content":...}, ...]}
    if isinstance(obj, dict) and "messages" in obj and isinstance(obj["messages"], list):
        msgs=[]
        for m in obj["messages"]:
            if not isinstance(m, dict): continue
            role = str(m.get("role","user")).lower()
            content = m.get("content","")
            if isinstance(content, list):
                content = " ".join([seg.get("text","") if isinstance(seg,dict) else str(seg) for seg in content])
            msgs.append({"role": role, "content": str(content)})
        if len(msgs)==0 or msgs[-1]["role"]!="assistant":
            msgs.append({"role":"assistant","content":""})
        return {"messages": msgs}

    # Case D: {"prompt","response"} / {"question","answer"} / {"input","output"} / {"text"}
    if isinstance(obj, dict):
        sys = str(obj.get("system","") or "")
        for up, ap in [("prompt","response"),("question","answer"),("input","output")]:
            if up in obj and ap in obj:
                user = str(obj.get(up,""))
                assistant = str(obj.get(ap,""))
                msgs=[]
                if sys: msgs.append({"role":"system","content":sys})
                msgs.append({"role":"user","content":user})
                msgs.append({"role":"assistant","content":assistant})
                return {"messages":msgs}
        if "text" in obj:
            text = str(obj["text"])
            msgs=[{"role":"user","content":text},{"role":"assistant","content":""}]
            if sys: msgs=[{"role":"system","content":sys}]+msgs
            return {"messages": msgs}

    u = str(obj)
    return {"messages":[{"role":"user","content":u},{"role":"assistant","content":""}]}


class SFTConversationDataset(Dataset):
    def __init__(self,
                 source: Union[str, List[Any], Iterable[Any]],
                 max_items: Optional[int] = None):
        items: List[Any] = []
        if isinstance(source, str):
            path = source
            if path.endswith(".txt"):
                with open(path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if max_items and i >= max_items: break
                        line=line.strip()
                        if not line: continue
                        obj = {"messages":[{"role":"user","content":line},{"role":"assistant","content":""}]}
                        items.append(obj)
            elif path.endswith(".jsonl"):
                with open(path, "r", encoding="utf-8") as f:
                    for i, line in enumerate(f):
                        if max_items and i >= max_items: break
                        line=line.strip()
                        if not line: continue
                        raw = json.loads(line)
                        items.append(_normalize_sample(raw))
            elif path.endswith(".json"):
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict) and "data" in raw:
                    raw = raw["data"]
                if not isinstance(raw, list):
                    raise ValueError("JSON file must be a list or a dict containing 'data'")
                for i, obj in enumerate(raw):
                    if max_items and i >= max_items: break
                    items.append(_normalize_sample(obj))
            else:
                raise ValueError(f"Unsupported file type: {path}")
        else:
            cnt=0
            for obj in source:
                if max_items and cnt>=max_items: break
                items.append(_normalize_sample(obj))
                cnt+=1

        if len(items)==0:
            raise ValueError("SFTConversationDataset: no samples")
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx:int):
        return self.items[idx]


class DataCollatorForSFT:
    def __init__(self,
                 tok,
                 max_length: int = 2048,
                 packing: bool = False,
                 add_bos: Optional[bool] = None,
                 use_chat_template: bool = True):
        self.tok = tok
        self.max_length = max_length
        self.packing = packing
        self.add_bos = add_bos
        self.use_chat_template = use_chat_template and hasattr(tok, "apply_chat_template")

        self.sys_tmpl = "<<SYS>>\n{content}\n<</SYS>>\n\n"
        self.user_tmpl = "[USER]: {content}\n"
        self.ass_tmpl = "[ASSISTANT]: {content}\n"

    def _render_messages(self, messages: List[Dict[str,str]]) -> Tuple[str, List[Tuple[int,int]]]:
        """
        返回：
          text: 拼接后字符串
          answer_spans: [(start_char, end_char), ...] assistant 段落在 text 中的字符区间
        """
        if self.use_chat_template:
            try:
                text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                answer_spans=[]
                cursor=0
                for m in messages:
                    piece=""
                    if m["role"]=="system":
                        piece = self.sys_tmpl.format(content=m["content"])
                    elif m["role"]=="user":
                        piece = self.user_tmpl.format(content=m["content"])
                    elif m["role"]=="assistant":
                        piece = self.ass_tmpl.format(content=m["content"])
                        start = text.find(m["content"], cursor)
                        if start>=0:
                            end = start + len(m["content"])
                            answer_spans.append((start, end))
                            cursor=end
                return text, answer_spans
            except Exception:
                pass

        parts=[]
        answer_spans=[]
        cursor=0
        for m in messages:
            if m["role"]=="system":
                piece = self.sys_tmpl.format(content=m["content"])
                parts.append(piece); cursor += len(piece)
            elif m["role"]=="user":
                piece = self.user_tmpl.format(content=m["content"])
                parts.append(piece); cursor += len(piece)
            elif m["role"]=="assistant":
                piece = self.ass_tmpl.format(content=m["content"])
                head = "[ASSISTANT]: "
                start = cursor + piece.find(head) + len(head)
                end   = start + len(m["content"])
                parts.append(piece); cursor += len(piece)
                answer_spans.append((start, end))
        text="".join(parts)
        return text, answer_spans

    def _tokenize_with_spans(self, text: str, answer_spans: List[Tuple[int,int]]) -> Dict[str, torch.Tensor]:
        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=self.max_length)
        input_ids = torch.tensor(enc["input_ids"], dtype=torch.long)
        attn_mask = torch.tensor(enc.get("attention_mask",[1]*len(input_ids)), dtype=torch.long)
        offsets = enc["offset_mapping"]  # list of (start_char, end_char) per token
        labels = input_ids.clone()
        labels[:] = IGNORE_INDEX
        for (a_start, a_end) in answer_spans:
            for tidx, (s,e) in enumerate(offsets):
                if s is None or e is None:
                    continue
                if not (e <= a_start or s >= a_end):
                    labels[tidx] = input_ids[tidx]
        return {"input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        tokenized = []
        for item in batch:
            messages = item.get("messages", [])
            if not isinstance(messages, list) or len(messages)==0:
                messages = [{"role":"user","content": str(item)}, {"role":"assistant","content":""}]
            text, spans = self._render_messages(messages)
            tokenized.append(self._tokenize_with_spans(text, spans))

        if not self.packing:
            maxlen = max(t["input_ids"].size(0) for t in tokenized)
            pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            ids_b, mask_b, lab_b = [], [], []
            for t in tokenized:
                L = t["input_ids"].size(0)
                pad_len = maxlen - L
                if pad_len>0:
                    ids  = torch.cat([t["input_ids"],  torch.full((pad_len,), pad_id, dtype=torch.long)], dim=0)
                    mask = torch.cat([t["attention_mask"], torch.zeros(pad_len, dtype=torch.long)], dim=0)
                    labs = torch.cat([t["labels"], torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)], dim=0)
                else:
                    ids, mask, labs = t["input_ids"], t["attention_mask"], t["labels"]
                ids_b.append(ids); mask_b.append(mask); lab_b.append(labs)
            return {
                "input_ids": torch.stack(ids_b, dim=0),
                "attention_mask": torch.stack(mask_b, dim=0),
                "labels": torch.stack(lab_b, dim=0)
            }

        ids_cat, mask_cat, labs_cat = [], [], []
        cur_ids, cur_mask, cur_labs = [], [], []
        cur_len = 0
        for t in tokenized:
            L = t["input_ids"].size(0)
            if cur_len + L > self.max_length and cur_len>0:
                ids_cat.append(torch.cat(cur_ids, dim=0))
                mask_cat.append(torch.cat(cur_mask, dim=0))
                labs_cat.append(torch.cat(cur_labs, dim=0))
                cur_ids, cur_mask, cur_labs, cur_len = [], [], [], 0
            cur_ids.append(t["input_ids"])
            cur_mask.append(t["attention_mask"])
            cur_labs.append(t["labels"])
            cur_len += L
        if cur_len>0:
            ids_cat.append(torch.cat(cur_ids, dim=0))
            mask_cat.append(torch.cat(cur_mask, dim=0))
            labs_cat.append(torch.cat(cur_labs, dim=0))

        if len(ids_cat)==0:
            t = tokenized[0]
            ids_cat=[t["input_ids"]]; mask_cat=[t["attention_mask"]]; labs_cat=[t["labels"]]
        maxlen = max(x.size(0) for x in ids_cat)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids_b, mask_b, lab_b = [], [], []
        for ids,mask,labs in zip(ids_cat, mask_cat, labs_cat):
            L = ids.size(0)
            if L<maxlen:
                ids  = torch.cat([ids,  torch.full((maxlen-L,), pad_id, dtype=torch.long)], dim=0)
                mask = torch.cat([mask, torch.zeros(maxlen-L, dtype=torch.long)], dim=0)
                labs = torch.cat([labs, torch.full((maxlen-L,), IGNORE_INDEX, dtype=torch.long)], dim=0)
            ids_b.append(ids); mask_b.append(mask); lab_b.append(labs)
        return {
            "input_ids": torch.stack(ids_b, dim=0),
            "attention_mask": torch.stack(mask_b, dim=0),
            "labels": torch.stack(lab_b, dim=0)
        }

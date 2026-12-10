"""Vocabulary of schedule tokens, the (program representation, target schedule) dataset, and batching helpers.
"""
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset


# Op tokens used by the aux next-token-type head.
OP_NAMES = {
    "Parallelize", "Tile2D", "Tile3D", "Unroll", "Skew",
    "Reverse", "Interchange", "Fuse",
}


class Vocab:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, word2id: Dict[str, int]):
        self.word2id = word2id
        self.id2word = {i: w for w, i in word2id.items()}
        self.pad_id = self.word2id[self.PAD]
        self.bos_id = self.word2id[self.BOS]
        self.eos_id = self.word2id[self.EOS]
        self.unk_id = self.word2id[self.UNK]

    @classmethod
    def build(cls, data_list: List[Tuple[Any, List[str]]], min_freq: int = 1) -> "Vocab":
        counter: Counter = Counter()
        for item in data_list:
            counter.update(item[1])
        words = sorted(w for w, c in counter.items() if c >= min_freq)
        word2id = {cls.PAD: 0, cls.BOS: 1, cls.EOS: 2, cls.UNK: 3}
        for w in words:
            if w not in word2id:
                word2id[w] = len(word2id)
        return cls(word2id)

    def encode(self, words: List[str]) -> List[int]:
        return [self.word2id.get(w, self.unk_id) for w in words]

    def decode(self, ids: List[int], stop_at_eos: bool = True) -> List[str]:
        out = []
        for i in ids:
            w = self.id2word.get(int(i), self.UNK)
            if stop_at_eos and w == self.EOS:
                break
            if w not in (self.BOS, self.PAD):
                out.append(w)
        return out

    def __len__(self):
        return len(self.word2id)

    def token_types(self) -> List[int]:
        """Per-vocab type code, used as labels for the dense aux head.

        Codes: 0=special, 1=comp, 2=op, 3=L, 4=int.
        """
        out = [0] * len(self.word2id)
        for w, i in self.word2id.items():
            if w in (self.PAD, self.BOS, self.EOS, self.UNK):
                out[i] = 0
            elif re.fullmatch(r"comp\d+", w):
                out[i] = 1
            elif w in OP_NAMES:
                out[i] = 2
            elif re.fullmatch(r"L-?\d+", w):
                out[i] = 3
            elif re.fullmatch(r"-?\d+", w):
                out[i] = 4
            else:
                out[i] = 0
        return out


class VectorTextDataset(Dataset):
    """Yields (src_vecs, tgt_ids_with_bos_eos, program_name)."""

    def __init__(self, examples, vocab: Vocab):
        self.examples = examples
        self.vocab = vocab

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        vectors_list, target_words_list, program_name = self.examples[idx]
        src_vecs = torch.as_tensor(vectors_list, dtype=torch.float32)
        ids = [self.vocab.bos_id] + self.vocab.encode(target_words_list) + [self.vocab.eos_id]
        return src_vecs, torch.tensor(ids, dtype=torch.long), program_name


def collate_fn(batch, pad_id: int):
    src_list, tgt_list, program_names = zip(*batch)
    B = len(src_list)
    Din = src_list[0].shape[-1]
    Smax = max(s.shape[0] for s in src_list)
    Tmax = max(t.shape[0] for t in tgt_list)

    src = torch.zeros((B, Smax, Din), dtype=torch.float32)
    src_key_padding_mask = torch.ones((B, Smax), dtype=torch.bool)
    for i, s in enumerate(src_list):
        L = s.shape[0]
        src[i, :L] = s
        src_key_padding_mask[i, :L] = False

    tgt_inp = torch.full((B, Tmax - 1), pad_id, dtype=torch.long)
    tgt_out = torch.full((B, Tmax - 1), pad_id, dtype=torch.long)
    tgt_key_padding_mask = torch.ones((B, Tmax - 1), dtype=torch.bool)
    for i, t in enumerate(tgt_list):
        L = t.shape[0] - 1
        tgt_inp[i, :L] = t[:-1]
        tgt_out[i, :L] = t[1:]
        tgt_key_padding_mask[i, :L] = False

    return src, src_key_padding_mask, tgt_inp, tgt_out, tgt_key_padding_mask, list(program_names)


def build_schedule_tokens_by_program(
    top_schedules_by_program: dict,
    lm_schedule_string_to_semantic_split,
    *,
    max_schedules_per_program: int = 1,
) -> Dict[str, List[List[str]]]:
    """{program: [token_list, ...]} for the first `max_schedules_per_program` targets.

    Each entry is `[schedule_str, ...]`; only the schedule string is used.
    """
    out: Dict[str, List[List[str]]] = {}
    for program_name, entries in top_schedules_by_program.items():
        tokens_list = []
        for i, entry in enumerate(entries):
            if i >= max_schedules_per_program:
                break
            tokens_list.append(lm_schedule_string_to_semantic_split(entry[0]))
        if tokens_list:
            out[program_name] = tokens_list
    return out


def build_examples(program_vectors_list, program_names_list, schedule_tokens_by_program):
    examples = []
    for vecs, name in zip(program_vectors_list, program_names_list):
        for tgt in schedule_tokens_by_program.get(name, []):
            examples.append((vecs, tgt, name))
    return examples

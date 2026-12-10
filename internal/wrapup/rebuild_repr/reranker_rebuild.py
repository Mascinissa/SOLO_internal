"""Rebuilt scorer of the B2 reranker (RERANKER_REPORT.md §6 + §10; checkpoint rerank_stageB2_s0/last_model.pt).

backbone = the generator architecture (no aux head); a candidate y is fed teacher-forced as [<bos>, y, <eos>], the
decoder output (after its final norm) is mean-pooled over the non-pad positions, and two MLP heads (Linear-GELU-Linear)
give z_legal and s. Selection: argmax over the stage-1 model's beam-25 of s + lambda * z_legal.
    python reranker_rebuild.py validate          # synthetic set: original beam-25 candidates -> compare with rerank_eval_b2_lam*
    python reranker_rebuild.py polybench PKL TS OUT_DIR   # beam-25 decode (CPU) on the given inputs + rerank (lambda 0)
"""
import json, math, os, pickle, sys
import torch, torch.nn as nn
sys.path.insert(0, "/workspace/solo_repo")
from solo.model import Vector2TextTransformer, generate_square_subsequent_mask
from solo.data import Vocab
from solo.schedules import lm_schedule_string_to_semantic_split

A = "/workspace/verbose-enigma/Arch1-SemTokens"; RR = f"{A}/old_experiments_copied/reranker_experiments"
SFT = f"{A}/experiments/sft_baseline_repro_20260803_224608"
REPR = "/workspace/verbose-enigma/autoEncoders/program_autoencoder/experiments/baseline_pretrain_1.5m_20260418_111226"
torch.set_grad_enabled(False)
vocab = Vocab(json.load(open(f"{A}/sft_baseline/vocab.json")))
M = dict(d_model=112, nhead=4, num_encoder_layers=5, num_decoder_layers=5, dim_feedforward=448, dropout=0.15,
         emb_dropout=0.1, src_mlp_hidden=160, aux_tgt_type_classes=0, max_pos_len=512)


class Reranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Vector2TextTransformer(input_dim=88, vocab_size=len(vocab), **M)
        mlp = lambda: nn.Sequential(nn.Linear(112, 112), nn.GELU(), nn.Linear(112, 1))
        self.legal_head, self.rt_head = mlp(), mlp()

    def score(self, vecs, scheds):
        b = self.backbone
        src = torch.tensor([vecs] * len(scheds), dtype=torch.float32)
        src_pad = torch.zeros(src.shape[:2], dtype=torch.bool)
        memory, mem_pad = b._encode(src, src_pad)
        seqs = [[vocab.bos_id] + [vocab.word2id.get(t, vocab.unk_id) for t in lm_schedule_string_to_semantic_split(s)] + [vocab.eos_id]
                for s in scheds]
        T = max(map(len, seqs))
        tgt = torch.full((len(seqs), T), vocab.pad_id, dtype=torch.long)
        for i, q in enumerate(seqs): tgt[i, :len(q)] = torch.tensor(q)
        tpad = tgt.eq(vocab.pad_id)
        x = b.emb_dropout(b.tgt_pos(b.tgt_tok_emb(tgt) * math.sqrt(b.d_model)))
        h = b.decoder(x, memory, tgt_mask=generate_square_subsequent_mask(T, x.device), tgt_is_causal=True,
                      tgt_key_padding_mask=tpad, memory_key_padding_mask=mem_pad)
        keep = (~tpad).float().unsqueeze(-1)
        hbar = (h * keep).sum(1) / keep.sum(1)
        return self.legal_head(hbar).squeeze(-1), self.rt_head(hbar).squeeze(-1)


def load_reranker():
    r = Reranker(); sd = torch.load(f"{RR}/rerank_stageB2_s0/last_model.pt", map_location="cpu")["model_state"]
    missing, unexpected = r.load_state_dict(sd, strict=True), None
    return r.eval()


def pick(r, vecs, cands, lam):
    cands = list(dict.fromkeys(cands))
    zl, s = r.score(vecs, cands)
    return cands[int(torch.argmax(s + lam * zl))]


if __name__ == "__main__":
    r = load_reranker()
    if sys.argv[1] == "validate":
        reprs = pickle.load(open(f"{REPR}/progRepr_perfSet2k_1136919-1139519_2k.pkl", "rb"))
        beams = json.load(open(f"{SFT}/eval_predictions_perfSet2k_BS25.json"))
        progs = sorted(beams)[: int(sys.argv[2]) if len(sys.argv) > 2 else None]
        for lam, ref in ((0.0, "rerank_eval_b2_lam0"), (0.3, "rerank_eval_b2_lam03")):
            orig = json.load(open(f"{RR}/{ref}/eval_predictions_perfSet2k_BS1.json"))
            same = sum(pick(r, reprs[p], beams[p]["top_predictions"], lam) == orig[p]["top_predictions"][0] for p in progs)
            print(f"lambda {lam}: rebuilt picks equal the original reranker's on {same}/{len(progs)} programs", flush=True)

# ======================================================================================================
# MODELS AND THE TRAINER (torch). Chess transition transformer, environmental LSTM, reaction seq2seq.
# One resumable trainer for all: AdamW, warm-up + cosine, bf16 autocast on GPU, gradient clipping,
# atomic checkpoints every few minutes (mirrored to the bucket), resume from the last checkpoint.
# ======================================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


class ChessWM(nn.Module):
    """Input: 82 state tokens + 3 action tokens (from|drop, to, promotion|drop piece). Output: the 82 tokens of
    the next state. Exact law (python-chess) gives the target; the model sees only logged transitions."""

    def __init__(self, d=256, L=6, heads=8, ff=4):
        super().__init__()
        self.tok = nn.Embedding(N_STATE * STATE_VOCAB, d)
        self.a_from = nn.Embedding(65, d)
        self.a_to = nn.Embedding(64, d)
        self.a_pt = nn.Embedding(7, d)
        self.pos = nn.Parameter(torch.zeros(1, N_STATE + 3, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, STATE_VOCAB)
        self.register_buffer("offs", torch.arange(N_STATE).view(1, -1) * STATE_VOCAB, persistent=False)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, S, A):
        x = self.tok(S.long() + self.offs)
        a = torch.stack([self.a_from(A[:, 0].long()), self.a_to(A[:, 1].long()), self.a_pt(A[:, 2].long())], 1)
        h = self.enc(torch.cat([x, a], 1) + self.pos)
        return self.head(self.norm(h[:, :N_STATE]))


class TSModel(nn.Module):
    """Entity-aware LSTM in the style of rainfall-runoff benchmarks: dynamic inputs + static attributes."""

    def __init__(self, n_in, hidden, n_out, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h[:, -1]))


class Seq2Seq(nn.Module):
    def __init__(self, vocab, d=256, L=4, heads=8, ff=4, max_len=320):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.tf = nn.Transformer(d, heads, L, L, ff * d, dropout=0.1, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, vocab)
        self.d = d

    def _e(self, x):
        p = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        return self.emb(x) * math.sqrt(self.d) + self.pos(p)

    def encode(self, src):
        return self.tf.encoder(self._e(src), src_key_padding_mask=src.eq(0))

    def decode(self, mem, src, tgt_in):
        T = tgt_in.shape[1]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=src.device), 1)
        h = self.tf.decoder(self._e(tgt_in), mem, tgt_mask=causal, tgt_key_padding_mask=tgt_in.eq(0),
                            memory_key_padding_mask=src.eq(0))
        return self.out(h)

    def forward(self, src, tgt_in):
        return self.decode(self.encode(src), src, tgt_in)


def train_loop(model, batch_fn, loss_fn, steps, lr, ckpt_path, store=None, ckpt_rel=None, ckpt_every_min=10,
               warmup_frac=0.05, wd=0.01, log_every=500, deadline=None, tag="", gen=None):
    """Resumable training. batch_fn(step) -> batch; loss_fn(model, batch) -> scalar loss.
    Returns dict(loss_curve, steps_done, steps_per_s, finished)."""
    d = dev()
    model.to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = max(1, int(warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))
    start, curve = 0, []
    if ckpt_path and store is not None and ckpt_rel:
        store.get(ckpt_rel)
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=d, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, curve = st["step"], st["curve"]
        torch.set_rng_state(st["rng_cpu"])
        # exact resume: the batch sampler and the GPU random state continue where they stopped
        if st.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        if gen is not None:
            if st.get("gen") is not None:
                gen.set_state(st["gen"])
            else:  # checkpoint from an older notebook version: move to a fresh, step-specific stream
                gen.manual_seed(gen.initial_seed() + start)
        log(f"  {tag}: resumed at step {start:,}/{steps:,}")
    use_amp = d.type == "cuda"
    model.train()
    t0, t_ck, s0 = time.time(), time.time(), start
    acc, nacc = 0.0, 0
    finished = True
    t_w, s_w = None, None  # time after 10 warm-up steps (kernel selection, allocator growth)
    step = start

    def _save(step):
        if not ckpt_path:
            return
        st = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, curve=curve,
                  rng_cpu=torch.get_rng_state(),
                  rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  gen=gen.get_state() if gen is not None else None)
        tmp = ckpt_path + ".tmp"
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(st, tmp)
        os.replace(tmp, ckpt_path)
        if store is not None and ckpt_rel:
            store.put(ckpt_rel)

    for step in range(start, steps):
        batch = batch_fn(step)
        with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = loss_fn(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{tag}: loss became {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc += float(loss.detach())
        nacc += 1
        if step == s0 + 10:
            t_w, s_w = time.time(), step + 1
        if (step + 1) % log_every == 0 or step + 1 == steps:
            curve.append((step + 1, acc / nacc))
            log(f"  {tag}: step {step + 1:,}/{steps:,} loss {acc / nacc:.4f} "
                f"({(step + 1 - s0) / max(time.time() - t0, 1e-9):.1f} steps/s)")
            acc, nacc = 0.0, 0
        if time.time() - t_ck > ckpt_every_min * 60:
            _save(step + 1)
            t_ck = time.time()
        if deadline is not None and time.time() > deadline:
            _save(step + 1)
            finished = False
            log(f"  {tag}: session deadline reached at step {step + 1:,}; checkpoint saved, the next session resumes")
            break
    t_end = time.time()
    sps = (max(step + 1 - s0, 1)) / max(t_end - t0, 1e-9) if steps > start else float("nan")
    sps_w = (step + 1 - s_w) / max(t_end - t_w, 1e-9) if (t_w is not None and step + 1 > s_w) else sps
    if finished and ckpt_path:
        _save(steps)
    return dict(loss_curve=curve, steps_done=steps if finished else step + 1, steps_per_s=sps, steps_per_s_warm=sps_w,
                finished=finished, n_params=n_params(model), seconds=t_end - t0, steps=steps)


def gpu_free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9

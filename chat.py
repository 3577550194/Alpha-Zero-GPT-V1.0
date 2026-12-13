"""对话/续写测试脚本 —— 用训练出的断点做人工或自动对话测试。

用法示例：
    python chat.py                                   # 自动找最新的 runs/*/checkpoints/latest.pt，进入交互
    python chat.py --ckpt runs/demo/checkpoints/latest.pt
    python chat.py --prompt "你好，介绍一下你自己" --max-new 64     # 单轮，不进入交互
    python chat.py --selftest                        # 无人值守自检（两轮对话，短输出）
    python chat.py --list                            # 列出可用断点
    python chat.py --template "问：{q}\\n答：" --stop "\\n问："  # 自定义对话格式与停止串

交互命令：/help /reset /temp x /topk n /topp x /rep x /len n /history /undo /quit
"""
import argparse
import glob
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from tokenizers import Tokenizer  # noqa: E402

from model import GPT, GPTConfig  # noqa: E402

DEFAULT_TEMPLATE = "用户：{q}\n助手："
DEFAULT_STOPS = ["\n用户：", "\n\n用户：", "\n助手："]


# --------------------------------------------------------------------------- #
# 加载
# --------------------------------------------------------------------------- #
def find_checkpoints(out_dir="runs"):
    pats = [os.path.join(ROOT, out_dir, "*", "checkpoints", "*.pt"),
            os.path.join(ROOT, out_dir, "*", "saves", "*.pt")]
    files = []
    for p in pats:
        files += glob.glob(p)
    return sorted(files, key=os.path.getmtime, reverse=True)


def load_model(ckpt, device="cuda", dtype=torch.float32):
    info = {"ckpt": None, "step": None, "tokens": None}
    if ckpt and ckpt.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(ckpt)
        sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
        gcfg = GPTConfig.from_hf_json(os.path.join(ROOT, "config.json"))
        model = GPT(gcfg)
        model.load_state_dict(sd, strict=False)
        info.update(ckpt=ckpt, step=8200)
    elif ckpt:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        gcfg = GPTConfig(**ck["gpt_config"])
        model = GPT(gcfg)
        model.load_state_dict(ck["model"])
        info.update(ckpt=ckpt, step=ck.get("step"), tokens=ck.get("tokens_seen"))
    else:
        gcfg = GPTConfig.from_hf_json(os.path.join(ROOT, "config.json"))
        model = GPT(gcfg)
        init = os.path.join(ROOT, "model_init_fp16.safetensors")
        emb = os.path.join(ROOT, "embed_tokens_fp16.safetensors")
        if os.path.exists(init):
            from safetensors.torch import load_file
            sd = load_file(init)
            sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            info["ckpt"] = init
        elif os.path.exists(emb):
            model.load_embedding(emb)
            info["ckpt"] = emb
    model = model.to(device).to(dtype).eval()
    return model, info


# --------------------------------------------------------------------------- #
# 采样与流式生成
# --------------------------------------------------------------------------- #
def _apply_top_p(logits, p):
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum - probs > p
    sorted_logits[remove] = -float("inf")
    out = torch.full_like(logits, -float("inf"))
    out[sorted_idx] = sorted_logits
    return out


@torch.no_grad()
def generate(model, tok, prompt_ids, args, on_delta=None, should_stop=None):
    device = model.wte.weight.device
    ids = list(prompt_ids)
    prompt_text = tok.decode(ids)
    prev_text = prompt_text
    out_tokens = 0
    t0 = time.time()
    max_ctx = model.cfg.seq_len
    for _ in range(args.max_new):
        if should_stop is not None and should_stop():
            break
        ctx = torch.tensor([ids[-max_ctx:]], dtype=torch.long, device=device)
        logits, _ = model(ctx)
        logits = logits[0, -1].float()

        if args.rep != 1.0 and out_tokens > 0:
            recent = list(set(ids[-args.rep_window:]))
            sel = torch.tensor(recent, device=logits.device)
            logits[sel] = torch.where(logits[sel] > 0, logits[sel] / args.rep, logits[sel] * args.rep)

        if args.temp > 0:
            logits = logits / args.temp
        if args.top_k and args.top_k > 0:
            kth = torch.topk(logits, min(args.top_k, logits.numel())).values[-1]
            logits[logits < kth] = -float("inf")
        logits = _apply_top_p(logits, args.top_p)
        probs = F.softmax(logits, dim=-1)
        nxt = int(torch.multinomial(probs, 1).item())

        ids.append(nxt)
        out_tokens += 1
        text = tok.decode(ids)
        delta = text[len(prev_text):]
        prev_text = text
        if delta and on_delta:
            on_delta(delta)

        if nxt == args.eos_id:
            break
        gen_part = text[len(prompt_text):]
        if any(s in gen_part for s in args.stops):
            break
    dt = time.time() - t0
    reply = tok.decode(ids)[len(prompt_text):]
    for s in args.stops:                 # 把停止串本身从回复里切掉
        cut = reply.find(s)
        if cut >= 0:
            reply = reply[:cut]
    reply = reply.strip()
    out_tokens = max(1, out_tokens)
    speed = out_tokens / max(dt, 1e-6)
    return reply, out_tokens, speed


# --------------------------------------------------------------------------- #
# 交互
# --------------------------------------------------------------------------- #
class Chat:
    def __init__(self, model, tok, args):
        self.model, self.tok, self.args = model, tok, args
        self.history = []          # [(role, text)]
        self.stats = {"turns": 0, "tokens": 0, "seconds": 0.0}

    def reset(self):
        self.history.clear()

    def build_prompt(self, question):
        parts = []
        for role, text in self.history:
            parts.append(role + "：" + text)
        parts.append(self.args.template.format(q=question))
        prompt = "\n".join(parts)
        if self.args.system:
            prompt = self.args.system + "\n" + prompt
        # 上下文超长时从最老的轮次开始丢
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        max_ctx = self.model.cfg.seq_len - self.args.max_new - 8
        while len(ids) > max_ctx and self.history:
            self.history.pop(0)
            parts = [r + "：" + t for r, t in self.history]
            parts.append(self.args.template.format(q=question))
            prompt = "\n".join(parts)
            if self.args.system:
                prompt = self.args.system + "\n" + prompt
            ids = self.tok.encode(prompt, add_special_tokens=False).ids
        self.args._prompt_ids = ids
        return prompt

    def ask(self, question, show_prompt=False):
        prompt = self.build_prompt(question)
        if show_prompt:
            print(prompt, end="", flush=True)
        reply, n, speed = generate(self.model, self.tok, self.args._prompt_ids, self.args,
                                   on_delta=lambda d: print(d, end="", flush=True))
        print()
        self.history.append(("用户", question))
        self.history.append(("助手", reply.strip()))
        self.stats["turns"] += 1
        self.stats["tokens"] += n
        self.stats["seconds"] += n / max(speed, 1e-6)
        if self.args.log:
            os.makedirs(os.path.dirname(self.args.log) or ".", exist_ok=True)
            with open(self.args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt,
                    "reply": reply, "tokens": n, "tok_per_s": round(speed, 1),
                    "params": {"temp": self.args.temp, "top_k": self.args.top_k,
                               "top_p": self.args.top_p, "rep": self.args.rep},
                }, ensure_ascii=False) + "\n")
        return reply

    def repl(self):
        print("=" * 64)
        print(f"模型 {self.model.num_params():,} 参数 | 上下文 {self.model.cfg.seq_len} | 设备 "
              f"{self.model.wte.weight.device} | 断点 {self.args.ckpt or '初始化权重'}")
        print(f"temp={self.args.temp} top_k={self.args.top_k} top_p={self.args.top_p} "
              f"rep={self.args.rep} max_new={self.args.max_new}")
        print("输入问题开始对话；/help 查看命令，/quit 退出")
        print("=" * 64)
        while True:
            try:
                q = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.startswith("/"):
                if self.command(q):
                    break
                continue
            self.ask(q)

    def command(self, line):
        cmd, *rest = line.split()
        arg = rest[0] if rest else ""
        if cmd in ("/quit", "/exit", "/q"):
            return True
        if cmd == "/help":
            print("  /reset  /temp x  /topk n  /topp x  /rep x  /len n  /history  /undo  /quit")
        elif cmd == "/reset":
            self.reset(); print("  [已清空对话历史]")
        elif cmd == "/history":
            for r, t in self.history:
                print(f"  {r}：{t[:80]}")
            if not self.history:
                print("  [空]")
        elif cmd == "/undo":
            if len(self.history) >= 2:
                self.history.pop(); self.history.pop(); print("  [已撤销上一轮]")
            else:
                print("  [没有可撤销的轮次]")
        elif cmd in ("/temp", "/topk", "/topp", "/rep", "/len"):
            key = {"/temp": "temp", "/topk": "top_k", "/topp": "top_p",
                   "/rep": "rep", "/len": "max_new"}[cmd]
            try:
                val = float(arg) if key in ("temp", "top_p", "rep") else int(arg)
            except ValueError:
                print(f"  用法：{cmd} 数值")
                return False
            setattr(self.args, key, val)
            print(f"  {key} = {val}")
        else:
            print(f"  未知命令 {cmd}，输入 /help")
        return False


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="AlphaGPT 对话测试")
    ap.add_argument("--ckpt", default=None, help="断点路径；默认自动找最新 latest.pt，找不到用初始化权重")
    ap.add_argument("--no-auto-ckpt", action="store_true", help="只用初始化权重")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep", type=float, default=1.1)
    ap.add_argument("--rep-window", type=int, default=128)
    ap.add_argument("--eos-id", type=int, default=2)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    ap.add_argument("--stop", action="append", default=None, help="停止串，可多次传")
    ap.add_argument("--system", default="", help="系统提示前缀")
    ap.add_argument("--prompt", default=None, help="单轮提问，生成完即退出")
    ap.add_argument("--show-prompt", action="store_true", help="把拼好的 prompt 也打印出来")
    ap.add_argument("--log", default=None, help="对话记录 jsonl 路径")
    ap.add_argument("--selftest", action="store_true", help="自动跑两轮并退出")
    ap.add_argument("--list", action="store_true", help="列出断点")
    args = ap.parse_args()
    args.stops = args.stop or DEFAULT_STOPS
    if args.temp <= 0:
        args.temp = 1e-5

    ckpts = find_checkpoints()
    if args.list:
        if not ckpts:
            print("没有找到断点（runs/*/checkpoints/）。")
        for p in ckpts:
            print(f"  {os.path.relpath(p, ROOT)}  ({os.path.getsize(p)/2**20:.0f} MiB)")
        return

    ckpt = args.ckpt
    if ckpt is None and not args.no_auto_ckpt:
        ckpt = ckpts[0] if ckpts else None
        if ckpt:
            print(f"[ckpt] 自动使用最新断点 {os.path.relpath(ckpt, ROOT)}")

    tok = Tokenizer.from_file(args.tokenizer)
    model, info = load_model(ckpt, args.device)
    print(f"[model] {model.num_params():,} params | step {info['step']} | "
          f"tokens {info['tokens']} | device {args.device}")
    if info["ckpt"] and "latest.pt" not in info["ckpt"] and "saves" not in info["ckpt"]:
        print("[warn] 未使用训练断点（用的是初始化权重），输出会是乱码——这只是流程自检")

    chat = Chat(model, tok, args)
    if args.selftest:
        for q in ("你好，请介绍一下你自己。", "今天天气怎么样？"):
            print(f"\n用户：{q}\n助手：", end="")
            chat.ask(q)
        print(f"\n[SELFTEST OK] turns={chat.stats['turns']} tokens={chat.stats['tokens']}")
        return
    if args.prompt:
        chat.ask(args.prompt, show_prompt=args.show_prompt)
        return
    chat.repl()


if __name__ == "__main__":
    main()

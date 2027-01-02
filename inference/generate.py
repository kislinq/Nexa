"""Generate text with a trained Nivalis Base checkpoint."""
import argparse
import hashlib
from pathlib import Path
import torch
from core.nexa import Nexa, NexaConfig
from tokenizer.byte_bpe import ByteBPE, SPECIAL


@torch.inference_mode()
def generate(model, tok, prompt, count, temperature, top_k, device):
    ids = tok.encode(prompt)
    if not ids:
        raise ValueError("Prompt must not be empty")
    ids = ids[-model.config.context:]
    if len(ids)+count > model.config.context:
        count = model.config.context-len(ids)
    if count <= 0:
        raise ValueError("Prompt fills context; use a shorter prompt")
    x = torch.tensor([ids],dtype=torch.long,device=device)
    logits,_,cache = model(x,use_cache=True)
    output = []
    for i in range(count):
        scores = logits[0,-1].float()
        for role, token in SPECIAL.items():
            if role != "eos":
                scores[token] = -torch.inf
        if temperature == 0:
            token = int(scores.argmax())
        else:
            scores = scores/temperature
            if top_k:
                values,indices = torch.topk(scores,min(top_k,scores.numel()))
                token = int(indices[torch.multinomial(values.softmax(-1),1)].item())
            else:
                token = int(torch.multinomial(scores.softmax(-1),1).item())
        if token == SPECIAL["eos"]:
            break
        output.append(token)
        if i+1 < count:
            logits,_,cache = model(torch.tensor([[token]],device=device),cache=cache,use_cache=True)
    return tok.decode(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=Path("checkpoints/nexa1/best.pt"))
    p.add_argument("--tokenizer",type=Path,default=Path("checkpoints/nexa1/tokenizer.json"))
    p.add_argument("--prompt",required=True)
    p.add_argument("--tokens",type=int,default=100)
    p.add_argument("--temperature",type=float,default=0.8)
    p.add_argument("--top-k",type=int,default=40)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--device",default="cpu")
    a = p.parse_args()
    if min(a.tokens,a.threads)<1 or a.temperature<0 or a.top_k<0:
        p.error("Invalid generation settings")
    torch.set_num_threads(a.threads)
    state = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if state.get("format") != "nexa-base-v1":
        p.error("Incompatible checkpoint")
    if hashlib.sha256(a.tokenizer.read_bytes()).hexdigest() != state["metadata"]["tokenizer_hash"]:
        p.error("Tokenizer does not match checkpoint")
    tok = ByteBPE.load(a.tokenizer)
    config = NexaConfig(**state["metadata"]["config"])
    model = Nexa(config).to(a.device).eval()
    model.load_state_dict(state["model"])
    print(a.prompt+generate(model,tok,a.prompt,a.tokens,a.temperature,a.top_k,a.device))

if __name__ == "__main__":
    main()

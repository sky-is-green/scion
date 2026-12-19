"""INT8-g64 (merged) on early+mid layers vs base, 512 tok, 2 prompts."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
WORK = Path(os.environ.get("SCION_WORK", "work")); BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB)); sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))
from diag_freerun import build_model, gen_cached
from diag_loop_cause import make_config, rep_stats
from eval_ptq_sim import SimExperts
from qwen4exp_proxy import patch_indexer
from transformers import AutoTokenizer
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
EARLY=[0,1,2,3,4,5]; MID=[12,13,14,15]
@torch.no_grad()
def main():
    dev=torch.device("cuda"); patch_indexer()
    tok=AutoTokenizer.from_pretrained(str(BF16),trust_remote_code=True)
    panel=[json.loads(l) for l in open(WORK/"scion/qwen 4/eval/qwen4-hard-v1/reasoning.jsonl")]
    prompts={"arith80":"What is 80 divided by 16?","math955":panel[80]["prompt"],"math1003":panel[76]["prompt"]}
    for name,layers in [("int8_first4",[0,1,2,3]),("int8_first2",[0,1])]:
        model=build_model(str(PACKED),True,dev,make_config()); model.requires_grad_(False)
        for li in layers:
            d=torch.load(PACKED/f"layer{li:02d}.pack.pt",map_location="cpu")
            model.layers[li].mlp.experts=SimExperts(d,make_config(),dev,quantizer="int8")
            del d
        torch.cuda.empty_cache(); model.eval()
        for pk,prompt in prompts.items():
            text=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
            pids=torch.tensor([tok(text,add_special_tokens=False).input_ids],device=dev)
            g=gen_cached(model,tok,pids,512,dev)
            u,tv,r8=rep_stats(g["text"])
            print(f"{name:12s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} uniq={u:.2f} top_x{tv} rep8={r8:.2f} tail={g['text'][-120:]!r}",flush=True)
        del model; torch.cuda.empty_cache()
    print("DONE")
if __name__=="__main__": main()

"""Step 6 strict judge and isolated greedy generation."""
from __future__ import annotations
import json
from copy import deepcopy
from pathlib import Path
import torch
from app.triage import MODEL_ID, _get_backend
from app.judge_schema import DIMENSIONS, JudgeOutputError, parse_judge_output, judge_format_warnings, parser_self_test
ROOT=Path(__file__).resolve().parents[1]
RUBRIC_PATH=ROOT/"prompts"/"judge_rubric.txt"
JUDGE_MAX_NEW_TOKENS=256
class JudgeGenerationError(RuntimeError):
    def __init__(self,message,generation_attempted,raw_output=None):
        super().__init__(message)
        self.generation_attempted=generation_attempted
        self.raw_output=raw_output
def isolated_greedy_generation_config(model):
    config=deepcopy(model.generation_config)
    config.do_sample=False
    config.num_beams=1
    config.num_return_sequences=1
    config.max_new_tokens=JUDGE_MAX_NEW_TOKENS
    # Neutral values silence inactive sampling controls without enabling sampling.
    config.temperature=1.0
    config.top_p=1.0
    config.top_k=50
    config.validate()
    if config.do_sample is not False or config.num_beams!=1 or config.num_return_sequences!=1 or config.max_new_tokens!=JUDGE_MAX_NEW_TOKENS:
        raise JudgeGenerationError("Effective Step 6 generation configuration is not greedy",False)
    return config
def generate_judge_response(prompt):
    try:
        tokenizer,model=_get_backend()
        if model.training:
            raise JudgeGenerationError("Cached Qwen model is not in eval mode",False)
        config=isolated_greedy_generation_config(model)
        inputs=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
        inputs={k:v.to("cpu") if hasattr(v,"to") else v for k,v in inputs.items()}
    except JudgeGenerationError:
        raise
    except Exception as e:
        raise JudgeGenerationError(f"Generation setup failed: {type(e).__name__}: {e}",False) from e
    try:
        with torch.inference_mode():
            generated=model.generate(**inputs,generation_config=config,eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.eos_token_id)
    except Exception as e:
        raise JudgeGenerationError(f"Model generation failed: {type(e).__name__}: {e}",True) from e
    n=inputs["input_ids"].shape[-1]
    raw=tokenizer.decode(generated[0,n:],skip_special_tokens=True).strip()
    if not raw: raise JudgeGenerationError("Model returned an empty response",True,raw)
    return raw,{"do_sample":config.do_sample,"num_beams":config.num_beams,"num_return_sequences":config.num_return_sequences,"max_new_tokens":config.max_new_tokens,"temperature":config.temperature,"top_p":config.top_p,"top_k":config.top_k}
def judge_record(record):
    raw,generation=generate_judge_response(build_judge_prompt(record))
    scores=parse_judge_output(raw)
    return {"raw_output":raw,"scores":scores,"format_warnings":judge_format_warnings(scores),"model_id":MODEL_ID,"generation_config":generation}

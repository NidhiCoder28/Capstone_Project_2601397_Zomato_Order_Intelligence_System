"""Similarity guardrail and grounded Qwen answers for Part D Steps 4–6."""
from __future__ import annotations
import gc, hashlib, json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence
import numpy as np
from app.embeddings import EMBEDDING_MODEL_ID, PERSIST_DIRECTORY, load_embedding_model, load_policy_corpus, open_verified_policy_collection
from app.retrieval import build_bm25_index, bm25_retrieve, dense_retrieve_batch, encode_question_batch, load_cross_encoder, reciprocal_rank_fusion, rerank_cross_encoder
from app.triage import generate_response
ROOT=Path(__file__).resolve().parents[1]
CONFIG_PATH=ROOT/"models"/"partD_similarity_threshold.json"
PROMPT_PATH=ROOT/"prompts"/"rag_answer.txt"
REFUSAL="I don't have information about that. Please contact support."
GENERATION_MAX_NEW_TOKENS=128
@lru_cache(maxsize=1)
def _resources():
    corpus=load_policy_corpus(); collection,_=open_verified_policy_collection(corpus,PERSIST_DIRECTORY)
    return corpus,collection,load_embedding_model(),build_bm25_index(corpus)
def _config():
    if not CONFIG_PATH.is_file(): raise FileNotFoundError(f"Run scripts/partD_grounded_answers_step4.py first: {CONFIG_PATH}")
    config=json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig")); threshold=float(config["selected_threshold"])
    if not 0<=threshold<=1: raise AssertionError("Stored threshold outside [0,1]")
    if config.get("embedding_model")!=EMBEDDING_MODEL_ID: raise AssertionError("Threshold uses different embedding model")
    digest=hashlib.sha256((ROOT/"data"/"help_center.json").read_bytes()).hexdigest()
    if config.get("corpus_sha256")!=digest: raise AssertionError("Threshold configuration belongs to another policy corpus")
    return config
def similarity_allows_answer(score:float, threshold:float)->bool:
    """Shared production decision: raw cosine score at threshold is allowed."""
    score=float(score); threshold=float(threshold)
    if not np.isfinite(score) or not np.isfinite(threshold): raise ValueError("Similarity and threshold must be finite")
    if not 0.0<=threshold<=1.0: raise ValueError("Threshold must be in [0, 1]")
    if not -1e-6<=score<=1.0+1e-6: raise ValueError("Cosine similarity is outside its valid range")
    return score>=threshold
def apply_similarity_guardrail(question:str, score:float, threshold:float, on_allowed:Callable[[],dict[str,Any]], retrieved_ids:Sequence[str]=())->dict[str,Any]:
    """Use the same branch for production and mocked boundary tests."""
    score=float(score); threshold=float(threshold)
    if not similarity_allows_answer(score,threshold):
        return {"question":question,"top_dense_similarity":score,"threshold":threshold,"threshold_outcome":"refused",
                "retrieved_document_ids":list(retrieved_ids),"answer":REFUSAL,"generation_invoked":False,"reranking_invoked":False}
    result=on_allowed()
    if not isinstance(result,dict): raise TypeError("Allowed answer action must return a result dictionary")
    result.update({"question":question,"top_dense_similarity":score,"threshold":threshold,"threshold_outcome":"allowed"})
    return result
def _render_prompt(context:list[dict[str,Any]], question:str)->str:
    template=PROMPT_PATH.read_text(encoding="utf-8-sig")
    if template.count("{{context}}")!=1 or template.count("{{question}}")!=1: raise AssertionError("Invalid RAG placeholders")
    prompt=template.replace("{{context}}","\n\n".join(row["document"] for row in context)).replace("{{question}}",question)
    if "{{context}}" in prompt or "{{question}}" in prompt: raise AssertionError("Unresolved prompt placeholder")
    return prompt
def _rank_context(question:str,dense:list[dict[str,Any]],corpus:list[dict[str,str]],bm25:Any)->list[dict[str,Any]]:
    sparse=bm25_retrieve(question,bm25,corpus,top_k=10)
    hybrid=reciprocal_rank_fusion(dense,sparse,k=60,top_k=10)
    selected=rerank_cross_encoder(question,hybrid)[:3]
    if not selected: raise AssertionError("Approved cross-encoder strategy returned no context")
    return selected
def prepare_from_dense(question:str,dense:list[dict[str,Any]],corpus:list[dict[str,str]],bm25:Any,threshold:float)->dict[str,Any]:
    """Prepare (but do not generate) a result from already saved dense candidates."""
    if not dense: raise ValueError("Dense candidates are required")
    score=float(dense[0]["similarity"])
    def allowed():
        selected=_rank_context(question,dense,corpus,bm25)
        prompt=_render_prompt(selected,question)
        ids=[row["doc_id"] for row in selected]
        return {"question":question,"top_dense_similarity":score,"threshold":float(threshold),"threshold_outcome":"allowed",
                "retrieved_document_ids":ids,"answer":"","generation_invoked":False,"reranking_invoked":True,
                "_prompt":prompt}
    return apply_similarity_guardrail(question,score,threshold,allowed,[r["doc_id"] for r in dense[:3]])
def generate_prepared(prepared:dict[str,Any])->dict[str,Any]:
    """Generate from prepared context after retrieval model references are released."""
    if prepared.get("threshold_outcome")!="allowed" or "_prompt" not in prepared: return prepared
    generated=generate_response(prepared.pop("_prompt"),max_new_tokens=GENERATION_MAX_NEW_TOKENS)
    if not generated: raise AssertionError("Qwen returned an empty grounded answer")
    prepared["answer"]=generated; prepared["generation_invoked"]=True
    return prepared
def release_retrieval_resources()->None:
    """Drop cached MiniLM/CrossEncoder references and collect before Qwen inference."""
    _resources.cache_clear(); load_embedding_model.cache_clear(); load_cross_encoder.cache_clear(); gc.collect()
def answer_with_details(question:str)->dict[str,Any]:
    """Compute live dense similarity, guard, retrieve context, then generate if allowed."""
    if not isinstance(question,str) or not question.strip(): raise ValueError("Question must be non-empty")
    threshold=float(_config()["selected_threshold"]); corpus,collection,encoder,bm25=_resources()
    vector=encode_question_batch([question],model=encoder); dense=dense_retrieve_batch(vector,collection,corpus,top_k=10)[0]
    score=float(dense[0]["similarity"])
    def allowed():
        nonlocal vector, dense, corpus, collection, encoder, bm25
        selected=_rank_context(question,dense,corpus,bm25); prompt=_render_prompt(selected,question)
        ids=[row["doc_id"] for row in selected]
        del selected, vector, dense, corpus, collection, encoder, bm25
        release_retrieval_resources()
        generated=generate_response(prompt,max_new_tokens=GENERATION_MAX_NEW_TOKENS)
        if not generated: raise AssertionError("Qwen returned an empty grounded answer")
        return {"retrieved_document_ids":ids,"answer":generated,"generation_invoked":True,"reranking_invoked":True}
    return apply_similarity_guardrail(question,score,threshold,allowed,[r["doc_id"] for r in dense[:3]])
def answer(question:str)->str:
    """Return grounded answer or the exact guardrail refusal."""
    return str(answer_with_details(question)["answer"])


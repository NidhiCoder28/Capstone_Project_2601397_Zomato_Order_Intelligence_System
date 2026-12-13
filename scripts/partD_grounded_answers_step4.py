from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
from typing import Any
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from app.embeddings import EMBEDDING_MODEL_ID, PERSIST_DIRECTORY, load_embedding_model, load_policy_corpus, open_verified_policy_collection
from app.retrieval import build_bm25_index, dense_retrieve_batch, encode_question_batch, load_cross_encoder
from app.rag import (REFUSAL, apply_similarity_guardrail, answer_with_details, generate_prepared,
                     prepare_from_dense, release_retrieval_resources)
from app.triage import MODEL_ID
GOLDEN_PATH=ROOT/"data"/"golden_set.json"; OOS_PATH=ROOT/"data"/"oos_questions.json"
ARTIFACT_PATH=ROOT/"models"/"partD_dense_similarity_scores_step3.json"
CONFIG_PATH=ROOT/"models"/"partD_similarity_threshold.json"; PROMPT_PATH=ROOT/"prompts"/"rag_answer.txt"
REPORT_PATH=ROOT/"reports"/"partD_support_assistant.md"
THRESHOLDS=(.25,.30,.35,.40,.45,.50); HEADING="## Step 4: Grounded answers and similarity-threshold guardrail"
def load_questions():
    corpus=load_policy_corpus(); golden=json.loads(GOLDEN_PATH.read_text(encoding="utf-8-sig")); oos=json.loads(OOS_PATH.read_text(encoding="utf-8-sig"))
    if (len(corpus),len(golden),len(oos))!=(18,16,8): raise AssertionError("Expected 18 policies, 16 golden and 8 OOS questions")
    if any(set(x)!={"question","expected_doc_id"} for x in golden) or any(set(x)!={"id","question","domain"} for x in oos): raise AssertionError("Question schema invalid")
    if len({x["id"] for x in oos})!=8 or sum(x["domain"]=="near_domain" for x in oos)<3 or sum(x["domain"]=="far_domain" for x in oos)<3: raise AssertionError("OOS ID/domain coverage invalid")
    normalized=[" ".join(str(x["question"]).casefold().split()) for x in golden+oos]
    if len(set(normalized))!=24: raise AssertionError("Duplicate or golden-overlapping question text")
    corpus_ids={x["doc_id"] for x in corpus}
    if any(x["expected_doc_id"] not in corpus_ids for x in golden): raise AssertionError("Golden expected ID absent from corpus")
    return corpus,golden,oos
def read_dense_artifact(golden,corpus):
    data=json.loads(ARTIFACT_PATH.read_text(encoding="utf-8-sig"))
    if data.get("model")!=EMBEDDING_MODEL_ID or data.get("metric")!="cosine_similarity": raise AssertionError("Step 3 artifact model/metric mismatch")
    entries=data.get("questions"); known={x["doc_id"] for x in corpus}
    if not isinstance(entries,list) or len(entries)!=16: raise AssertionError("Expected 16 dense artifact entries")
    top_scores=[]
    for i,(entry,q) in enumerate(zip(entries,golden),1):
        if entry.get("question_no")!=i or entry.get("question")!=q["question"]: raise AssertionError("Dense artifact question order/text mismatch")
        top=entry.get("top10")
        if not isinstance(top,list) or not 1<=len(top)<=10: raise AssertionError("Invalid saved dense candidates")
        seen=set(); prev=float("inf")
        for rank,item in enumerate(top,1):
            score=float(item["similarity"]); did=item.get("doc_id")
            if item.get("rank")!=rank or did not in known or did in seen or not math.isfinite(score) or not -1e-6<=score<=1+1e-6 or score>prev+1e-7: raise AssertionError("Malformed saved dense candidate")
            seen.add(did); prev=score
        top_scores.append(float(top[0]["similarity"]))
    return data,top_scores
def sweep(golden_scores,oos_scores):
    rows=[]
    for threshold in THRESHOLDS:
        ga=sum(x>=threshold for x in golden_scores); refused=sum(x<threshold for x in oos_scores); correct=ga+refused
        rows.append({"threshold":threshold,"golden_allowed":ga,"golden_rate":ga/16,"oos_refused":refused,"oos_rate":refused/8,"correct":correct,"rate":correct/24,"golden_rejected":16-ga,"oos_allowed":8-refused})
    for row in rows:
        if not all(math.isfinite(row[k]) and 0<=row[k]<=1 for k in ("golden_rate","oos_rate","rate")): raise AssertionError("Threshold metric invalid")
        if row["correct"]!=row["golden_allowed"]+row["oos_refused"] or not math.isclose(row["rate"],row["correct"]/24,abs_tol=1e-12): raise AssertionError("Threshold row formula mismatch")
    if any(a["golden_allowed"]<b["golden_allowed"] or a["oos_refused"]>b["oos_refused"] for a,b in zip(rows,rows[1:])): raise AssertionError("Threshold monotonicity failed")
    maximum=max(r["correct"] for r in rows); selected=min(r["threshold"] for r in rows if r["correct"]==maximum)
    return rows,selected,maximum
def _mock_case(label,score,threshold):
    rerank_calls=[]; generation_calls=[]
    def allowed_action():
        rerank_calls.append(label); generation_calls.append(label)
        return {"answer":"mock allowed","generation_invoked":True,"reranking_invoked":True,"retrieved_document_ids":["MOCK-POLICY"]}
    result=apply_similarity_guardrail(label,score,threshold,allowed_action)
    if result["top_dense_similarity"]!=score: raise AssertionError(f"{label}: raw similarity was changed")
    if result["threshold"]!=threshold: raise AssertionError(f"{label}: threshold was changed")
    should_refuse=score<threshold
    if should_refuse:
        if result["answer"]!=REFUSAL: raise AssertionError(f"{label}: exact refusal mismatch")
        if result["generation_invoked"] is not False: raise AssertionError(f"{label}: generation flag should be false")
        if result.get("reranking_invoked") is not False: raise AssertionError(f"{label}: reranking flag should be false")
        if len(rerank_calls)!=0: raise AssertionError(f"{label}: reranking calls={len(rerank_calls)}, expected 0")
        if len(generation_calls)!=0: raise AssertionError(f"{label}: generation calls={len(generation_calls)}, expected 0")
    else:
        if result["threshold_outcome"]!="allowed": raise AssertionError(f"{label}: score should pass")
        if result["generation_invoked"] is not True: raise AssertionError(f"{label}: allowed generation flag should be true")
        if result.get("reranking_invoked") is not True: raise AssertionError(f"{label}: allowed reranking flag should be true")
        if len(rerank_calls)!=1: raise AssertionError(f"{label}: reranking calls={len(rerank_calls)}, expected 1")
        if len(generation_calls)!=1: raise AssertionError(f"{label}: generation calls={len(generation_calls)}, expected 1")
    return {"label":label,"score":score,"threshold":threshold,"result":result,"rerank_calls":len(rerank_calls),"generation_calls":len(generation_calls)}
def boundary_check(threshold=.25):
    threshold=float(threshold)
    cases=[_mock_case("below",threshold-.001,threshold),_mock_case("equal",threshold,threshold),_mock_case("above",threshold+.001,threshold)]
    return cases
def markdown_cell(value): return str(value).replace("|","\\|").replace("\n"," ")
def update_report(section):
    old=REPORT_PATH.read_text(encoding="utf-8-sig") if REPORT_PATH.exists() else "# Part D: Support Assistant\n"
    lines=old.splitlines(); starts=[i for i,x in enumerate(lines) if x.strip()==HEADING]
    if len(starts)>1: raise AssertionError("Duplicate Step 4 headings; refusing report update")
    if starts:
        start=starts[0]; end=next((i for i in range(start+1,len(lines)) if lines[i].startswith("## Step ")),len(lines)); lines=lines[:start]+section.rstrip().splitlines()+[""]+lines[end:]; text="\n".join(lines).rstrip()+"\n"
    else: text=old.rstrip()+"\n\n"+section.rstrip()+"\n"
    REPORT_PATH.write_text(text,encoding="utf-8",newline="")
def make_report(corpus,golden,oos,gs,oscores,rows,t,best,demos,calls,runtime,digest):
    near=sum(q["domain"]=="near_domain" for q in oos); far=sum(q["domain"]=="far_domain" for q in oos)
    out=[HEADING,"","Selected retriever: cross-encoder reranking of Step 3 hybrid RRF candidates (Hit Rate@3=0.875000, MRR@10=0.861979, zero misses; highest measured MRR).",
      f"Generation: {MODEL_ID}, cached local CPU float32, lazy loaded, eval/inference mode, greedy (do_sample=False), max_new_tokens=128. Embeddings: {EMBEDDING_MODEL_ID}.",
      "Prompt: food-delivery policy assistant; answer only from retrieved context; concise/professional; no invented conditions. Retrieved text preserves doc_id: policy text. No expected label/ID is supplied.",
      f"Corpus=18; golden=16; OOS=8 (near={near}, far={far}). Reused Step 3 cosine artifact and saved OOS similarities. Current corpus SHA-256={digest}.","","Approved OOS questions and saved top dense cosine similarities:","","| ID | Domain | Question | Similarity |","|---|---|---|---:|"]
    for q,s in zip(oos,oscores): out.append(f"| {q['id']} | {q['domain']} | {markdown_cell(q['question'])} | {s:.8f} |")
    out += ["","Golden top dense cosine similarities (source order):",""]
    out += [f"- G{i:02d}: {markdown_cell(q['question'])} — {s:.8f}" for i,(q,s) in enumerate(zip(golden,gs),1)]
    out += ["","Threshold sweep (guardrail decisions only; not answer accuracy/groundedness):","","| Threshold | Golden allowed /16 | Golden rate | OOS refused /8 | OOS refusal rate | Correct /24 | Correct rate | Golden rejected | OOS allowed |","|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows: out.append(f"| {r['threshold']:.2f} | {r['golden_allowed']} | {r['golden_rate']:.4f} | {r['oos_refused']} | {r['oos_rate']:.4f} | {r['correct']} | {r['rate']:.4f} | {r['golden_rejected']} | {r['oos_allowed']} |")
    chosen=next(r for r in rows if r["threshold"]==t)
    out += ["",f"Selected threshold={t:.2f}; maximum combined correct count={best}/24 ({chosen['rate']:.4f}); ties choose lower threshold.","A high threshold can reject valid questions with less similar wording; a low threshold can allow unsupported questions with superficially similar vocabulary. This 24-question hand-curated set is small. Guardrail decisions do not establish answer accuracy, production reliability, or complete protection against unsupported answers.","","Demonstrations (actual outputs; refused questions have no reranked context):","","| Set | ID | Question | Similarity | Threshold | Outcome | Retrieved IDs | Actual answer/refusal | Reranking | Generation |","|---|---|---|---:|---:|---|---|---|---|---|"]
    for d in demos: out.append(f"| {d['set']} | {d['id']} | {markdown_cell(d['question'])} | {d['top_dense_similarity']:.8f} | {d['threshold']:.2f} | {d['threshold_outcome']} | {', '.join(d['retrieved_document_ids']) or 'none'} | {markdown_cell(d['answer'])} | {d.get('reranking_invoked',False)} | {d['generation_invoked']} |")
    out += ["",f"Actual Qwen generation calls={calls}. Boundary-only mocked checks: below refuses with zero rerank/generation calls; equal and above allow with one each.",f"Validation=PASS; saved scores reused; 6 threshold rows retained; exact refusal, isolated boundary counters, valid demonstrations and corpus/config checks passed; resume runtime={runtime:.2f}s.","Threshold interpretation for user review: at 0.25 all 16 golden questions pass while 4/8 OOS are refused; this operating point favors coverage of known questions and allows four unsupported questions in this small sample.","Manual commands: & $py -c \"from scripts.partD_grounded_answers_step4 import boundary_check; boundary_check(0.25); print('Boundary-only validation: PASS')\" and & $py scripts\\partD_grounded_answers_step4.py --resume."]
    return "\n".join(out)
def validate_saved_config(config,golden,oos,artifact_scores):
    if float(config.get("selected_threshold",-1))!=.25: raise AssertionError("Saved selected threshold is not the approved 0.25")
    if config.get("golden_scores_reused") is not True: raise AssertionError("Golden score reuse flag missing")
    saved_g=config.get("golden_scores",[]); saved_o=config.get("oos_scores",[]); rows=config.get("sweep",[])
    if len(saved_g)!=16 or len(saved_o)!=8 or len(rows)!=6: raise AssertionError("Saved Step 4 results are incomplete")
    if [float(r.get("threshold",-1)) for r in rows]!=list(THRESHOLDS): raise AssertionError("Saved threshold rows are missing or out of order")
    for i,(row,q,score) in enumerate(zip(saved_g,golden,artifact_scores),1):
        value=float(row["similarity"])
        if row.get("question_no")!=i or row.get("question")!=q["question"] or not math.isfinite(value) or not math.isclose(value,score,abs_tol=1e-7,rel_tol=0): raise AssertionError("Saved golden score does not match the Step 3 artifact")
    for row,q in zip(saved_o,oos):
        value=float(row["similarity"])
        if row.get("id")!=q["id"] or row.get("question")!=q["question"] or row.get("domain")!=q["domain"] or not math.isfinite(value) or not -1e-6<=value<=1+1e-6: raise AssertionError("Saved OOS result does not match the approved question set")
    for row in rows:
        if not (0<=row["golden_allowed"]<=16 and 0<=row["oos_refused"]<=8 and row["correct"]==row["golden_allowed"]+row["oos_refused"]): raise AssertionError("Saved threshold counts are invalid")
        if not math.isclose(row["rate"],row["correct"]/24,abs_tol=1e-12,rel_tol=0): raise AssertionError("Saved combined rate has an invalid denominator")
        if not all(math.isfinite(row[k]) and 0<=row[k]<=1 for k in ("golden_rate","oos_rate","rate")): raise AssertionError("Saved threshold rate is invalid")
    if any(a["golden_allowed"]<b["golden_allowed"] or a["oos_refused"]>b["oos_refused"] for a,b in zip(rows,rows[1:])): raise AssertionError("Saved threshold counts violate monotonicity")
    maximum=max(row["correct"] for row in rows); selected=min(row["threshold"] for row in rows if row["correct"]==maximum)
    if selected!=config["selected_threshold"]: raise AssertionError("Saved threshold does not satisfy selection/tie-break rule")
    return [float(r["similarity"]) for r in saved_g],[float(r["similarity"]) for r in saved_o],rows

def saved_demos_valid(config,digest):
    provenance=config.get("demonstration_provenance",{}); demos=config.get("demonstrations",[])
    if provenance.get("corpus_sha256")!=digest or provenance.get("selected_threshold")!=.25 or provenance.get("generation_model")!=MODEL_ID or provenance.get("retriever")!=config.get("retriever") or len(demos)<4: return False
    gold=[d for d in demos if d.get("set")=="Golden"]; oos=[d for d in demos if d.get("set")=="OOS"]
    valid_gold=[d for d in gold if d.get("threshold_outcome")=="allowed" and d.get("generation_invoked") is True and d.get("reranking_invoked") is True and bool(d.get("answer")) and bool(d.get("retrieved_document_ids"))]
    valid_oos=[d for d in oos if d.get("answer")==REFUSAL and d.get("generation_invoked") is False and d.get("reranking_invoked") is False]
    return len(valid_gold)>=2 and len(valid_oos)>=2
def make_demonstrations(corpus,golden,oos,gs,oscores,dense_artifact,threshold):
    corpus_by_id={r["doc_id"]:r for r in corpus}; bm25=build_bm25_index(corpus); demos=[]; prepared=[]
    eligible=[i for i,s in enumerate(gs) if s>=threshold and golden[i]["expected_doc_id"] not in golden[i]["question"]][:2]
    refused=[i for i,s in enumerate(oscores) if s<threshold][:2]
    for i in eligible:
        entry=dense_artifact["questions"][i]
        dense=[{"doc_id":x["doc_id"],"document":corpus_by_id[x["doc_id"]]["indexed_text"],"score":float(x["similarity"]),"similarity":float(x["similarity"]),"rank":x["rank"]} for x in entry["top10"]]
        item=prepare_from_dense(golden[i]["question"],dense,corpus,bm25,threshold)
        item.update({"set":"Golden","id":f"G{i+1:02d}"})
        if item["threshold_outcome"]!="allowed" or "_prompt" not in item: raise AssertionError("Golden demonstration preparation failed")
        prepared.append(item)
    for i in refused:
        q=oos[i]
        result=apply_similarity_guardrail(q["question"],oscores[i],threshold,lambda: (_ for _ in ()).throw(AssertionError("Refused OOS question entered reranking/generation")))
        result.update({"set":"OOS","id":q["id"]})
        if result["answer"]!=REFUSAL or result["generation_invoked"] or result["reranking_invoked"]: raise AssertionError("OOS refusal demonstration failed")
        demos.append(result)
    if len(prepared)<2 or len(refused)<2: raise AssertionError("Need two passing golden and two refused OOS examples for demonstrations")
    release_retrieval_resources()
    for item in prepared:
        demos.append(generate_prepared(item))
    return demos

def run_resume():
    started=time.perf_counter(); print("[1/5] Loading saved Step 4 scores, approved questions, and corpus metadata...",flush=True)
    corpus,golden,oos=load_questions(); artifact,artifact_scores=read_dense_artifact(golden,corpus)
    config=json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig")); gs,oscores,rows=validate_saved_config(config,golden,oos,artifact_scores)
    digest=hashlib.sha256((ROOT/"data"/"help_center.json").read_bytes()).hexdigest()
    if config.get("corpus_sha256")!=digest or config.get("embedding_model")!=EMBEDDING_MODEL_ID or config.get("generation_model")!=MODEL_ID: raise AssertionError("Saved config provenance mismatch")
    threshold=float(config["selected_threshold"]); best=next(r["correct"] for r in rows if r["threshold"]==threshold)
    if not PROMPT_PATH.is_file(): raise FileNotFoundError(PROMPT_PATH)
    print("[2/5] Running isolated mocked boundary checks (no AI models loaded)...",flush=True)
    boundary=boundary_check(threshold)
    print("[3/5] Reusing persisted demonstrations or preparing only missing examples...",flush=True)
    if saved_demos_valid(config,digest):
        demos=config["demonstrations"]; calls=int(config.get("actual_generation_calls",sum(d.get("generation_invoked") is True for d in demos)))
    else:
        demos=make_demonstrations(corpus,golden,oos,gs,oscores,artifact,threshold)
        calls=sum(d.get("generation_invoked") is True for d in demos)
        config["demonstrations"]=demos; config["actual_generation_calls"]=calls
        config["demonstration_provenance"]={"selected_threshold":threshold,"generation_model":MODEL_ID,"retriever":config["retriever"],"corpus_sha256":digest,"dense_artifact":config["dense_score_artifact"]}
        CONFIG_PATH.write_text(json.dumps(config,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("[4/5] Verifying persisted demonstrations and acceptance evidence...",flush=True)
    if not saved_demos_valid(config,digest): raise AssertionError("Demonstration outputs did not persist with valid provenance")
    for case in boundary:
        if case["score"]<threshold and (case["result"]["answer"]!=REFUSAL or case["rerank_calls"] or case["generation_calls"]): raise AssertionError("Below-threshold boundary failed")
        if case["score"]>=threshold and (case["rerank_calls"]!=1 or case["generation_calls"]!=1): raise AssertionError("Allowed boundary failed")
    for d in demos:
        if d["set"]=="OOS" and (d["answer"]!=REFUSAL or d["generation_invoked"] or d.get("reranking_invoked")): raise AssertionError("Saved OOS refusal invalid")
        if d["set"]=="Golden" and (d["threshold_outcome"]!="allowed" or not d["generation_invoked"] or not d.get("reranking_invoked")): raise AssertionError("Saved golden answer invalid")
    runtime=time.perf_counter()-started
    print("[5/5] Updating only the Step 4 report section from saved results...",flush=True)
    section=make_report(corpus,golden,oos,gs,oscores,rows,threshold,best,demos,calls,runtime,digest); update_report(section)
    print(f"Corpus={len(corpus)}; golden/OOS={len(golden)}/{len(oos)}; near/far={sum(q['domain']=='near_domain' for q in oos)}/{sum(q['domain']=='far_domain' for q in oos)}",flush=True)
    print("Saved sweep reused; no OOS embeddings or threshold recalculation.",flush=True)
    print("Threshold | Golden allowed/16 | OOS refused/8 | Correct/24",flush=True)
    for r in rows: print(f"{r['threshold']:.2f} | {r['golden_allowed']} | {r['oos_refused']} | {r['correct']}/{24} ({r['rate']:.4f})",flush=True)
    print(f"Selected threshold={threshold:.2f}; best rate={next(r['rate'] for r in rows if r['threshold']==threshold):.4f}; actual Qwen calls={calls}",flush=True)
    for c in boundary: print(f"Boundary {c['label']}: score={c['score']:.3f}; rerank={c['rerank_calls']}; generate={c['generation_calls']}; outcome={c['result']['threshold_outcome']}",flush=True)
    for d in demos: print(f"Demo {d['set']} {d['id']}: sim={d['top_dense_similarity']:.8f}; docs={d['retrieved_document_ids']}; generation={d['generation_invoked']}; answer={d['answer']}",flush=True)
    print(f"Runtime={runtime:.2f}s; Validation=PASS; config={CONFIG_PATH}; report={REPORT_PATH}",flush=True)

def run_full():
    started=time.perf_counter(); print("[1/6] Validating corpus, questions, dense artifact and persisted index...",flush=True)
    corpus,golden,oos=load_questions(); artifact,gs=read_dense_artifact(golden,corpus)
    if not PROMPT_PATH.is_file(): raise FileNotFoundError(PROMPT_PATH)
    collection,_=open_verified_policy_collection(corpus,PERSIST_DIRECTORY); encoder=load_embedding_model()
    digest=hashlib.sha256((ROOT/"data"/"help_center.json").read_bytes()).hexdigest()
    print("[2/6] Batch-encoding the eight frozen OOS questions...",flush=True)
    vectors=encode_question_batch([q["question"] for q in oos],model=encoder); results=dense_retrieve_batch(vectors,collection,corpus,top_k=10)
    oscores=[float(r[0]["similarity"]) for r in results]
    if len(oscores)!=8 or not all(math.isfinite(x) and -1e-6<=x<=1+1e-6 for x in oscores): raise AssertionError("Invalid OOS scores")
    print("[3/6] Calculating the six fixed threshold rows...",flush=True)
    rows,threshold,best=sweep(gs,oscores)
    print("[4/6] Saving selected threshold and scores...",flush=True)
    config={"selected_threshold":threshold,"thresholds_evaluated":THRESHOLDS,"selection_rule":"max integer combined count; ties lower threshold","embedding_model":EMBEDDING_MODEL_ID,"retriever":"cross-encoder reranking of Step 3 hybrid RRF top-10","generation_model":MODEL_ID,"similarity_metric":"top dense cosine similarity = 1 - cosine distance","corpus_sha256":digest,"dense_score_artifact":"models/partD_dense_similarity_scores_step3.json","golden_scores_reused":True,"golden_scores":[{"question_no":i,"question":q["question"],"similarity":s} for i,(q,s) in enumerate(zip(golden,gs),1)],"oos_scores":[{"id":q["id"],"question":q["question"],"domain":q["domain"],"similarity":s} for q,s in zip(oos,oscores)],"sweep":rows}
    CONFIG_PATH.write_text(json.dumps(config,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("[5/6] Running boundary checks and only necessary demonstrations...",flush=True)
    boundary_check(threshold); del encoder,vectors,results,collection; release_retrieval_resources()
    demos=make_demonstrations(corpus,golden,oos,gs,oscores,artifact,threshold); calls=sum(d.get("generation_invoked") is True for d in demos)
    config["demonstrations"]=demos; config["actual_generation_calls"]=calls
    config["demonstration_provenance"]={"selected_threshold":threshold,"generation_model":MODEL_ID,"retriever":config["retriever"],"corpus_sha256":digest,"dense_artifact":config["dense_score_artifact"]}
    CONFIG_PATH.write_text(json.dumps(config,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("[6/6] Verifying persisted outputs and writing Step 4 report...",flush=True)
    if not saved_demos_valid(config,digest): raise AssertionError("Demonstration persistence validation failed")
    runtime=time.perf_counter()-started
    update_report(make_report(corpus,golden,oos,gs,oscores,rows,threshold,best,demos,calls,runtime,digest))
    print(f"Corpus={len(corpus)}; golden/OOS={len(golden)}/{len(oos)}; near/far={sum(q['domain']=='near_domain' for q in oos)}/{sum(q['domain']=='far_domain' for q in oos)}",flush=True)
    print("Threshold | Golden allowed/16 | OOS refused/8 | Correct/24",flush=True)
    for r in rows: print(f"{r['threshold']:.2f} | {r['golden_allowed']} | {r['oos_refused']} | {r['correct']}/24 ({r['rate']:.4f})",flush=True)
    print(f"Selected threshold={threshold:.2f}; actual generation calls={calls}; runtime={runtime:.2f}s; Validation=PASS",flush=True)
    print(f"Config={CONFIG_PATH}; report={REPORT_PATH}",flush=True)
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--resume",action="store_true"); parser.add_argument("--boundary-only",action="store_true"); args=parser.parse_args()
    if args.boundary_only:
        cases=boundary_check(.25)
        for c in cases: print(f"{c['label']}: score={c['score']:.3f}, threshold={c['threshold']:.3f}, exact_refusal={c['result']['answer']==REFUSAL}, rerank_calls={c['rerank_calls']}, generation_calls={c['generation_calls']}",flush=True)
        print("Boundary-only validation: PASS",flush=True); return
    if args.resume: run_resume()
    else: run_full()
if __name__=="__main__":
    try: main()
    except Exception as exc: print(f"Validation=FAIL ({exc})",flush=True); raise




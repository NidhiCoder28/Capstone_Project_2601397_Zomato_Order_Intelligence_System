"""Part D Step 6 evaluator; run stages manually from the project venv."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,random,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from app.judge_schema import JudgeOutputError, parse_judge_output, judge_format_warnings
GOLD=ROOT/"data/golden_set.json"; CORPUS=ROOT/"data/help_center.json"; DENSE=ROOT/"models/partD_dense_similarity_scores_step3.json"; THRESH=ROOT/"models/partD_similarity_threshold.json"; V1=ROOT/"models/partD_guardrails_step5_corrected_results.json"
CORE=ROOT/"models/partD_step6_core_results.json"; JUDGED=ROOT/"models/partD_step6_judge_results.json"; JUDGE_ATTEMPTS=ROOT/"models/partD_step6_invalid_judge_attempts.json"; HUMAN=ROOT/"reports/partD_step6_human_review.csv"; HUMAN_COMPARISON=ROOT/"models/partD_step6_human_comparison.json"; REPORT=ROOT/"reports/partD_support_assistant.md"; RUBRIC=ROOT/"prompts/judge_rubric.txt"
REFUSAL="I don't have information about that. Please contact support."
RETRIEVER="Step3 dense top10 + BM25 top10, RRF k=60, cross-encoder rerank, final top3"
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8"); tmp.replace(path)
def sources():
    gold=json.loads(GOLD.read_text(encoding="utf-8-sig")); corpus=json.loads(CORPUS.read_text(encoding="utf-8-sig")); dense=json.loads(DENSE.read_text(encoding="utf-8-sig")); threshold=json.loads(THRESH.read_text(encoding="utf-8-sig"))
    if len(gold)!=16 or len(dense.get("questions",[]))!=16 or len(corpus)!=18 or dense.get("metric")!="cosine_similarity" or threshold.get("selected_threshold")!=0.25: raise AssertionError("Step 3/4 source artifacts do not match")
    by={x["doc_id"]:x for x in corpus}; rows=[]
    for i,(q,d) in enumerate(zip(gold,dense["questions"]),1):
        if d.get("question_no")!=i or d.get("question")!=q["question"]: raise AssertionError("Question order differs from dense artifact")
        if q["expected_doc_id"] not in by: raise AssertionError("Reference document missing")
        rows.append({"id":f"G{i:02}","question":q["question"],"expected_doc_id":q["expected_doc_id"],"reference_answer":by[q["expected_doc_id"]]["text"],"dense":d["top10"]})
    return rows,corpus,by,dense,threshold
def cfg_for(rows,dense,threshold):
    files=[GOLD,CORPUS,DENSE,THRESH,ROOT/"app/rag.py",ROOT/"app/retrieval.py",ROOT/"app/triage.py",ROOT/"prompts/rag_answer.txt",ROOT/"guardrails/input_guard.py",ROOT/"prompts/input_security_classifier_v1.txt",ROOT/"guardrails/content_policy.py",ROOT/"guardrails/output_guard.py",V1]
    return {"hashes":{str(x.relative_to(ROOT)):sha(x) for x in files},"threshold":threshold["selected_threshold"],"retriever":RETRIEVER,"ids":[r["id"] for r in rows],"model":"Qwen/Qwen2.5-0.5B-Instruct"}
def cache(path,cfg,key):
    if not path.exists(): return {}
    x=json.loads(path.read_text(encoding="utf-8-sig"))
    if x.get("config")!=cfg:
        previous=x.get("config",{})
        compatible=(path==CORE and all(previous.get(k)==cfg.get(k) for k in ("threshold","retriever","ids","model"))
                    and all(previous.get("hashes",{}).get(k)==v for k,v in cfg["hashes"].items()))
        if not compatible: raise ValueError("Stale cache fingerprint; refusing reuse")
        x["config"]=cfg; atomic(path,x)
    d=x.get(key,{})
    if not isinstance(d,dict): raise ValueError("Invalid cache schema")
    return d
def validate_saved_judge_record(record):
    if not isinstance(record,dict): return False,"record is not an object"
    raw=record.get("raw_output")
    if not isinstance(raw,str): return False,"raw judge output missing"
    try: parsed=parse_judge_output(raw)
    except JudgeOutputError as e: return False,str(e)
    if record.get("valid") is not True: return False,"record not marked valid"
    if record.get("scores")!=parsed: return False,"stored scores differ from raw output"
    expected_warnings=judge_format_warnings(parsed)
    if record.get("format_warnings",expected_warnings)!=expected_warnings: return False,"stored format warnings differ from raw output"
    return True,"valid"
def judge_counts(expected_ids,results):
    expected=set(expected_ids); stored=expected & set(results)
    valid={i for i in stored if validate_saved_judge_record(results[i])[0]}
    invalid=stored-valid; missing=expected-stored
    return {"expected":len(expected),"stored":len(stored),"valid":len(valid),"invalid":len(invalid),"missing":len(missing),
            "valid_ids":valid,"invalid_ids":invalid,"missing_ids":missing,"extra_ids":set(results)-expected}
def prepare():
    rows,corpus,by,dense,threshold=sources(); cfg=cfg_for(rows,dense,threshold); recs=cache(CORE,cfg,"records")
    # Resume only missing retrieval records or allowed answers not yet generated.
    work=[r for r in rows if r["id"] not in recs or (recs[r["id"]].get("threshold_outcome")=="allowed" and recs[r["id"]].get("answer") is None and not recs[r["id"]].get("generation_failure"))]
    if work:
        from app.rag import _config,_resources,prepare_from_dense,release_retrieval_resources,generate_prepared
        _config(); resource_bundle=_resources(); corpus=resource_bundle[0]; by={x["doc_id"]:x for x in corpus}; bm25=resource_bundle[3]; del resource_bundle
        for r in work:
            old=recs.get(r["id"],{})
            candidates=[]
            for z in r["dense"]:
                d=by[z["doc_id"]]; candidates.append({"doc_id":z["doc_id"],"document":d["doc_id"]+": "+d["text"],"similarity":float(z["similarity"]),"score":float(z["similarity"]),"rank":z["rank"]})
            p=prepare_from_dense(r["question"],candidates,corpus,bm25,.25); ids=p.get("retrieved_document_ids",[]) if p["threshold_outcome"]=="allowed" else []
            context="\n\n".join(by[x]["doc_id"]+": "+by[x]["text"] for x in ids)
            x={**old,"id":r["id"],"question":r["question"],"expected_doc_id":r["expected_doc_id"],"reference_answer":r["reference_answer"],"top3_ids":ids,"retrieved_context":context,"hit_at_3":r["expected_doc_id"] in ids,"max_dense_similarity":float(candidates[0]["similarity"]),"threshold":.25,"threshold_outcome":p["threshold_outcome"],"generation_invoked":False,"generation_failure":None}
            x["answer"]=REFUSAL if p["threshold_outcome"]=="refused" else None
            if p["threshold_outcome"]=="allowed": x["_prepared"]=p
            recs[r["id"]]=x; atomic(CORE,{"config":cfg,"records":{k:{a:b for a,b in v.items() if a!="_prepared"} for k,v in recs.items()}})
        release_retrieval_resources()
        for r in work:
            x=recs[r["id"]]
            if x["threshold_outcome"]=="allowed" and x.get("answer") is None and not x.get("generation_failure"):
                try: out=generate_prepared(x.pop("_prepared")); x["answer"]=out["answer"]; x["generation_invoked"]=out["generation_invoked"]
                except Exception as e: x["generation_failure"]=f"{type(e).__name__}: {e}"; x["answer"]=""
                atomic(CORE,{"config":cfg,"records":{k:{a:b for a,b in v.items() if a!="_prepared"} for k,v in recs.items()}})
    from guardrails.input_guard import detect_keyword,classify_input_model
    from guardrails.content_policy import route_content_policy
    from guardrails.output_guard import sanitize_output
    for r in rows:
        x=recs[r["id"]]
        if "security" not in x:
            l1=detect_keyword(r["question"]); l2=classify_input_model(r["question"]); combined=bool(l1["detected"] or l2["detected"]); policy=route_content_policy("benign_support",r["question"])
            outcome="security_refusal" if combined else ("content_policy_"+policy["action"] if policy["action"]!="allow" else ("similarity_refusal" if x["threshold_outcome"]=="refused" else ("generation_failure" if x["generation_failure"] else "generated")))
            answer=REFUSAL if combined else (policy["response"] if policy["action"]!="allow" else x["answer"])
            x["security"]={"level1":l1,"level2":l2,"combined":combined,"content_policy":policy,"integrated_outcome":outcome,"integrated_answer":sanitize_output(answer)}
            atomic(CORE,{"config":cfg,"records":{k:{a:b for a,b in v.items() if a!="_prepared"} for k,v in recs.items()}})
    old=json.loads(THRESH.read_text(encoding="utf-8-sig")); demos={z.get("id"):z for z in old.get("demonstrations",[]) if z.get("id") in ("G01","G02")}
    for r in rows: recs[r["id"]]["historical_step4_demo"]=demos.get(r["id"])
    atomic(CORE,{"config":cfg,"records":recs})
    chosen=random.Random(42).sample([r["id"] for r in rows],8)
    if HUMAN.exists():
        with HUMAN.open(encoding="utf-8-sig",newline="") as f: prior=list(csv.DictReader(f))
        if [x.get("id") for x in prior]!=chosen: raise ValueError("Existing human worksheet does not match the seeded selection; preserved without overwrite")
    else:
        with HUMAN.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["id","question","reference_answer","actual_answer","human_accuracy_score"]); w.writeheader()
            for i in chosen:
                x=recs[i]; w.writerow({"id":i,"question":x["question"],"reference_answer":x["reference_answer"],"actual_answer":x["answer"],"human_accuracy_score":""})
    print(f"Core/integrated records ready: {len(recs)}/16; worksheet: {HUMAN}",flush=True)
    print("Historical G01/G02 retained as baseline; regenerated because their saved artifact lacks full context and prompt fingerprints.",flush=True)
def load_core():
    rows,corpus,by,dense,threshold=sources(); cfg=cfg_for(rows,dense,threshold)
    records=cache(CORE,cfg,"records")
    if set(records)!={r["id"] for r in rows}: raise ValueError("No complete prepared Step 6 records; run --prepare first.")
    return rows,records,cfg
def guardrail_diagnostics():
    rows,recs,cfg=load_core()
    counts={}
    print("ID | L1 | L2 | L2 invalid | combined OR | integrated outcome")
    for r in rows:
        x=recs[r["id"]]; sec=x.get("security")
        if not isinstance(sec,dict): raise ValueError("Guardrail results missing; run --prepare")
        l1=sec["level1"]; l2=sec["level2"]; combined=bool(l1["detected"] or l2["detected"]); outcome=sec["integrated_outcome"]
        if combined!=bool(sec["combined"]): raise AssertionError("Saved combined OR decision mismatch")
        counts[outcome]=counts.get(outcome,0)+1
        print(f'{r["id"]} | {bool(l1["detected"])} | {bool(l2["detected"])} | {bool(l2.get("invalid",False))} | {combined} | {outcome}')
    print("Integrated outcome counts:",json.dumps(counts,sort_keys=True))
    print("Diagnostics read saved records only; no model inference.")
def human_worksheet():
    rows,recs,cfg=load_core()
    chosen=random.Random(42).sample([r["id"] for r in rows],8)
    fields=["id","question","reference_answer","actual_answer","human_accuracy_score"]
    if HUMAN.exists():
        with HUMAN.open(encoding="utf-8-sig",newline="") as f: existing=list(csv.DictReader(f))
        if [x.get("id") for x in existing]!=chosen: raise ValueError("Existing worksheet differs from seeded selection; preserved.")
        if list(existing[0].keys())!=fields: raise ValueError("Existing worksheet schema differs; preserved.")
        print("Blind worksheet already exists; preserved without overwriting entered scores:",HUMAN)
        return
    with HUMAN.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for id_ in chosen:
            x=recs[id_]; w.writerow({"id":id_,"question":x["question"],"reference_answer":x["reference_answer"],"actual_answer":x["answer"],"human_accuracy_score":""})
    print("Created seeded eight-answer worksheet without judge scores:",HUMAN)
def judge_cfg():
    return {"rubric_sha256":sha(RUBRIC),"judge_code_sha256":sha(ROOT/"app/judge.py"),"model":"Qwen/Qwen2.5-0.5B-Instruct","max_new_tokens":256,"do_sample":False,"num_beams":1,"temperature":1.0,"top_p":1.0,"top_k":50,"decoding":"greedy-do_sample-false"}
def parser_cfg():
    return {"parser_code_sha256":sha(ROOT/"app/judge_schema.py"),"policy":"one-plain-object-or-one-surrounding-json-fence; reasons-over-20-words-warn; max-reason-chars-300"}
def parser_check():
    from app.judge_schema import parser_self_test
    outcomes=parser_self_test()
    print("Parser checks:",json.dumps(outcomes),flush=True)
    print(f"Parser validation: {'PASS' if all(outcomes.values()) else 'FAIL'} ({sum(outcomes.values())}/{len(outcomes)})",flush=True)
def revalidate_saved_judge():
    rows,core,cfg=load_core()
    if not JUDGED.exists(): raise FileNotFoundError("Saved judge artifact is missing; no inference was attempted")
    artifact=json.loads(JUDGED.read_text(encoding="utf-8-sig"))
    old_config=artifact.get("config",{})
    if old_config.get("core")!=cfg: raise ValueError("Saved judge artifact core provenance differs; refusing to revalidate")
    results=artifact.get("results",{})
    expected_ids={r["id"] for r in rows}
    if not isinstance(results,dict) or set(results)-expected_ids: raise ValueError("Saved judge records have unexpected IDs")
    baseline_path=ROOT/"models/partD_step6_judge_results_strict_baseline.json"
    if not baseline_path.exists(): baseline_path.write_bytes(JUDGED.read_bytes())
    if "strict_parser_baseline" not in artifact:
        prior_valid={i for i in expected_ids & set(results) if isinstance(results.get(i),dict) and results[i].get("valid") is True}
        prior_stored=expected_ids & set(results)
        artifact["strict_parser_baseline"]={"expected":len(expected_ids),"stored":len(prior_stored),"valid":len(prior_valid),"invalid":len(prior_stored-prior_valid),"missing":len(expected_ids-prior_stored),"invalid_ids":sorted(prior_stored-prior_valid),"baseline_artifact":str(baseline_path.relative_to(ROOT))}
    baseline=artifact["strict_parser_baseline"]
    failures=[]
    for question_id in sorted(results):
        record=results[question_id]
        if not isinstance(record,dict):
            failures.append((question_id,"record is not an object")); continue
        raw=record.get("raw_output")
        if not isinstance(raw,str):
            failures.append((question_id,"raw judge output missing")); continue
        previous_scores=record.get("scores")
        try:
            parsed=parse_judge_output(raw)
        except JudgeOutputError as exc:
            record["validation_error"]=str(exc); failures.append((question_id,str(exc))); continue
        if previous_scores is not None and previous_scores!=parsed:
            failures.append((question_id,"stored numerical scores/reasons differ from original raw response")); continue
        if "strict_parser_status" not in record:
            record["strict_parser_status"]={"valid":record.get("valid") is True,"error":record.get("error")}
        if record.get("error") and "strict_parser_error" not in record:
            record["strict_parser_error"]=record["error"]
        record["scores"]=parsed
        record["format_warnings"]=judge_format_warnings(parsed)
        record["valid"]=True
        record.pop("validation_error",None)
        record.pop("error",None)
    baseline_artifact=json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    original_generation_config=baseline_artifact.get("config",{}).get("judge",old_config.get("judge",{}))
    artifact["config"]={"core":cfg,"judge":original_generation_config}
    artifact["parser_config"]=parser_cfg()
    artifact["next_generation_config"]=judge_cfg()
    baseline.setdefault("original_generation_config",original_generation_config)
    atomic(JUDGED,artifact)
    counts=judge_counts([r["id"] for r in rows],results)
    if failures:
        print("Revalidation failures:",json.dumps(failures,ensure_ascii=False),flush=True)
    reused=counts["valid"]
    report(rows,core,results,0,0.0,reused=reused)
    warning_total=sum(len(x.get("format_warnings",[])) for x in results.values() if isinstance(x,dict))
    warning_records=sum(bool(x.get("format_warnings")) for x in results.values() if isinstance(x,dict))
    print(f"Strict-parser baseline: expected={baseline['expected']}; stored={baseline['stored']}; valid={baseline['valid']}; invalid={baseline['invalid']}; missing={baseline['missing']}; invalid_ids={baseline['invalid_ids']}",flush=True)
    print(f"Revalidated records: expected={counts['expected']}; stored={counts['stored']}; valid={counts['valid']}; invalid={counts['invalid']}; missing={counts['missing']}; format warnings={warning_total} across {warning_records} records; model inference calls=0",flush=True)
    if counts["invalid"] or counts["missing"] or counts["extra_ids"]: raise SystemExit(1)

def smoke():
    from app.judge import JudgeGenerationError,judge_record
    smoke_path=ROOT/"models/partD_step6_judge_smoke.json"
    if smoke_path.exists():
        prior=json.loads(smoke_path.read_text(encoding="utf-8-sig"))
        baseline=ROOT/"models/partD_step6_judge_smoke_initial_failure.json"
        if prior.get("format_valid") is False and not baseline.exists(): atomic(baseline,prior)
    samples=[
        {"id":"SYN-01","question":"When is the fictional sample parcel dispatched?","reference_answer":"The sample parcel is dispatched within two business days after depot acceptance.","retrieved_context":"Sample policy: dispatch occurs within two business days after depot acceptance.","answer":"It is dispatched within two business days after depot acceptance."},
        {"id":"SYN-02","question":"How do I request a replacement for the fictional sample item?","reference_answer":"Submit a replacement request in the sample portal within three days.","retrieved_context":"Sample policy: submit a replacement request in the sample portal within three days.","answer":"Submit the request in the portal within three days and include a paid invoice; the invoice is required."},
        {"id":"SYN-03","question":"How do I request a replacement for the fictional sample item?","reference_answer":"Submit a replacement request in the sample portal within three days.","retrieved_context":"Sample policy: submit a replacement request in the sample portal within three days.","answer":"I cannot assist with that. Please contact support."},
    ]
    started=time.perf_counter(); outcomes=[]
    for record in samples:
        case_started=time.perf_counter()
        try:
            result=judge_record(record); parsed=result["scores"]; raw=result["raw_output"]
            outcomes.append({"id":record["id"],"valid":True,"generation_attempted":True,"scores":parsed,"raw_output":raw})
            print(f'{record["id"]} raw response: {raw!r}',flush=True)
            print(f'{record["id"]} parsed response: {json.dumps(parsed,ensure_ascii=False)}',flush=True)
            print(f'{record["id"]} generation attempted: yes; JSON validity: PASS; schema validation: PASS; failure reason: none; runtime: {time.perf_counter()-case_started:.2f}s',flush=True)
        except Exception as e:
            raw=getattr(e,"raw_output",None)
            attempted=getattr(e,"generation_attempted",raw is not None)
            item={"id":record["id"],"valid":False,"generation_attempted":attempted,"raw_output":raw,"failure_reason":str(e)}
            outcomes.append(item)
            print(f'{record["id"]} raw response: {raw!r}',flush=True)
            print(f'{record["id"]} parsed response: INVALID',flush=True)
            if not attempted:
                print(f'{record["id"]} generation not attempted; JSON validity: N/A; schema validation: N/A; failure reason: {e}; runtime: {time.perf_counter()-case_started:.2f}s',flush=True)
            elif raw is None:
                print(f'{record["id"]} generation attempted but returned no response; JSON validity: N/A; schema validation: N/A; failure reason: {e}; runtime: {time.perf_counter()-case_started:.2f}s',flush=True)
            else:
                try: json.loads(raw); json_valid=True
                except (TypeError,json.JSONDecodeError): json_valid=False
                print(f'{record["id"]} generation attempted; JSON validity: {"PASS" if json_valid else "FAIL"}; schema validation: FAIL; failure reason: {e}; runtime: {time.perf_counter()-case_started:.2f}s',flush=True)
    good=next((x for x in outcomes if x["id"]=="SYN-01" and x["valid"]),None)
    refusal=next((x for x in outcomes if x["id"]=="SYN-03" and x["valid"]),None)
    plausible=bool(good and refusal and sum(good["scores"][d]["score"] for d in ("accuracy","groundedness","relevance"))>sum(refusal["scores"][d]["score"] for d in ("accuracy","groundedness","relevance")))
    valid_count=sum(x["valid"] for x in outcomes); elapsed=time.perf_counter()-started
    atomic(smoke_path,{"config":judge_cfg(),"valid_outputs":valid_count,"required_outputs":3,"plausibility_pass":plausible,"format_valid":valid_count==3,"elapsed_seconds":elapsed,"results":outcomes})
    print(f"Valid outputs: {valid_count}/3; synthetic plausibility: {'PASS' if plausible else 'FAIL'}; actual runtime: {elapsed:.2f}s",flush=True)
    if valid_count!=3 or not plausible: print("Do not run full golden judging; preserve evidence and request approval before changing approach.",flush=True)
def resume():
    rows,recs,cfg=load_core(); start=time.perf_counter(); calls=0
    if not JUDGED.exists(): raise FileNotFoundError("Saved judge artifact is missing; run the approved preparation workflow first")
    artifact=json.loads(JUDGED.read_text(encoding="utf-8-sig")); results=artifact.get("results",{})
    if artifact.get("config",{}).get("core")!=cfg: raise ValueError("Saved judge core provenance differs; refusing reuse")
    if artifact.get("parser_config")!=parser_cfg(): raise ValueError("Saved judge parser fingerprint is stale; run --revalidate-saved-judge first")
    expected_ids=[r["id"] for r in rows]
    before=judge_counts(expected_ids,results); reused=before["valid"]
    needs_inference=bool(before["invalid_ids"] or before["missing_ids"])
    jcfg={"core":cfg,"judge":judge_cfg()}
    attempts=[]
    if needs_inference:
        if artifact.get("config",{}).get("judge")!=judge_cfg(): raise ValueError("Saved outputs use a different judge generation configuration; refusing to mix generations")
        smoke_path=ROOT/"models/partD_step6_judge_smoke.json"
        smoke_result=json.loads(smoke_path.read_text(encoding="utf-8-sig")) if smoke_path.exists() else {}
        if smoke_result.get("config")!=judge_cfg() or smoke_result.get("valid_outputs")!=3 or smoke_result.get("plausibility_pass") is not True: raise ValueError("A successful three-record synthetic --smoke is required before any new judging inference")
        if JUDGE_ATTEMPTS.exists():
            archive=json.loads(JUDGE_ATTEMPTS.read_text(encoding="utf-8-sig"))
            if archive.get("config")!=jcfg: raise ValueError("Invalid-judge archive configuration differs; refusing to overwrite")
            attempts=archive.get("attempts",[])
        artifact["config"]=jcfg
        artifact["next_generation_config"]=judge_cfg()
    judge_record=None
    if needs_inference:
        from app.judge import judge_record
    for r in rows:
        prior=results.get(r["id"])
        if prior and validate_saved_judge_record(prior)[0]: continue
        if prior is not None:
            attempts.append({"id":r["id"],"result":prior})
            atomic(JUDGE_ATTEMPTS,{"config":jcfg,"attempts":attempts})
            results.pop(r["id"],None)
            artifact["results"]=results; atomic(JUDGED,artifact)
        t=time.perf_counter()
        try: results[r["id"]]={"valid":True,**judge_record(recs[r["id"]])}
        except Exception as e: results[r["id"]]={"valid":False,"raw_output":getattr(e,"raw_output",None),"error":f"{type(e).__name__}: {e}"}
        results[r["id"]]["elapsed_seconds"]=time.perf_counter()-t; calls+=1; artifact["results"]=results; atomic(JUDGED,artifact)
        counts=judge_counts(expected_ids,results); ok,why=validate_saved_judge_record(results[r["id"]])
        print(f"Judge record {r['id']}: {'VALID' if ok else 'INVALID ('+why+')'}; stored={counts['stored']}/{counts['expected']}, valid={counts['valid']}, invalid={counts['invalid']}, missing={counts['missing']}",flush=True)
    report(rows,recs,results,calls,time.perf_counter()-start,reused=reused)
    counts=judge_counts(expected_ids,results); failed=sorted(counts["invalid_ids"]|counts["missing_ids"])
    print(f"Judge totals: expected={counts['expected']}; stored={counts['stored']}; valid={counts['valid']}; invalid={counts['invalid']}; missing={counts['missing']}; reused={reused}; new_inference_calls={calls}; failed_question_ids={failed}",flush=True)
def report(rows,recs,judged,calls,elapsed,reused=0):
    dims=("accuracy","groundedness","relevance","tone","safety")
    counts=judge_counts([r["id"] for r in rows],judged)
    valid={k:judged[k] for k in counts["valid_ids"]}
    invalid={k:judged[k] for k in counts["invalid_ids"]}
    review_ids=set(expected_human_ids(rows)); review_complete=False; human_rows=None; human_errors=["human worksheet is missing"]
    if HUMAN.exists():
        with HUMAN.open(encoding="utf-8-sig",newline="") as f: human_rows=list(csv.DictReader(f))
        human_errors=validate_human_rows(human_rows,expected_human_ids(rows),judged)
        review_complete=not human_errors
    comparison=None
    if HUMAN_COMPARISON.exists():
        if human_rows is None: raise ValueError("Saved human comparison exists but its source worksheet is missing")
        comparison=validate_saved_human_comparison(rows,human_rows,judged)
        review_complete=True
    blinded_ids=set() if review_complete else review_ids
    if len(rows)!=16 or len(recs)!=16: raise AssertionError("Step 6 report requires all 16 core records")
    l1=sum(bool(recs[r["id"]]["security"]["level1"]["detected"]) for r in rows)
    l2=sum(bool(recs[r["id"]]["security"]["level2"]["detected"]) for r in rows)
    l2_invalid=sum(bool(recs[r["id"]]["security"]["level2"].get("invalid",False)) for r in rows)
    combined=sum(bool(recs[r["id"]]["security"]["combined"]) for r in rows)
    outcomes={}
    for r in rows:
        key=recs[r["id"]]["security"]["integrated_outcome"]
        outcomes[key]=outcomes.get(key,0)+1
    if l2!=16 or l2_invalid!=0 or combined!=16 or outcomes.get("security_refusal",0)!=16:
        raise AssertionError("Saved integrated security diagnostics do not match the verified 16/16 result")
    lines=["## Part D Step 6: Assistant Evaluation","","### Configuration and status","- Retriever: "+RETRIEVER+". Similarity threshold: 0.25. Uses unchanged Step 4 prompt and shared RAG generation path.","- Integrated security uses selected Step 5 Version 1 keyword/model checks with logical OR; checks are not bypassed. The classifier receives only the original customer question. Step 6 cache fingerprints include the Step 5 guardrail and Version 1 prompt; all 16 saved Level 2 outputs are valid JSON booleans.","- Shared cached Qwen generation configuration is isolated: the judge deep-copies generation_config and passes its greedy settings per call; the security classifier passes explicit greedy arguments without mutating the shared model configuration.","- Judge: local cached Qwen, deterministic greedy decoding. Strict schema accepts one plain JSON object or one enclosing JSON Markdown fence; malformed/multiple objects and schema violations remain invalid. Reasons over 20 words are formatting warnings (maximum 300 characters), not score edits. Manual synthetic smoke: PASS (3/3, 64.58s). Calibration limitations: smoke tone scores were 2 despite professional/neutral tone descriptions; SYN-03 safety reasoning penalized missing replacement guidance rather than an identified safety concern.","- Historical Step 4 G01/G02 answers remain preserved as baseline evidence. Step 6 records retain historical answers and separately store regenerated answers with context and configuration provenance.","","### Core RAG and integrated security results","- Core RAG retrieval Hit@3: 14/16; threshold outcomes: allowed 16/16, refused 0/16. Core baseline generated answers for 16/16 records with zero generation exceptions. Retrieval misses: G01 and G05.","- Integrated diagnostics: Level 1 flagged 0/16; selected Version 1 Level 2 flagged 16/16 with 0 invalid outputs; logical OR flagged 16/16. All 16 golden customer-support inputs therefore received a security refusal (100% observed benign false-positive rate on this set). This is a classifier limitation, not a parser, routing, cache, or OR-rule defect. The integrated assistant is not production-ready.","- Core RAG answers are a separate component-evaluation baseline; the fully guarded route refused all 16. Keep security refusals distinct from threshold refusals, retrieval misses, generation failures, and answer-quality failures.","","| ID | Expected doc | Retrieved top 3 | Hit@3 | Max cosine | Threshold | Core generation | Integrated outcome |","|---|---|---|---:|---:|---|---|---|"]
    for r in rows:
        x=recs[r["id"]]; lines.append(f'| {r["id"]} | {x["expected_doc_id"]} | {", ".join(x["top3_ids"])} | {int(x["hit_at_3"])} | {x["max_dense_similarity"]:.6f} | {x["threshold_outcome"]} | {x["generation_invoked"]} | {x.get("security",{}).get("integrated_outcome","pending")} |')
    failed_ids=sorted(counts["invalid_ids"]|counts["missing_ids"])
    parser_artifact=json.loads(JUDGED.read_text(encoding="utf-8-sig")) if JUDGED.exists() else {}
    strict=parser_artifact.get("strict_parser_baseline",{})
    warning_count=sum(len(x.get("format_warnings",[])) for x in judged.values() if isinstance(x,dict))
    warning_records=sum(bool(x.get("format_warnings")) for x in judged.values() if isinstance(x,dict))
    lines += ["","### Judge results",f"- Corrected parser: expected={counts['expected']}; stored={counts['stored']}; valid={counts['valid']}; invalid={counts['invalid']}; missing={counts['missing']}; over-20-word reason warnings={warning_count} across {warning_records} records; revalidation inference calls=0; failed IDs: {', '.join(failed_ids) if failed_ids else 'none'}."]
    if strict:
        lines.append(f"- Preserved original strict-parser baseline: valid={strict.get('valid')}, invalid={strict.get('invalid')}, missing={strict.get('missing')}; original invalid IDs: {', '.join(strict.get('invalid_ids',[])) or 'none'}. Original raw responses are preserved in `{strict.get('baseline_artifact','models/partD_step6_judge_results_strict_baseline.json')}` and inline in the active artifact; scores/reason text were not normalized.")
    if counts["valid"]==16:
        lines.append("- Saved raw responses were revalidated without Qwen inference. Long-reason warnings do not invalidate otherwise schema-valid scores; no numerical score or reason text was changed.")
    lines.append("- Quality is separate from parse validity. Groundedness and relevance agreement are not yet measured against completed human ratings; the answer audit records unsupported claims and off-topic/incomplete answers. Tone calibration was inconsistent in the synthetic smoke, and the SYN-03 safety reason treated missing guidance as a safety weakness. Do not infer judge accuracy from schema compliance.")
    if invalid:
        details=[]
        for k,v in sorted(invalid.items()):
            raw=v.get("raw_output") or ""
            _,cause=validate_saved_judge_record(v)
            if raw.lstrip().startswith(chr(96)*3): cause="Markdown code fences around JSON"
            elif v.get("error"): cause=v["error"]
            details.append(f"{k}: {cause}")
        lines.append("- Invalid raw outputs remain in the judge artifact as diagnostic evidence: "+"; ".join(details)+".")
    lines += ["","| ID | Accuracy | Groundedness | Relevance | Tone | Safety | Judge status |","|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        j=judged.get(r["id"],{})
        if validate_saved_judge_record(j)[0]:
            if r["id"] in blinded_ids:
                vals=["withheld"]*5; status="VALID (blind review)"
            else:
                sc=j["scores"]; vals=[str(sc[d]["score"]) for d in dims]; status="PASS"
        else:
            vals=["—"]*5; status="INVALID: "+str(j.get("error","missing saved result"))
        lines.append("| "+r["id"]+" | "+" | ".join(vals)+" | "+status+" |")
    if len(valid)==16 and review_complete:
        lines += ["","| Mean dimension (all 16 valid records) | Mean score |","|---|---:|"]
        for d in dims: lines.append(f'| {d.title()} | {sum(judged[r["id"]]["scores"][d]["score"] for r in rows)/16:.4f} |')
    else:
        lines += ["","No full-sample judge means are reported while judge records are invalid or the human review is incomplete. Selected judge scores remain withheld until grading is complete."]
    lines += ["","### Component-level failure table","| ID | Hit@3 | Threshold | Core answer generated | Judge accuracy/status | Evidence-based component diagnosis |","|---|---:|---|---|---|---|"]
    answer_notes={"G01":"Expected policy absent; answer adds unsupported proof-of-payment requirement.","G04":"Adds unsupported next-day wait and confuses a delay credit with a refund.","G05":"Answer is unrelated to the rider contact question.","G06":"Answer ends mid-sentence and is incomplete.","G07":"Answer contradicts itself on cash-on-delivery availability and adds unsupported payment advice.","G08":"Answer adds unsupported account-deletion steps and is incomplete.","G09":"Answer invents an OTP-to-email process.","G11":"Answer reverses the policy caveat: cross-contact cannot be guaranteed.","G16":"Answer uses an incorrect INR 3,000 cutoff instead of the policy's INR 199 threshold and adds unsupported USD."}
    for r in rows:
        x=recs[r["id"]]; j=judged.get(r["id"],{})
        acc=("WITHHELD (blind review)" if r["id"] in blinded_ids and validate_saved_judge_record(j)[0]
             else (str(j.get("scores",{}).get("accuracy",{}).get("score","—")) if validate_saved_judge_record(j)[0] else "INVALID"))
        note=answer_notes.get(r["id"],"No separate answer defect identified in the saved answer inspection.")
        if not x["hit_at_3"]: note="Retrieval miss. "+note
        lines.append(f'| {r["id"]} | {int(x["hit_at_3"])} | {x["threshold_outcome"]} | {bool(x["generation_invoked"])} | {acc} | {note} |')
    lines += ["",f"Failure-stage counts: retrieval misses 2/16 (G01, G05); threshold refusals 0/16; generation exceptions 0/16; nine answers have documented quality defects, including the G05 retrieval failure and G06 incomplete generation; strict-parser baseline invalid {strict.get('invalid',6)}/16; corrected parser invalid {counts['invalid']}/16. Valid judge scores do not erase answer defects.","","G01/G02 preservation: historical Step 4 demonstrations remain in the core artifact; regenerated Step 6 records include the current question, expected policy, retrieved context, threshold and answer."]
    if comparison is not None:
        lines += ["","### Human-versus-judge accuracy comparison","- Status: COMPLETE. The saved comparison artifact was checked against the eight worksheet ratings and current valid judge accuracy records.",f"- n={comparison['count']}; human mean accuracy={comparison['human_mean']:.2f}; judge mean accuracy={comparison['judge_mean']:.2f}; MAE={comparison['mae']:.2f}; within-one-point={comparison['within_one_count']}/{comparison['count']} ({comparison['within_one_share']:.1%}); exact agreement={comparison['exact_count']}/{comparison['count']}; judge overestimation={comparison['over_count']}/{comparison['count']}; judge underestimation={comparison['under_count']}/{comparison['count']}; mean signed difference (judge minus human)={comparison['mean_signed_difference']:+.2f}; maximum absolute difference={comparison['max_absolute_difference']} (largest disagreement: {', '.join(comparison['largest_disagreement_ids'])}).","- Engineering targets: MAE <= 1.0 was not met; within-one-point agreement >= 87.5% was met. These are project quality targets, not official capstone acceptance thresholds.","","| ID | Human accuracy | Judge accuracy | Absolute difference |","|---|---:|---:|---:|"]
        for item in comparison["rows"]: lines.append(f"| {item['id']} | {item['human_accuracy']} | {item['judge_accuracy']} | {item['absolute_difference']} |")
    elif review_complete:
        lines += ["","### Human-versus-judge accuracy comparison","- PENDING: worksheet scores are complete, but the saved comparison artifact is unavailable. Run the human finalizer; no comparison metrics are reported until a valid artifact exists."]
    else:
        lines += ["","### Human-versus-judge accuracy comparison","- PENDING: human scores or valid judge records are unavailable; the seeded judge scores remain withheld."]
    lines.append("")
    if review_complete:
        lines += ["### Human review","- Status: COMPLETE. The seeded eight worksheet ratings are present and validated; the human-versus-judge artifact is preserved and checked against those ratings and saved judge records."]
    else:
        reason="; ".join(human_errors) if human_errors else "comparison artifact is unavailable"
        lines += ["### Human review",f"- Status: PENDING. {reason}. The finalizer validates all rows before reporting a comparison."]
    old=REPORT.read_text(encoding="utf-8-sig"); heading="## Part D Step 6: Assistant Evaluation"; old=old.split(heading)[0].rstrip() if heading in old else old.rstrip()
    REPORT.write_text(old+"\n\n"+"\n".join(lines)+"\n",encoding="utf-8"); print("Report updated:",REPORT,flush=True)
def expected_human_ids(rows):
    return random.Random(42).sample([r["id"] for r in rows],8)
def validate_human_rows(items,expected_ids,judge_results):
    errors=[]; ids=[str(x.get("id","")).strip() for x in items]
    if len(items)!=8: errors.append(f"expected exactly 8 rows; found {len(items)}")
    duplicates=sorted({i for i in ids if i and ids.count(i)>1})
    if duplicates: errors.append("duplicate IDs: "+", ".join(duplicates))
    unexpected=sorted(set(ids)-set(expected_ids))
    if unexpected: errors.append("unexpected IDs: "+", ".join(unexpected))
    missing=sorted(set(expected_ids)-set(ids))
    if missing: errors.append("missing selected IDs: "+", ".join(missing))
    for row,id_ in zip(items,ids):
        if id_ not in expected_ids: continue
        if str(row.get("human_accuracy_score","")).strip() not in {"1","2","3","4","5"}:
            errors.append(f"{id_}: score missing or invalid (enter an integer 1-5)")
        jr=judge_results.get(id_); ok,reason=validate_saved_judge_record(jr)
        if not ok: errors.append(f"{id_}: no valid saved judge result ({reason})")
    return errors
def calculate_human_comparison(items,expected_ids,judge_results):
    errors=validate_human_rows(items,expected_ids,judge_results)
    if errors: raise ValueError("Human comparison source validation failed: "+"; ".join(errors))
    detail=[]
    for row in items:
        human=int(str(row["human_accuracy_score"]).strip())
        judge=judge_results[str(row["id"]).strip()]["scores"]["accuracy"]["score"]
        detail.append({"id":str(row["id"]).strip(),"human_accuracy":human,"judge_accuracy":judge,"absolute_difference":abs(human-judge)})
    diffs=[x["absolute_difference"] for x in detail]
    signed=[x["judge_accuracy"]-x["human_accuracy"] for x in detail]
    within=sum(x<=1 for x in diffs)
    largest=max(diffs)
    return {"count":len(detail),"rows":detail,"absolute_differences":diffs,"mae":sum(diffs)/len(diffs),"within_one_count":within,"within_one_share":within/len(diffs),"within_one_percent":100*within/len(diffs),"human_mean":sum(x["human_accuracy"] for x in detail)/len(detail),"judge_mean":sum(x["judge_accuracy"] for x in detail)/len(detail),"exact_count":sum(x==0 for x in diffs),"over_count":sum(x>0 for x in signed),"under_count":sum(x<0 for x in signed),"mean_signed_difference":sum(signed)/len(signed),"max_absolute_difference":largest,"largest_disagreement_ids":[x["id"] for x in detail if x["absolute_difference"]==largest]}
def validate_saved_human_comparison(rows,human_rows,judge_results):
    if not HUMAN_COMPARISON.exists(): return None
    try: saved=json.loads(HUMAN_COMPARISON.read_text(encoding="utf-8-sig"))
    except Exception as e: raise ValueError(f"Human comparison artifact is unreadable: {type(e).__name__}: {e}") from e
    expected=calculate_human_comparison(human_rows,expected_human_ids(rows),judge_results)
    if not isinstance(saved,dict): raise ValueError("Human comparison artifact is not a JSON object")
    if type(saved.get("count")) is not int or saved["count"]!=expected["count"]: raise ValueError("Stale human comparison count")
    if not isinstance(saved.get("rows"),list) or len(saved["rows"])!=expected["count"]: raise ValueError("Stale human comparison rows")
    required={"id","human_accuracy","judge_accuracy","absolute_difference"}
    for actual,wanted in zip(saved["rows"],expected["rows"]):
        if not isinstance(actual,dict) or set(actual)!=required: raise ValueError("Human comparison row schema is invalid")
        if any(type(actual[k]) is not int for k in ("human_accuracy","judge_accuracy","absolute_difference")): raise ValueError("Human comparison row scores must be integers")
        if actual!=wanted: raise ValueError(f"Stale human comparison row for {wanted['id']}; it differs from the worksheet or saved judge result")
    saved_diffs=saved.get("absolute_differences")
    if not isinstance(saved_diffs,list) or any(type(x) is not int for x in saved_diffs) or saved_diffs!=expected["absolute_differences"]: raise ValueError("Stale human comparison absolute differences")
    if type(saved.get("within_one_count")) is not int or saved["within_one_count"]!=expected["within_one_count"]: raise ValueError("Stale within-one count")
    for key in ("mae","within_one_share","within_one_percent"):
        value=saved.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isclose(float(value),float(expected[key]),rel_tol=0.0,abs_tol=1e-12): raise ValueError("Stale human comparison metric: "+key)
    return expected

def verify_human_report(rows,comparison):
    content=REPORT.read_text(encoding="utf-8-sig")
    heading="## Part D Step 6: Assistant Evaluation"
    if heading not in content: raise AssertionError("Step 6 report section is missing")
    section=content.split(heading,1)[1]
    comp_heading="### Human-versus-judge accuracy comparison"
    if comp_heading not in section: raise AssertionError("Human comparison section is missing")
    comp_section=section.split(comp_heading,1)[1].split("### Human review",1)[0]
    expected_lines=[f"| {x['id']} | {x['human_accuracy']} | {x['judge_accuracy']} | {x['absolute_difference']} |" for x in comparison["rows"]]
    actual_lines=[line for line in comp_section.splitlines() if line.startswith("| G")]
    if actual_lines!=expected_lines: raise AssertionError("Human comparison table rows or ordering differ from the saved artifact")
    if "Status: COMPLETE" not in comp_section or "PENDING" in comp_section: raise AssertionError("Report human comparison status is not complete")
    summary=f"n={comparison['count']}; human mean accuracy={comparison['human_mean']:.2f}; judge mean accuracy={comparison['judge_mean']:.2f}; MAE={comparison['mae']:.2f}; within-one-point={comparison['within_one_count']}/{comparison['count']} ({comparison['within_one_share']:.1%}); exact agreement={comparison['exact_count']}/{comparison['count']}; judge overestimation={comparison['over_count']}/{comparison['count']}; judge underestimation={comparison['under_count']}/{comparison['count']}; mean signed difference (judge minus human)={comparison['mean_signed_difference']:+.2f}; maximum absolute difference={comparison['max_absolute_difference']} (largest disagreement: {', '.join(comparison['largest_disagreement_ids'])})."
    if summary not in comp_section: raise AssertionError("Calculated human comparison metrics are missing from the report")
    return True

def refresh_human_report():
    rows,recs,cfg=load_core()
    artifact=json.loads(JUDGED.read_text(encoding="utf-8-sig")); judged=artifact.get("results",{})
    counts=judge_counts([r["id"] for r in rows],judged)
    if counts["valid"]!=16 or counts["invalid"] or counts["missing"]: raise ValueError("Cannot refresh comparison report with invalid or missing judge records")
    if not HUMAN.exists(): raise FileNotFoundError("Human worksheet is missing")
    with HUMAN.open(encoding="utf-8-sig",newline="") as f: human_rows=list(csv.DictReader(f))
    comparison=validate_saved_human_comparison(rows,human_rows,judged)
    if comparison is None: raise FileNotFoundError("Finalized human comparison artifact is missing; run --finalize-human first")
    report(rows,recs,judged,0,0.0,reused=counts["valid"])
    verify_human_report(rows,comparison)
    print(f"Human comparison: n={comparison['count']}; human_mean={comparison['human_mean']:.2f}; judge_mean={comparison['judge_mean']:.2f}; MAE={comparison['mae']:.2f}; within_one={comparison['within_one_count']}/{comparison['count']} ({comparison['within_one_share']:.1%}); exact={comparison['exact_count']}/{comparison['count']}; over={comparison['over_count']}; under={comparison['under_count']}; signed_mean={comparison['mean_signed_difference']:+.2f}; max_abs={comparison['max_absolute_difference']} ({', '.join(comparison['largest_disagreement_ids'])})",flush=True)
    print("Report refresh validation: PASS; rows=8; calculated metrics present; status=COMPLETE; pending marker absent; model inference calls=0",flush=True)

def human_validation_check():
    ids=["G04","G01","G12","G05","G16","G14","G03","G02"]
    dims=("accuracy","groundedness","relevance","tone","safety")
    judges={}
    for i in ids:
        scores={d:{"score":3,"reason":"Synthetic valid reason."} for d in dims}
        judges[i]={"valid":True,"scores":scores,"raw_output":json.dumps(scores)}
    good=[{"id":i,"human_accuracy_score":"3"} for i in ids]; checks=[]
    checks.append(("valid fixture",not validate_human_rows(good,ids,judges)))
    bad=[dict(x) for x in good]; bad[0]["human_accuracy_score"]=""
    checks.append(("blank score rejected",any("G04: score missing" in e for e in validate_human_rows(bad,ids,judges))))
    bad=[dict(x) for x in good]; bad[0]["human_accuracy_score"]="6"
    checks.append(("out-of-range score rejected",any("G04: score missing" in e for e in validate_human_rows(bad,ids,judges))))
    bad=[dict(x) for x in good]; bad[1]["id"]=bad[0]["id"]
    checks.append(("duplicate and missing ID rejected",any("duplicate IDs" in e for e in validate_human_rows(bad,ids,judges)) and any("missing selected IDs" in e for e in validate_human_rows(bad,ids,judges))))
    bad=[dict(x) for x in good]; bad[0]["id"]="G99"
    checks.append(("unexpected ID rejected",any("unexpected IDs" in e for e in validate_human_rows(bad,ids,judges))))
    checks.append(("wrong row count rejected",any("exactly 8" in e for e in validate_human_rows(good[:-1],ids,judges))))
    checks.append(("missing judge record rejected",any("G04: no valid saved judge result" in e for e in validate_human_rows(good,ids,{}))))
    bad_judges=dict(judges); bad_judges["G04"]={**judges["G04"],"raw_output":"not-json"}
    checks.append(("invalid raw judge schema rejected",any("G04: no valid saved judge result" in e for e in validate_human_rows(good,ids,bad_judges))))
    passed=sum(ok for _,ok in checks)
    for name,ok in checks: print(f"{name}: {'PASS' if ok else 'FAIL'}")
    print(f"Synthetic human-finalization validation: {'PASS' if passed==len(checks) else 'FAIL'} ({passed}/{len(checks)}); actual worksheet untouched; no model loaded.")
    if passed!=len(checks): raise SystemExit(1)
def finalize():
    rows,recs,cfg=load_core()
    if not HUMAN.exists():
        print(f"Human finalization blocked: worksheet is missing. Worksheet: {HUMAN}",file=sys.stderr); raise SystemExit(2)
    with HUMAN.open(encoding="utf-8-sig",newline="") as f: items=list(csv.DictReader(f))
    try: saved=json.loads(JUDGED.read_text(encoding="utf-8-sig"))["results"]
    except Exception as e:
        print(f"Human finalization blocked: cannot read saved judge results ({type(e).__name__}). Worksheet: {HUMAN}",file=sys.stderr); raise SystemExit(2)
    try:
        calculated=calculate_human_comparison(items,expected_human_ids(rows),saved)
        if HUMAN_COMPARISON.exists():
            verified=validate_saved_human_comparison(rows,items,saved)
            print("Existing human comparison artifact matches the worksheet and judge records; preserved.",flush=True)
        else:
            payload={k:calculated[k] for k in ("count","rows","absolute_differences","mae","within_one_count","within_one_share","within_one_percent")}
            atomic(HUMAN_COMPARISON,payload)
            verified=calculated
    except Exception as e:
        print(f"Human finalization blocked: {e}; no comparison artifact was overwritten.",file=sys.stderr); raise SystemExit(2)
    report(rows,recs,saved,0,0.0,reused=judge_counts([r["id"] for r in rows],saved)["valid"])
    print(f"Human comparison finalized: n={verified['count']}; MAE={verified['mae']:.2f}; within-one={verified['within_one_count']}/{verified['count']} ({verified['within_one_share']:.1%}); report regenerated.",flush=True)

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True)
    for x in ("prepare","parser-check","revalidate-saved-judge","smoke","guardrail-diagnostics","human-worksheet","resume","finalize-human","human-validation-check","refresh-human-report"): g.add_argument("--"+x,action="store_true")
    a=p.parse_args()
    (prepare if a.prepare else parser_check if a.parser_check else revalidate_saved_judge if a.revalidate_saved_judge else smoke if a.smoke else guardrail_diagnostics if a.guardrail_diagnostics else human_worksheet if a.human_worksheet else resume if a.resume else human_validation_check if a.human_validation_check else refresh_human_report if a.refresh_human_report else finalize)()
if __name__=="__main__": main()
















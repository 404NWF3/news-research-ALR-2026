"""Local plan-1 validation and packaging. Run after both independent readbacks and VM cleanup."""
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/"plan1"
MODELS=("ATT","CROWN")
KEYS=("auc","mrr","ndcg5","ndcg10")
ORIGINAL="98928127d24b681e08006bb022b85ff9e97f66bb12d3b61ad1d6944a17f5b78b"


def read(path):
    return json.loads(path.read_text())


def save(path, info):
    tmp=path.with_suffix(path.suffix+".pending")
    tmp.write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def check_hooks(path, name, split):
    rows=read(path/"runtime_hooks.json")
    assert rows==[json.loads(line) for line in (path/"runtime.jsonl").read_text().splitlines()]
    counts=dict(train=split["train_samples"],dev=split["dev_candidates"],test=split["test_candidates"])
    want={(phase,b) for phase,n in counts.items() for b in (16,n%16)}
    assert len(rows)==len(want) and {(r["phase"],r["B"]) for r in rows}==want
    for row in rows:
        b,c=row["B"],row["C"]
        assert row["variant"]==name and row["seed"]==0 and row["training"]==(row["phase"]=="train")
        assert len(row["valid_history_lengths"])==b and all(0<=h<=50 for h in row["valid_history_lengths"])
        assert row["scores"]==[b,c] and c==(5 if row["training"] else 1) and row["user_output"]==[b,c,900]
        calls=row["news_calls"]
        assert [v["site"] for v in calls]==["candidate","history"]
        for call,width in zip(calls,(c,50),strict=True):
            assert call["output"]==[b,width,900] and call["L_cat_shape"]==[]
            assert isclose(call["L_cat"]*.3,call["weighted"],abs_tol=2e-6)
        if row["training"]:
            t=row["trainer"]
            assert t["shape"]==[] and t["source"]=="history" and t["additions"]==1
            assert t["auxiliary"]==calls[1]["weighted"]
            assert isclose(t["primary"]+t["auxiliary"],t["total"],abs_tol=1e-5)
        if name=="CROWN":
            graph=row["graph"]
            assert graph["edge_index"]==[2,b*50] and graph["input"]==graph["output"]==[b,66,900]
            assert graph["source_range"]==[0,b-1] and graph["target_range"]==[0,49]
        else:
            assert "graph" not in row
    return rows


def check_fit(name, split):
    path=ROOT/name/"seed_0"
    cfg=read(path/"config.json")
    assert cfg["shared_cache_sha256"]==sha(ROOT/"cache.json") and not cfg["skip_positive_rows_without_negatives"]
    expected=dict(read(ROOT/"cache.json")["config"],user_encoder=name,epoch=6,early_stopping_epoch=2)
    assert cfg["effective"]==expected
    run=read(path/"execution.json")
    assert run["precision"]=="fp16" and run["independent_dropout"] and run["eval_cache"] and not run["benchmark"]
    trajectory=read(path/"trajectory.json")
    assert trajectory["dev_criterion"]=="auc" and trajectory["tie"]=="last"
    test=read(path/"test.json")
    epochs=read(path/"epochs.json")
    n=len(epochs)
    best=max(range(1,n+1), key=lambda e:(epochs[e-1]["validation"]["auc"],e))
    assert best==test["best_epoch"]==trajectory["best_epoch"] and n==test["epochs"]==min(best+2,6)
    assert sha(path/"best.pt")==trajectory["checkpoint_sha256"]
    assert all(v["epoch"]==i+1 for i,v in enumerate(epochs))
    assert all(trajectory["validation"][k]==[rec["validation"][k] for rec in epochs] for k in KEYS)
    parity=[json.loads(line) for line in (path/"cache_parity.jsonl").read_text().splitlines()]
    assert [r["mode"] for r in parity]==["dev"]*n+["test"]
    for row,m in zip(parity,[x["validation"] for x in epochs]+[test["metrics"]],strict=True):
        assert row["rows"]==split[row["mode"]+"_candidates"] and row["max_abs_logit_error"]<1e-5
        assert row["compared_batches"]["1"]==row["compared_batches"]["50"]>0
        assert row["metrics"]==[m[k] for k in KEYS]
    scaler=read(path/"scaler.json")
    assert scaler["cumulative_skips"]==epochs[-1]["skipped_updates"]
    assert scaler["adam_steps"]==epochs[-1]["cumulative_adam_steps"]==14044*n-scaler["cumulative_skips"]
    if name=="ATT":
        assert epochs[0]["cumulative_adam_steps"]==14036 and epochs[0]["skipped_updates"]==8
    hooks=check_hooks(path,name,split)
    final=read(ROOT/"recovery"/(name+"_0.json"))
    assert (final["epoch"],final["step"])==(n,14044)
    assert sha(ROOT/"recovery"/(name+"_0.pt"))==final["sha256"]
    info=dict(**test,precision=run,trajectory=trajectory,validation=epochs,grad_scaler=scaler,
              max_abs_fp32_logit_error=max(x["max_abs_logit_error"] for x in parity),
              dev_comparisons=sum(x["compared_batches"]["1"]*16 for x in parity[:-1]),
              test_comparisons=parity[-1]["compared_batches"]["1"]*16,
              recovery=final,hook_observations=len(hooks),
              hashes={p.name:sha(p) for p in sorted(path.iterdir()) if p.is_file()})
    return info,hooks


def report():
    assert __debug__ and sha(PLAN/"initial/ATT_0.pt")==ORIGINAL
    split=read(ROOT/"split_manifest.json")
    assert split["split_calls"]==1 and split["split_seed"]==0 and split["disjoint"] and split["union_verified"]
    assert split["counts"]=={"train":149116,"dev":7849,"test":73152}
    assert split["test_candidates"]==2740998 and split["dev_candidates"]==289007
    summary=read(ROOT/"summary_table_a.json")
    verification=read(PLAN/"readback.json")
    assert verification["max_abs_error"]==0 and verification["exact_match"]
    bs=summary["bootstrap"]
    assert bs["draws"]==10000 and bs["seed"]==20261226
    diagnostic=read(ROOT/"history_length_diagnostic.json")
    hist=diagnostic["rows"]
    assert [r["history_group"] for r in hist]==["0","1-5","6-20","21-49","50",">50"]
    assert sum(r["impressions"] for r in hist)==73152 and isclose(sum(r["share"] for r in hist),1)
    for file,info in (("summary_table_a",summary),("history_length_diagnostic",diagnostic)):
        with (ROOT/(file+".csv")).open(newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) if v is not None else "" for k,v in r.items()} for r in info["rows"]]
    fits={}
    hooks=[]
    for model in MODELS:
        info,trace=check_fit(model,split)
        fits[model]=info
        hooks.extend(trace)
        assert info["metrics"]==verification["models"][model]["recomputed_metrics"]==summary["models"][model]["metrics"]
    assert len(summary["rows"])==12
    for row in summary["rows"]:
        model,k=row["model_or_contrast"],row["metric"]
        ref=verification["crown_minus_att"][k] if model=="CROWN-ATT" else fits[model]["metrics"][k]
        assert isclose(row["repro"],ref,abs_tol=1e-12)
        assert isclose(sum(h["impressions"]*h[model+"_"+k] for h in hist)/73152,ref,abs_tol=1e-12)
        if model=="CROWN-ATT":
            assert row["ci_lower"]<=row["ci_upper"]
    sessions=[]
    for folder in sorted((PLAN/"logs").glob("vm*")):
        hw=read(folder/"hardware.json")
        assert hw["stopped"] and hw["end_utc_seconds"]>=hw["start_utc_seconds"]
        hw["seconds"]=hw["end_utc_seconds"]-hw["start_utc_seconds"]
        hw["estimated_cu"]=hw["seconds"]*hw["cu_per_hour"]/3600
        if (folder/"rebuild.json").exists():
            proof=read(folder/"rebuild.json")
            assert proof["semantics"]==read(ROOT/"semantic_sha256.json") and not proof["differences"]
            assert len(proof["semantics"])==15 and not proof["extra_split_calls"]
            hw["rebuild"]=str((folder/"rebuild.json").relative_to(ROOT))
        sessions.append(hw)
    assert sessions and any("rebuild" in x for x in sessions)
    checkpoints=[json.loads(x) for x in (ROOT/"recovery/plan1_snapshots.jsonl").read_text().splitlines()]
    coverage={}
    for label,fit in fits.items():
        expected={(e,s) for e in range(2 if label=="ATT" else 1,fit["epochs"]+1)
                  for s in [*range(1500,14045,1500),14044]}
        seen={(x["epoch"],x["step"]) for x in checkpoints if x["variant"]==label}
        coverage[label]=dict(expected=len(expected),verified=len(expected&seen),missing=sorted(expected-seen))
    assert all(not item["missing"] for item in coverage.values())
    (ROOT/"runtime_hooks.jsonl").write_text("".join(json.dumps(row)+"\n" for row in hooks))
    prior=read(PLAN/"initial/ATT_0.json")
    budget=dict(sessions=sessions,estimated_colab_cu_this_dispatch=sum(s["estimated_cu"] for s in sessions),
                vm_wall_seconds_this_dispatch=sum(s["seconds"] for s in sessions),
                elapsed_fit_seconds_including_prior=sum(f["seconds"] for f in fits.values()),
                inherited_ATT_seconds=prior["elapsed"],inherited_ATT_estimated_cu=prior["elapsed"]*1.32/3600,
                method="Estimated allocated VM time multiplied by reported hourly CU rate. Account balance can include other jobs. Per-fit seconds include inherited ATT training.")
    budget["duration_note"]=("For VMs 1 and 2, intervals end at the last successful progress sync. Shutdown happened "
        "during monitoring gaps. Account balance changes may include other assignments. "
        "Only the observed intervals times each VM rate are attributed here. Exact billed units are unavailable.")
    budget["elapsed_dispatch_wall_seconds"]=sessions[-1]["end_utc_seconds"]-sessions[0]["start_utc_seconds"]
    budget["account_balance_change_before_vm2"]=23.77
    budget["account_balance_change_before_vm3"]=1.93
    budget["observed_intervals_only"]=True
    recoveries=[]
    assert "Validation begin 1 new train batches 0" in (ROOT/"ATT/seed_0/train.log").read_text()
    for folder in sorted((PLAN/"logs").glob("vm*")):
        if not (folder/"choice.json").is_file():
            continue
        state=read(folder/"choice.json")["resume"]
        recoveries.append(dict(session=folder.name,**state))
        assert state["precision"]=="fp16" and state["seed"]==0
        if state["variant"]=="CROWN":
            assert any(s["sha256"]==state["sha256"] for s in checkpoints)
        elif state["variant"]=="ATT":
            assert state["sha256"]==ORIGINAL
        archived=read(folder/"runner_sha256.json")
        for fn,h in archived.items():
            version=folder/fn if (folder/fn).exists() else PLAN/"code"/fn
            assert sha(version)==h
    findings=dict(auxiliary="History overwrites candidate category loss. Trainer adds the history term once.",
        graph="CROWN edge index [2, B*50] with source 0..B-1, target 0..49 in 66-node tensors.",
        padding="The 50-slot softmax is unmasked. Length comparisons alone cannot isolate a causal padding effect.",
        complete_first_tail=True,observations=len(hooks))
    result=dict(route="R",plan=1,scope="ATT and CROWN (Hybrid) paired seed 0 only",seeds=[0],
        status="complete",commit=split["commit"],split=split["counts"],split_sha256=sha(ROOT/"split_manifest.json"),
        cache_fingerprints=read(ROOT/"semantic_sha256.json"),resume=prior,
        optimization=dict(max_epoch=6,patience=2,criterion="auc",tie="last",batch_size=16,lr=.00005,
              optimizer="Adam",clip=4,weight_decay=0,dropout=.2,training="FP16 AMP + GradScaler, independent slots",
              evaluation="FP32 static news cache, sampled full forward comparisons"),
        runs=fits,verified_resume_points=recoveries,paired=summary["primary"],table_a=summary["rows"],bootstrap=bs,
        readback=verification,hooks=findings,checkpoint_coverage=coverage,resources=budget,
        limits="One paired training seed with an abbreviated stopping budget. Bootstrap uncertainty is conditional on this pair.",
        artifacts={str(f.relative_to(ROOT)):sha(f) for f in [PLAN/"readback.json",ROOT/"runtime_hooks.jsonl",
            ROOT/"summary_table_a.csv",ROOT/"summary_table_a.json",ROOT/"history_length_diagnostic.csv",
            ROOT/"history_length_diagnostic.json",ROOT/"recovery/plan1_snapshots.jsonl"]})
    for f in ("env_and_patches.json","split_manifest.json","split_keys.csv","test_truth.txt.gz","crown_phase2.patch",
              "semantic_sha256.json","cache.json","source.json","plan1/logs/vm3/final_sessions.log"):
        result["artifacts"][f]=sha(ROOT/f)
    save(ROOT/"plan1_summary.json",result)
    save(ROOT/"manifest.json",dict(route="R",plan=1,status="complete",commit=split["commit"],runs=fits,
        pending=[],table_a_complete=True,initial_state="plan1/initial/manifest.json",
        full_five_seed_reproduction=False,plan1_summary_sha256=sha(ROOT/"plan1_summary.json"),artifacts=result["artifacts"]))
    save(ROOT/"progress.json",dict(route="R",scope=result["scope"],requested_tests=2,
        verified_test_count=2,all_requested_tests_verified=True,pending=[],verified_tests=fits))
    notes=["Plan 1 paired seed 0. Single-GPU Colab. Prior pause retained in pause.json and plan1/initial/.",
        "PASS exact ATT epoch 1 resume at 14044 batches, 14036 optimizer steps, first action validation.",
        "PASS unchanged seed 0 split 149116 / 7849 / 73152 and all 15 decoded cache digests.",
        "PASS FP16 AMP, independent dropout, Adam, batch 16, lr 5e-5, max 6, patience 2, validation AUC (latest tie).",
        "PASS 73152 test impressions and 2740998 candidates per model. Independent readback max absolute error 0.0.",
        "PASS ordered keys, labels, FP32 raw scores and stable ranks. Legacy fsum residuals listed separately in plan1/readback.json.",
        "PASS first and tail training, validation and test hooks.",findings["auxiliary"],findings["graph"],findings["padding"]]
    for model,fit in fits.items():
        notes.append(f'{model} best {fit["best_epoch"]}/{fit["epochs"]} on {fit["device"]}, {fit["seconds"]:.2f}s, {fit["grad_scaler"]["cumulative_skips"]} skips, eval max logit discrepancy {fit["max_abs_fp32_logit_error"]:.10g}.')
        notes.append(json.dumps(fit["metrics"]))
    notes.extend(["Paired nDCG@10 "+json.dumps(summary["primary"]),
        "PASS 10000 paired reader-cluster bootstrap replicates at seed 20261226, 6 original history lengths.",
        "Synced checkpoints "+json.dumps(coverage),
        f'Observed Colab session intervals total {budget["vm_wall_seconds_this_dispatch"]}s, estimated {budget["estimated_colab_cu_this_dispatch"]:.4f} CU for this continuation.',
        budget["duration_note"],
        "First ATT validation attempt was discarded before any fresh training. Cached scoring then bound before compiling recovery.",
        "First VM was reclaimed during Hybrid. The next Colab VM restored the last verified state at epoch 3 batch 12000.",
        "The second session was lost. Restored Hybrid at epoch 4 batch 6000 on an independent Colab VM.",
        "PASS all task-owned sessions inactive.", result["limits"]])
    (ROOT/"verification.txt").write_text("\n".join(notes)+"\n")
    print("\n".join(notes))


if __name__=="__main__":
    report()

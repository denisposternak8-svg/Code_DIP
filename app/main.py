"""Portable patent experiment runner and local results viewer."""
import argparse
import hashlib
import json
import os
import subprocess
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results"
HTML_PATH = ROOT / "app/index.html"
PORT = 8770
MODEL_PORT = 8771
TESTS = ("v20", "v20.1")
LOCK = threading.Lock()
STATE = {"test": None, "stage": "Готово", "patent": None, "started": None}
SERVER = None
STOP = threading.Event()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    for _ in range(12):
        try:
            temp.replace(path)
            return
        except PermissionError:
            time.sleep(.5)
    raise RuntimeError("Не удалось сохранить " + str(path))


def state(**values):
    with LOCK:
        STATE.update(values)


def labels(row, mapping):
    return [{"name": e["name"], "number": e["number"],
             "id": e.get("unified_id") if "unified_id" in e else mapping.get((row["patent"],e["number"])),
             "role":e.get("role"), "evidence":e.get("evidence")} for e in row["expert"]]


def plan_path(test):
    return ROOT/"data"/({"v21":"v20","v21.1":"v20.1","v22-rag":"v20","v22-direct":"v20"}.get(test,test)+".json")

def summary(test):
    from pipeline import expert_mapping
    plan = read(plan_path(test))
    mapping = expert_mapping()
    folder = RESULT_ROOT/test
    items=[]
    with LOCK:
        current=dict(STATE)
    for index,row in enumerate(plan,1):
        path=folder/(row["patent"]+".json")
        data=read(path) if path.exists() else None
        expected=labels(row,mapping)
        found=[]
        if data:
            for result in data.get("results",[]):
                item=result["item"]
                found.append(dict(id=item["id"],name=item["name"],status=result["status"],
                                  proposed_id=result.get("proposed_id"),
                                  roles=sorted({w["role"] for w in result.get("witnesses",[])})))
        present={f["proposed_id"] for f in found if f["proposed_id"]}
        matches=[e for e in expected if e["id"] and e["id"] in present]
        raw_ids=set(data.get("selected_ids",[])) if data else set()
        raw_matches=[e for e in expected if e["id"] and e["id"] in raw_ids]
        candidate_ids=set(data.get("candidate_ids",[])) if data else set()
        candidate_matches=[e for e in expected if e["id"] and e["id"] in candidate_ids]
        active=current["test"]==test and current["patent"]==row["patent"] and not data
        items.append(dict(index=index,patent=row["patent"],title=row.get("title",""),
                          expert=expected,found=found,matches=matches,raw_matches=raw_matches,candidate_matches=candidate_matches,accepted_count=len(present),raw_count=len(raw_ids),finished=bool(data),
                          error=data.get("error") if data else None,
                          seconds=data.get("total_seconds") if data else None, model_seconds=data.get("model_seconds") if data else None, search_seconds=data.get("search_seconds") if data else None, chunk_count=data.get("chunk_count") if data else None,active=active,
                          started=current["started"] if active else None))
    return dict(test=test,total=len(items),done=sum(i["finished"] for i in items),
                errors=sum(bool(i["error"]) for i in items),
                seconds=round(sum(i["seconds"] or 0 for i in items),2),
                matched=sum(len(i["matches"]) for i in items),accepted_total=sum(i["accepted_count"] for i in items),raw_total=sum(i["raw_count"] for i in items),raw_matched=sum(len(i["raw_matches"]) for i in items),candidate_matched=sum(len(i["candidate_matches"]) for i in items),
                target=sum(sum(bool(e["id"]) for e in i["expert"]) for i in items if i["finished"]),
                state=current,items=items,model=current.get("model",""))


def start_engine(folder):
    global SERVER
    engine=ROOT/"runtime/cuda/llama-server.exe"
    if not engine.exists():
        raise RuntimeError("CUDA-движок отсутствует в комплекте. Проверьте папку runtime/cuda.")
    model=ROOT/"models/Bonsai-2-27B.gguf"
    if not model.exists():
        raise RuntimeError("Файл модели отсутствует в папке models.")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", MODEL_PORT))
    # Retry only startup failures with fewer GPU layers on constrained VRAM.
    for layers in (99, 24, 16):
        state(stage=f"Загрузка 27B · GPU layers {layers}")
        with (folder/"server.log").open("a",encoding="utf8") as log:
            SERVER=subprocess.Popen([str(engine),"-m",str(model),"--alias","bonsai-2-27b",
                "--host","127.0.0.1","--port",str(MODEL_PORT),"-c","8192",
                "-t",str(min(8,os.cpu_count() or 4)),"-ngl",str(layers),"--parallel","1"],
                cwd=engine.parent,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(180):
            if STOP.is_set() or SERVER.poll() is not None:
                break
            try:
                with urlopen(f"http://127.0.0.1:{MODEL_PORT}/health",timeout=2):
                    return layers
            except OSError:
                time.sleep(1)
        if SERVER.poll() is None:
            SERVER.terminate()
            SERVER.wait()
        if STOP.is_set():
            raise RuntimeError("Остановлено")
    raise RuntimeError("Не удалось запустить CUDA. Сведения в results/"+folder.name+"/server.log")


def worker(test):
    global SERVER
    folder=RESULT_ROOT/test
    folder.mkdir(parents=True,exist_ok=True)
    try:
        os.environ["HF_HUB_OFFLINE"]=os.environ["TRANSFORMERS_OFFLINE"]="1"
        state(test=test,stage="Загрузка поискового индекса",patent=None,started=None)
        plan = read(plan_path(test))
        if all((folder/(row["patent"]+".json")).exists() and "error" not in read(folder/(row["patent"]+".json")) for row in plan):
            state(stage="Прогон завершён",patent=None,started=None)
            return
        from pipeline import request_for
        from unified import UnifiedRetriever, validate, deduplicate
        import torch
        torch.set_num_threads(2)
        retriever=UnifiedRetriever(str(ROOT/"runtime/e5"))
        if STOP.is_set():
            state(stage="Остановлено")
            return
        layers=start_engine(folder)
        write(folder/"configuration.json",dict(model="Bonsai 2 27B PQ2_0",gpu_layers=layers,
            context=8192,temperature=0,seed=42,model_bytes=(ROOT/"models/Bonsai-2-27B.gguf").stat().st_size,
            catalog_sha256=hashlib.sha256((ROOT/"data/catalog.json").read_bytes()).hexdigest(),
            plan_sha256=hashlib.sha256((plan_path(test)).read_bytes()).hexdigest()))
        for row in read(plan_path(test)):
            if STOP.is_set():
                break
            pid=row["patent"]
            path=folder/(pid+".json")
            if path.exists() and "error" not in read(path):
                continue
            state(stage="Обработка",patent=pid,started=time.time())
            start=time.monotonic()
            source=row["source"]
            cards=retriever.candidates(source)
            request=request_for(source,cards)
            record=dict(patent=pid,request=request,model="Bonsai 2 27B PQ2_0",
                        gpu_layers=layers,search_seconds=time.monotonic()-start)
            try:
                with urlopen(Request(f"http://127.0.0.1:{MODEL_PORT}/v1/chat/completions",
                    data=json.dumps(request).encode(),headers={"Content-Type":"application/json"}),timeout=900) as res:
                    record["raw"]=json.load(res)
                choice=record["raw"]["choices"][0]
                if choice["finish_reason"]!="stop":
                    raise ValueError("Незавершённый ответ: "+str(choice["finish_reason"]))
                items=json.loads(choice["message"]["content"])["findings"]
                record["results"]=deduplicate([validate(i,source,cards) for i in items],cards)
            except Exception as exc:
                record["error"]=str(exc)
            record["total_seconds"]=round(time.monotonic()-start,2)
            write(path,record)
            if SERVER.poll() is not None:
                raise RuntimeError("Движок модели завершился. Прогон можно возобновить повторным запуском.")
        state(stage="Остановлено" if STOP.is_set() else "Прогон завершён",patent=None,started=None)
    except Exception as exc:
        state(stage="Ошибка",error=str(exc),patent=None,started=None)
    finally:
        if SERVER is not None and SERVER.poll() is None:
            SERVER.terminate()
            SERVER.wait()
        write(folder/"status.json",dict(STATE))


class Handler(BaseHTTPRequestHandler):
    def respond(self,data,media="application/json; charset=utf-8",status=200):
        raw=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",media)
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        route=self.path.split("?")[0]
        if route=="/":
            self.respond(HTML_PATH.read_bytes(),"text/html; charset=utf-8")
        elif route.startswith("/api/summary/") and route.split("/")[-1] in TESTS:
            self.respond(summary(route.split("/")[-1]))
        elif route.startswith("/api/patent/"):
            parts=route.split("/")
            if len(parts)!=5 or parts[3] not in TESTS:
                self.respond({"error":"Не найдено"},status=404)
                return
            test,pid=parts[3:]
            row=next((r for r in read(plan_path(test)) if r["patent"]==pid),None)
            if row is None:
                self.respond({"error":"Не найдено"},status=404)
                return
            path=RESULT_ROOT/test/(pid+".json")
            self.respond(dict(plan=row,protocol=read(path) if path.exists() else None))
        else:
            self.respond({"error":"Не найдено"},status=404)

    def do_POST(self):
        if self.path=="/api/stop":
            STOP.set()
            self.respond({"status":"Остановится после текущего патента"})
        else:
            self.respond({"error":"Не найдено"},status=404)

    def log_message(self,*args):
        pass


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("test",choices=(*TESTS,"view"))
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",PORT),Handler)
    task=None
    if args.test!="view":
        task=threading.Thread(target=worker,args=(args.test,))
        task.start()
    url=f"http://127.0.0.1:{PORT}/?test={args.test if args.test!='view' else 'v20'}"
    print(url,flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        STOP.set()
    finally:
        server.server_close()
        if task:
            task.join()


if __name__=="__main__":
    main()






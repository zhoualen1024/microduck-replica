"""Loopback-only CPU teacher console for the adjacent Microduck training project."""
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "training"
RUNS = ROOT / "logs/rsl_rl/microduck_hd1910_residual"
CACHE = ROOT / "logs/teacher-console"
PORT = 8094
HOST = f"127.0.0.1:{PORT}"
TOKEN = secrets.token_hex(24)
LOCK = threading.RLock()
DRILLS = ("dribble", "shot", "combined")
LIMITS = dict(count=(4, 128), iterations=(1, 10000), interval=(1, 500),
              lr=(.00001, .01), ball_tracking=(0, 50), ball_control=(0, 20),
              upright=(.1, 10),
              effort=(0, .1), shot=(0, 50))
ENV = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1",
           WANDB_MODE="disabled", WARP_CACHE_PATH=str(CACHE / "warp"))
TASK = "Mjlab-Dribble-Flat-MicroDuck-HD1910"
job = None


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def validate(data):
    out = {}
    for key, (lo, hi) in LIMITS.items():
        v = data.get(key)
        if type(v) not in (float, int) or not lo <= v <= hi:
            raise ValueError(f"{key} 范围为 {lo} 到 {hi}")
        if key in ("count", "iterations", "interval") and type(v) is not int:
            raise ValueError("轮数、保存间隔和并行环境数必须是整数")
        out[key] = v
    if data.get("drill") not in DRILLS:
        raise ValueError("请选择训练任务")
    out.update(rewardVersion=2, drill=data["drill"], name=str(data.get("name", "")).strip()[:36] or "教师训练")
    return out


def run_path(key):
    if not re.fullmatch(r"\d{8}_\d{6}(?:_\d{6})?", key):
        raise ValueError("无效训练记录")
    path = RUNS / key
    if not path.is_dir() or path.is_symlink():
        raise ValueError("找不到训练记录")
    return path


def checkpoint(key):
    run, num = key.split(":")
    if not num.isdigit():
        raise ValueError("无效检查点")
    pt = run_path(run) / f"model_{int(num)}.pt"
    if not pt.is_file() or pt.is_symlink():
        raise ValueError("检查点不存在")
    return pt


def checkpoints(folder):
    return sorted(int(p.stem[6:]) for p in folder.glob("model_*.pt")
                  if p.stem[6:].isdigit() and p.stat().st_size)


def history():
    result = []
    for folder in sorted(RUNS.glob("20*"), reverse=True):
        if not folder.is_dir() or folder.is_symlink():
            continue
        nums = checkpoints(folder)
        config = read_json(folder / "studio.json")
        if not nums and not config:
            continue
        name = config.get("name") or {239: "连续触球教师", 159: "跟球教师", 63: "基础残差教师"}.get(nums[-1], "短试跑")
        result.append(dict(id=folder.name, name=name, nums=nums, config=config,
                           report=read_json(folder / "evaluation.json")))
    return result


def curve(path):
    if not path.exists():
        return [], ""
    text = re.sub(r"\x1b\[[0-9;]*m", "", path.read_text(errors="replace"))
    points, totals = [], [0, 0, 0]
    keys = {"Mean reward": "reward", "Steps per second": "speed",
            "Episode_Reward/ball_tracking": "tracking", "Episode_Reward/ball_control": "control"}
    for line in text.splitlines():
        if line.startswith("EPISODES "):
            totals = [a+b for a, b in zip(totals, map(int, line.split()[1:]))]
        m = re.search(r"Learning iteration (\d+)/(\d+)", line)
        if m:
            n, touched, fell = totals
            points.append(dict(i=int(m[1])+1, total=int(m[2]), episodes=n,
                               touch=touched/n if n else None, fall=fell/n if n else None))
        k, _, v = line.strip().partition(":")
        if points and k in keys and re.fullmatch(r"-?\d+(?:\.\d+)?", v.strip()):
            points[-1][keys[k]] = float(v)
    return points, text[-2200:]


def summary(path, seconds=3):
    with np.load(path) as d:
        n = len(d["touches"])
        control = d["controlled_progress"] if "controlled_progress" in d else None
        return dict(n=n, tracking=round(float(d["tracking"].mean()), 5),
                    cm=round(float(d["progress"].mean()) * 100, 2),
                    survived=int((d["duration"] >= seconds - .01).sum()),
                    meter=int((control >= 1.).sum()) if control is not None else None,
                    controlledCm=round(float(control.mean()) * 100, 2) if control is not None else None,
                    touch=int((d["touches"] > 0).sum()), repeat=int((d["touches"] > 1).sum()),
                    shots=int(d["shots"].sum()) if "shots" in d else None)


def model_path(key):
    return CACHE / (key.replace(":", "-") + ".onnx")


class Job:
    def __init__(self, kind, data):
        self.kind, self.data = kind, data
        self.id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder = RUNS / self.id if kind == "train" else CACHE / self.id
        self.folder.mkdir(parents=True)
        self.log = self.folder / "console.log"
        self.status, self.phase = "running", "准备中"
        self.proc = None
        self.result = {}
        self.cancelled = False

    def control(self, action):
        with LOCK:
            if action == "stop":
                self.cancelled = True
                if self.proc and self.proc.poll() is None:
                    if self.status == "paused":
                        os.killpg(self.proc.pid, signal.SIGCONT)
                    os.killpg(self.proc.pid, signal.SIGTERM)
                self.status = "stopping"
            elif self.proc and self.proc.poll() is None:
                pause = action == "pause"
                os.killpg(self.proc.pid, signal.SIGSTOP if pause else signal.SIGCONT)
                self.status = "paused" if pause else "running"
            else:
                raise ValueError("正在切换阶段，请稍后重试")

    def execute(self, phase, script, *args):
        with self.log.open("a") as log:
            with LOCK:
                if self.cancelled:
                    raise InterruptedError()
                self.phase = phase
                self.proc = subprocess.Popen([sys.executable, "-u", "scripts/"+script, *map(str, args)],
                    cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            rc = self.proc.wait()
            if self.cancelled:
                raise InterruptedError()
            if rc:
                raise RuntimeError(f"{phase}失败，请检查日志")

    def export(self, key):
        if key == "base":
            return key
        pt = checkpoint(key)
        model = model_path(key)
        if not model.exists() or model.stat().st_mtime < pt.stat().st_mtime:
            temp = self.folder / "export.onnx"
            self.execute("导出 ONNX", "export.py", TASK, "--num-envs", 1,
                         "--checkpoint-file", pt, "--onnx-file", temp)
            temp.replace(model)
        return model

    def evaluate(self, key, drill, count, seed, seconds):
        suffix = "" if seconds == 3 else f"_{seconds}s"
        file = CACHE / f"{key.replace(':','-')}_{drill}_{count}_{seed}{suffix}_v2.npz"
        if not file.exists():
            model = self.export(key)
            temp = self.folder / "eval.npz"
            self.execute("固定开局评估", "eval_dribble.py", "--walk", model, temp,
                         "--drill", drill, "--count", count, "--seed", seed, "--steps", seconds * 50)
            temp.replace(file)
        return file

    def run(self):
        try:
            data = self.data
            key = data.get("key")
            if self.kind == "train":
                args = ["--studio", self.folder / "studio.json",
                        "--count", data["count"], "--iterations", data["iterations"]]
                if key:
                    args += ["--resume", checkpoint(key)]
                atomic(self.folder / "studio.json", data)
                self.execute("PPO 训练", "train_dribble_residual.py", *args)
                key = self.id + ":" + str(checkpoints(self.folder)[-1])
            if self.kind == "export":
                self.export(key)
                self.result = dict(key=key)
            elif self.kind == "preview":
                model = self.export(key)
                self.execute("模拟器预览 · 关闭窗口返回", "duck_actions.py", "--dribble",
                             "--teacher-model", model, "--drill", data["drill"],
                             "--preview-seconds", data.get("evalSeconds", 3))
            else:
                seconds = data.get("evalSeconds", 3)
                results, paths = [], []
                keys = [key, data.get("other", "base")]
                for item in keys:
                    p = self.evaluate(item, data["drill"], data["evalCount"], data["seed"], seconds)
                    paths.append(p)
                    results.append(dict(key=item, **summary(p, seconds)))
                with np.load(paths[0]) as a, np.load(paths[1]) as b:
                    np.testing.assert_allclose(a["qpos"][0], b["qpos"][0], atol=1e-6)
                    np.testing.assert_allclose(a["commands"][0], b["commands"][0], atol=1e-6)
                self.result = dict(rows=results, seed=data["seed"], drill=data["drill"], key=key, seconds=seconds)
                if self.kind == "compare":
                    for label, path in zip(("A", "B"), paths):
                        shutil.copyfile(path, self.folder / (label+".npz"))
                    self.execute("渲染并排回放", "replay_dribble.py", self.folder / "A.npz",
                                 self.folder / "B.npz", self.folder / "comparison.mp4")
                    self.result["video"] = self.id
                atomic(self.folder / "evaluation.json", self.result)
            self.status, self.phase = "done", "完成"
        except InterruptedError:
            self.status, self.phase = "stopped", "已停止"
        except Exception as exc:
            self.status, self.phase = "error", str(exc)
            with self.log.open("a") as log:
                print(repr(exc), file=log)


def start(kind, data):
    global job
    with LOCK:
        active = job and job.status in ("running", "paused", "stopping")
        if kind in ("stop", "pause", "continue"):
            if not active or data.get("id") != job.id:
                raise ValueError("任务状态已变化，请刷新")
            job.control(kind)
            return
        if active:
            raise ValueError("当前任务未结束")
        if kind not in ("train", "export", "compare", "preview", "evaluate"):
            raise ValueError("未知操作")
        key = data.get("key", "")
        if key or kind != "train":
            checkpoint(key)
        other = data.get("other", "base")
        if other != "base":
            checkpoint(other)
        if data.get("drill") not in DRILLS:
            raise ValueError("无效任务")
        count, seed = data.get("evalCount", 16), data.get("seed", 809)
        if count not in (16, 64, 96) or type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("请检查评估开局数和随机种子")
        clean = validate(data) if kind == "train" else dict(drill=data["drill"])
        length = data.get("trainSeconds", 4)
        seconds = data.get("evalSeconds", 3)
        if type(length) is not int or length not in (4, 10, 15):
            raise ValueError("训练单局时长必须为 4、10 或 15 秒")
        if type(seconds) is not int or seconds not in (3, 10, 15):
            raise ValueError("评估单局时长必须为 3、10 或 15 秒")
        clean.update(key=key, other=other, evalCount=count, seed=seed,
                     trainSeconds=length, evalSeconds=seconds)
        job = Job(kind, clean)
        threading.Thread(target=job.run, daemon=True).start()


def details(folder):
    points, tail = curve(folder / "console.log")
    if not points and not (folder / "studio.json").exists():
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        events = EventAccumulator(str(folder)).Reload()
        fields = {}
        for tag, key in (("Train/mean_reward", "reward"), ("Perf/total_fps", "speed"),
                         ("Episode_Reward/ball_tracking", "tracking"),
                         ("Episode_Reward/ball_control", "control")):
            if tag in events.Tags()["scalars"]:
                for e in events.Scalars(tag):
                    fields.setdefault(e.step, {"i": e.step+1})[key] = e.value
        points = [fields[i] for i in sorted(fields)]
    report = read_json(folder / "evaluation.json")
    if not report and (folder / "holdout-new.npz").exists():
        run = folder.name
        seed = {"20261220_113437": 809, "20261220_092506": 379}.get(run)
        if seed:
            key = f"{run}:{max(checkpoints(folder))}"
            report = dict(key=key, seed=seed, drill="dribble",
                          rows=[dict(key=k, **summary(folder / f"holdout-{name}.npz"))
                                for k, name in [(key, "new"), ("base", "walk")]])
    return dict(points=points, tail=tail, report=report)


def state():
    with LOCK:
        j = job
        view = None
        if j:
            view = dict(id=j.id, kind=j.kind, phase=j.phase, status=j.status,
                        data=j.data, result=j.result)
    if j:
        view["points"], view["tail"] = curve(j.log)
    reports = sorted(CACHE.glob("20*/evaluation.json"), reverse=True)
    return dict(runs=history(), job=view, reports=[read_json(r) for r in reports[:30]])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def serve(self, data, mime="application/json", attachment=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send_error(403)
        path = urlparse(self.path).path
        try:
            if path == "/":
                html = (HERE / "web/teacher.html").read_text().replace("__TOKEN__", TOKEN)
                return self.serve(html.encode(), "text/html; charset=utf-8")
            if path in ("/duck.svg", "/teacher.js", "/teacher.css"):
                mime = {".svg":"image/svg+xml", ".js":"text/javascript", ".css":"text/css"}
                return self.serve((HERE / "web" / path[1:]).read_bytes(), mime[Path(path).suffix])
            if path == "/state":
                return self.serve(state())
            if path.startswith("/run/"):
                return self.serve(details(run_path(path[5:])))
            if path.startswith("/download/"):
                key = path[10:]
                checkpoint(key)
                model = model_path(key)
                return self.serve(model.read_bytes(), "application/octet-stream", "residual-"+model.name)
            if re.fullmatch(r"/video/\d{8}_\d{6}_\d{6}", path):
                return self.serve((CACHE / path[7:] / "comparison.mp4").read_bytes(), "video/mp4")
            self.send_error(404)
        except (ValueError, OSError):
            self.send_error(404)

    def do_POST(self):
        if (self.headers.get("Host") != HOST or self.headers.get("X-Teacher") != TOKEN
                or self.headers.get("Origin") != "http://"+HOST):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 8192:
                raise ValueError("无效请求")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("参数格式不正确")
            start(self.path[1:], data)
            self.serve({"ok": True})
        except (ValueError, OSError, TypeError) as exc:
            self.serve({"error": str(exc)})


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"教师训练台  http://{HOST}   保持此窗口打开，按 Ctrl+C 退出", flush=True)
        if "--open" in sys.argv:
            webbrowser.open("http://"+HOST)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if job and job.status in ("running", "paused"):
                job.control("stop")

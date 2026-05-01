"""Russell web frontend.

A small Flask app that exposes Russell over HTTP:

  GET  /                  → single-page UI
  POST /api/run           → start a writing job (one at a time)
  GET  /api/stream/<id>   → Server-Sent Events: per-step progress + final article
  POST /api/cancel        → cooperatively cancel the active job
  POST /api/shutdown      → terminate the web server process
  GET  /api/status        → current job status

Run with ``python -m russell.web`` or ``russell-web``.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from flask import Flask, Response, jsonify, request, send_from_directory
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "Flask is required for the web frontend. Install with:\n"
        "    pip install 'flask>=3.0'"
    ) from e

from .agent import Russell, AgentConfig, StepRecord
from .critic import compile_overlay
from .llm import LLMConfig
from .discovery import list_local_models, resolve_model
from .memory import ExperienceStore, default_db_path


STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Job manager — at most one active writing job at a time
# ---------------------------------------------------------------------------
@dataclass
class Job:
    id: str
    topic: str
    status: str = "pending"  # pending | running | done | cancelled | error
    article: Optional[str] = None
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    events: "queue.Queue[Dict[str, Any]]" = field(default_factory=queue.Queue)
    agent: Optional[Russell] = None
    thread: Optional[threading.Thread] = None
    memory_run_id: Optional[int] = None


class JobManager:
    def __init__(self, memory: Optional[ExperienceStore] = None):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Job] = {}
        self._active_id: Optional[str] = None
        self._memory = memory

    @property
    def active(self) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(self._active_id) if self._active_id else None

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def create(self, topic: str, llm_cfg: LLMConfig, max_steps: int,
               output_dir: Optional[str], *,
               critic_revise: bool = False,
               distill_lessons: bool = False,
               auto_overlay: bool = False,
               library_dir: Optional[str] = None) -> Job:
        with self._lock:
            cur = self._jobs.get(self._active_id) if self._active_id else None
            if cur and cur.status == "running":
                raise RuntimeError("another job is already running; cancel it first")
            job = Job(id=uuid.uuid4().hex[:12], topic=topic)
            self._jobs[job.id] = job
            self._active_id = job.id

        cfg = AgentConfig(
            max_steps=max_steps,
            verbose=False,
            output_dir=output_dir,
            llm=llm_cfg,
            critic_revise=critic_revise,
            distill_lessons=distill_lessons and self._memory is not None,
            auto_compile_overlay=auto_overlay and self._memory is not None,
            library_dir=library_dir,
        )

        def on_step(rec: StepRecord) -> None:
            job.events.put({
                "type": "step",
                "step": rec.step,
                "thought": rec.thought,
                "action": rec.action,
                "args": rec.args,
                "observation": _safe(rec.observation),
            })

        agent = Russell(config=cfg, on_step=on_step, memory=self._memory)
        job.agent = agent
        job.thread = threading.Thread(target=self._run, args=(job,), daemon=True)
        job.status = "running"
        job.events.put({"type": "status", "status": "running", "topic": topic})
        job.thread.start()
        return job

    def cancel(self) -> bool:
        with self._lock:
            job = self._jobs.get(self._active_id) if self._active_id else None
        if not job or job.status != "running" or not job.agent:
            return False
        job.agent.cancel()
        job.events.put({"type": "log", "message": "cancellation requested"})
        return True

    # internal --------------------------------------------------------
    def _run(self, job: Job) -> None:
        try:
            article = job.agent.run(job.topic) if job.agent else ""
            if job.agent:
                job.memory_run_id = job.agent.run_id
            if job.agent and job.agent.cancel_event.is_set():
                job.status = "cancelled"
            else:
                job.status = "done"
            job.article = article
            job.events.put({"type": "final", "status": job.status,
                            "content": article,
                            "memory_run_id": job.memory_run_id})
        except Exception as e:  # noqa: BLE001
            job.status = "error"
            job.error = f"{type(e).__name__}: {e}"
            # Use a custom event name (`error` clashes with EventSource native handler).
            job.events.put({"type": "error_evt", "message": job.error})
        finally:
            job.finished_at = time.time()
            job.events.put({"type": "end"})


def _safe(obj: Any, limit: int = 4000) -> Any:
    try:
        s = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:  # noqa: BLE001
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + f" …<+{len(s) - limit} chars>"


# ---------------------------------------------------------------------------
# Flask app factory
# ---------------------------------------------------------------------------
def create_app(default_llm: Optional[LLMConfig] = None,
               default_max_steps: int = 24,
               default_output_dir: Optional[str] = "./output",
               shutdown_token: Optional[str] = None,
               memory: Optional[ExperienceStore] = None) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    manager = JobManager(memory=memory)
    base_llm = default_llm or LLMConfig()
    app.config["RUSSELL_MEMORY"] = memory
    # Token guarding /api/shutdown — printed at startup, required from UI.
    token = shutdown_token or uuid.uuid4().hex
    app.config["SHUTDOWN_TOKEN"] = token

    # ------------- pages -------------
    @app.get("/")
    def index() -> Response:
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/config")
    def api_config():
        chosen, reason = resolve_model(base_llm.base_url, base_llm.model,
                                       strict=not base_llm.auto_select)
        return jsonify({
            "model": base_llm.model,
            "resolved_model": chosen,
            "resolution_reason": reason,
            "ollama_url": base_llm.base_url,
            "temperature": base_llm.temperature,
            "max_steps": default_max_steps,
            "output_dir": default_output_dir,
            "shutdown_token": token,
            "auto_select": base_llm.auto_select,
        })

    @app.get("/api/models")
    def api_models():
        ms = list_local_models(base_llm.base_url)
        return jsonify({
            "ollama_url": base_llm.base_url,
            "models": [
                {"name": m.name, "family": m.family,
                 "parameter_size": m.parameter_size, "size_bytes": m.size_bytes}
                for m in ms
            ],
        })

    @app.get("/api/browse")
    def api_browse():
        """Open a native file/folder picker on the server (loopback only).

        Returns ``{"path": "..."}`` on success or ``{"cancelled": true}`` if the
        user dismissed the dialog. Supported on macOS via ``osascript``; on other
        platforms returns 501 with a hint to type the path manually.
        """
        # Defence in depth: this endpoint pops a UI on the server. Refuse if the
        # request didn't come from the loopback interface.
        remote = request.remote_addr or ""
        if remote not in ("127.0.0.1", "::1", "localhost"):
            return jsonify({"error": "browse is only allowed from localhost"}), 403
        kind = request.args.get("kind", "file")
        if sys.platform == "darwin" and shutil.which("osascript"):
            script = (
                'POSIX path of (choose folder with prompt "选择文献目录")'
                if kind == "dir"
                else 'POSIX path of (choose file with prompt "选择论文文件" '
                     'of type {"pdf", "md", "markdown", "txt"})'
            )
            try:
                out = subprocess.run(
                    ["osascript", "-e", script],
                    capture_output=True, text=True, timeout=300,
                )
            except subprocess.TimeoutExpired:
                return jsonify({"error": "picker timed out"}), 504
            if out.returncode != 0:
                # User cancelled → osascript exits 1 with stderr "User canceled"
                if "cancel" in (out.stderr or "").lower():
                    return jsonify({"cancelled": True})
                return jsonify({"error": (out.stderr or "picker failed").strip()}), 500
            path = out.stdout.strip().rstrip("/")
            return jsonify({"path": path})
        return jsonify({
            "error": "native picker not available on this platform; "
                     "please type the path manually.",
        }), 501

    # ------------- jobs --------------
    @app.post("/api/run")
    def api_run():
        data = request.get_json(force=True, silent=True) or {}
        topic = (data.get("topic") or "").strip()
        if not topic:
            return jsonify({"error": "topic is required"}), 400

        llm_cfg = LLMConfig(
            model=data.get("model") or base_llm.model,
            base_url=data.get("ollama_url") or base_llm.base_url,
            temperature=float(data.get("temperature", base_llm.temperature)),
            num_ctx=base_llm.num_ctx,
            timeout=base_llm.timeout,
            auto_select=base_llm.auto_select,
        )
        max_steps = int(data.get("max_steps", default_max_steps))
        output_dir = data.get("output_dir", default_output_dir) or None

        # Optional inputs that route the agent toward local papers/library.
        # `paper_path` accepts EITHER a single PDF/Markdown file OR a directory.
        raw_path = (data.get("paper_path") or "").strip()
        # `library_dir` kept for backward compat; merged into paper_path semantics.
        if not raw_path:
            raw_path = (data.get("library_dir") or "").strip()
        library_dir: Optional[str] = None
        augmented_topic = topic
        if raw_path:
            expanded = os.path.expanduser(raw_path)
            if os.path.isdir(expanded):
                library_dir = expanded
                augmented_topic += (
                    f"\n\n[资料] 本地文献库已启用：{expanded}。"
                    "在开始写作前，调用 local_kb_query / list_library 检索相关论文。"
                )
            elif os.path.isfile(expanded):
                augmented_topic += (
                    f"\n\n[资料] 请先使用 read_pdf 工具阅读这篇论文再开始写作：{expanded}"
                )
            else:
                return jsonify({"error": f"path not found: {expanded}"}), 400

        try:
            job = manager.create(
                augmented_topic, llm_cfg, max_steps, output_dir,
                critic_revise=bool(data.get("critic_revise", False)),
                distill_lessons=bool(data.get("distill_lessons", False)),
                auto_overlay=bool(data.get("auto_overlay", False)),
                library_dir=library_dir,
            )
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 409
        return jsonify({"job_id": job.id, "status": job.status})

    @app.get("/api/stream/<job_id>")
    def api_stream(job_id: str):
        job = manager.get(job_id)
        if not job:
            return jsonify({"error": "no such job"}), 404

        def generate():
            yield "retry: 2000\n\n"
            while True:
                try:
                    evt = job.events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                yield f"event: {evt.get('type', 'message')}\n"
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                if evt.get("type") == "end":
                    break

        resp = Response(generate(), mimetype="text/event-stream")
        resp.headers["Cache-Control"] = "no-cache"
        resp.headers["X-Accel-Buffering"] = "no"
        return resp

    @app.post("/api/cancel")
    def api_cancel():
        ok = manager.cancel()
        return jsonify({"cancelled": ok})

    # ------------- memory ------------
    @app.post("/api/rate")
    def api_rate():
        if memory is None:
            return jsonify({"error": "memory disabled on this server"}), 400
        data = request.get_json(force=True, silent=True) or {}
        try:
            run_id = int(data.get("run_id"))
            score = int(data.get("rating"))
        except (TypeError, ValueError):
            return jsonify({"error": "run_id and rating must be integers"}), 400
        if not 1 <= score <= 5:
            return jsonify({"error": "rating must be 1..5"}), 400
        if memory.get(run_id) is None:
            return jsonify({"error": f"no such run #{run_id}"}), 404
        memory.rate(run_id, score, (data.get("notes") or None))
        return jsonify({"ok": True, "run_id": run_id, "rating": score})

    @app.get("/api/history")
    def api_history():
        if memory is None:
            return jsonify({"runs": [], "memory": False})
        try:
            limit = int(request.args.get("limit", 20))
        except ValueError:
            limit = 20
        runs = memory.recent(limit=limit)
        return jsonify({
            "memory": True,
            "runs": [
                {"id": r.id, "topic": r.topic, "status": r.status,
                 "started_at": r.started_at, "finished_at": r.finished_at,
                 "rating": r.rating, "model": r.model,
                 "tools": r.tool_summary}
                for r in runs
            ],
        })

    # ------------- evolution: lessons & overlay -------------
    @app.get("/api/lessons")
    def api_lessons():
        if memory is None:
            return jsonify({"memory": False, "lessons": []})
        try:
            limit = int(request.args.get("limit", 50))
        except ValueError:
            limit = 50
        return jsonify({
            "memory": True,
            "lessons": memory.top_lessons(k=max(1, min(limit, 500))),
        })

    @app.delete("/api/lessons/<int:lesson_id>")
    def api_lesson_delete(lesson_id: int):
        if memory is None:
            return jsonify({"error": "memory disabled on this server"}), 400
        ok = memory.forget_lesson(lesson_id)
        if not ok:
            return jsonify({"error": f"no such lesson #{lesson_id}"}), 404
        return jsonify({"ok": True, "lesson_id": lesson_id})

    @app.post("/api/overlay/compile")
    def api_overlay_compile():
        if memory is None:
            return jsonify({"error": "memory disabled on this server"}), 400
        path = compile_overlay(memory)
        return jsonify({"ok": True, "path": str(path),
                        "lessons": len(memory.top_lessons(k=999))})

    @app.get("/api/critique/<int:run_id>")
    def api_critique(run_id: int):
        if memory is None:
            return jsonify({"error": "memory disabled on this server"}), 400
        critique = memory.get_critique(run_id)
        if critique is None:
            return jsonify({"error": f"no critique for run #{run_id}"}), 404
        return jsonify(critique)

    # ------------- status -------------
    @app.get("/api/status")
    def api_status():
        job = manager.active
        if not job:
            return jsonify({"active": False})
        return jsonify({
            "active": True,
            "job_id": job.id,
            "status": job.status,
            "topic": job.topic,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "error": job.error,
        })

    # ------------- shutdown ----------
    @app.post("/api/shutdown")
    def api_shutdown():
        provided = request.headers.get("X-Russell-Token") or (
            (request.get_json(silent=True) or {}).get("token")
        )
        if provided != app.config["SHUTDOWN_TOKEN"]:
            return jsonify({"error": "invalid shutdown token"}), 403

        manager.cancel()  # try to stop in-flight job

        def _die():
            time.sleep(0.3)
            # Flush stdout so the goodbye line is visible
            sys.stdout.flush()
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1.0)
            os._exit(0)

        threading.Thread(target=_die, daemon=True).start()
        return jsonify({"ok": True, "message": "Russell is shutting down."})

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Optional[list] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="russell-web",
        description="Run the Russell writing agent as a local web service.",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--model", default=None)
    p.add_argument("--ollama-url", default=None)
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max-steps", type=int, default=24)
    p.add_argument("--output-dir", default="./output")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--no-auto-select", action="store_true",
                   help="Disable autodiscovery; fail if the requested model is missing.")
    p.add_argument("--memory-db", default=None,
                   help=f"Experience DB path (default: {default_db_path()}).")
    p.add_argument("--no-memory", action="store_true",
                   help="Disable the experience store on this server.")
    args = p.parse_args(argv)

    llm = LLMConfig(temperature=args.temperature)
    llm.auto_select = not args.no_auto_select
    if args.model:
        llm.model = args.model
    if args.ollama_url:
        llm.base_url = args.ollama_url

    # Resolve up-front so the banner shows the real model.
    chosen, reason = resolve_model(llm.base_url, llm.model, strict=not llm.auto_select)

    app = create_app(
        default_llm=llm,
        default_max_steps=args.max_steps,
        default_output_dir=args.output_dir or None,
        memory=None if args.no_memory else ExperienceStore(args.memory_db),
    )

    print("─" * 60)
    print(f"Russell web UI  →  http://{args.host}:{args.port}")
    print(f"Requested model →  {llm.model}")
    print(f"Resolved model  →  {chosen}  ({reason})")
    print(f"Ollama          →  {llm.base_url}")
    print(f"Shutdown token  →  {app.config['SHUTDOWN_TOKEN']}")
    mem = app.config.get("RUSSELL_MEMORY")
    print(f"Memory          →  {mem.path if mem else '(disabled)'}")
    print("Press Ctrl-C, or click 退出 in the UI, to stop.")
    print("─" * 60)

    # threaded=True so SSE streams don't block other requests
    app.run(host=args.host, port=args.port, debug=args.debug,
            threaded=True, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

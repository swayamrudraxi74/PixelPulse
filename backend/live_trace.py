import ctypes
import functools
import inspect
import logging
import sys
import time
from datetime import datetime

# ANSI color codes (enabled cleanly on Windows PowerShell 5.1 & Windows Terminal)
RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
CYAN    = "\033[96m"
BLUE    = "\033[94m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
MAGENTA = "\033[95m"
WHITE   = "\033[97m"


def _enable_console():
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except Exception:
            pass


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _out(line: str = ""):
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode("ascii"), flush=True)


def _silence_noisy_access_logs():
    """Hides repetitive GET /health, /history, /feedback/stats Uvicorn access spam."""
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False
    access_logger.disabled = True


def _print_banner():
    line = "=" * 74
    _out("")
    _out(f"{CYAN}{BOLD}{line}{RESET}")
    _out(f"{WHITE}{BOLD}  PIXEL PULSE  |  OFFLINE CLINICAL AI WORKBENCH (100% LOCAL CPU){RESET}")
    _out(f"{CYAN}{BOLD}{line}{RESET}")
    _out(f"  {DIM}Web App     :{RESET} {GREEN}{BOLD}http://127.0.0.1:8000{RESET}")
    _out(f"  {DIM}Pipeline    :{RESET} quality_gate -> gatekeeper.onnx -> ONNX TTA -> Grad-CAM -> PDF")
    _out(f"  {DIM}Access Spam :{RESET} {GREEN}Hidden{RESET} {DIM}(/health, /history, /feedback/stats){RESET}")
    _out(f"  {DIM}Live Trace  :{RESET} {CYAN}{BOLD}ACTIVE{RESET} {DIM}(Real-time step-by-step file tracker){RESET}")
    _out(f"{CYAN}{BOLD}{line}{RESET}\n")


def _triage_color(triage: str) -> str:
    t = str(triage or "").upper()
    if t == "NORMAL":
        return GREEN
    if t == "MONITOR":
        return YELLOW
    if t == "REFER":
        return YELLOW + BOLD
    return RED + BOLD


def _rebind_across_modules(old_fn, new_fn, mod_names):
    for mname in mod_names:
        mod = sys.modules.get(mname)
        if not mod:
            continue
        for attr, val in list(vars(mod).items()):
            if val is old_fn:
                try:
                    setattr(mod, attr, new_fn)
                except Exception:
                    pass


def _wrap_quality_gate():
    mod = sys.modules.get("quality_gate")
    if not mod:
        return []
    hooked = []
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("_") or getattr(fn, "_pp_wrapped", False):
            continue
        if not any(k in name.lower() for k in ("quality", "check", "validate", "assess", "gate")):
            continue

        @functools.wraps(fn)
        def wrapper(*args, _orig=fn, **kwargs):
            _out(f"  {CYAN}[2/6]{RESET} {BOLD}quality_gate.py{RESET:<21} Checking resolution, brightness, blur & borders...")
            t0 = time.perf_counter()
            res = _orig(*args, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                if isinstance(res, dict):
                    passed = res.get("passed", True)
                    m = res.get("metrics", {}) or {}
                    w, h = m.get("width", "?"), m.get("height", "?")
                    blur = m.get("blur_score", m.get("sharpness", "-"))
                    bright = m.get("brightness", "-")
                    gtop = m.get("gatekeeper_top") or m.get("gatekeeper_top_object")
                    gmode = m.get("gatekeeper_mode")
                    if gtop:
                        _out(f"  {CYAN}[3/6]{RESET} {BOLD}wrong_input_guard.py{RESET:<21} Gatekeeper ({gmode or 'onnx'}) -> {WHITE}{BOLD}{gtop}{RESET}")
                    if passed:
                        _out(f"        {GREEN}OK  Quality Passed{RESET}    {DIM}({w}x{h}px | Blur: {blur} | Bright: {bright}) [{ms:.0f} ms]{RESET}")
                        for warn in res.get("warnings") or []:
                            _out(f"        {YELLOW}WARN{RESET} {DIM}{warn}{RESET}")
                    else:
                        errs = res.get("errors") or ["Failed quality check"]
                        _out(f"        {RED}{BOLD}BLOCKED{RESET} {RED}{errs[0]}{RESET} {DIM}[{ms:.0f} ms]{RESET}")
            except Exception:
                pass
            return res

        wrapper._pp_wrapped = True
        setattr(mod, name, wrapper)
        _rebind_across_modules(fn, wrapper, ["main"])
        hooked.append(f"quality_gate.{name}")
    return hooked


def _wrap_inference():
    mod = sys.modules.get("inference")
    if not mod or not hasattr(mod, "ScreeningEngine"):
        return []
    cls = mod.ScreeningEngine
    hooked = []

    if hasattr(cls, "predict_dr") and not getattr(cls.predict_dr, "_pp_wrapped", False):
        orig_dr = cls.predict_dr

        @functools.wraps(orig_dr)
        def wrapped_dr(self, *args, **kwargs):
            _out(f"  {CYAN}[4/6]{RESET} {BOLD}inference.py{RESET:<21} Ben Graham 384px + ONNX 3-View TTA (dr_b0 + dr_b3)...")
            res = orig_dr(self, *args, **kwargs)
            try:
                if res.get("valid_prediction", True):
                    tc = _triage_color(res.get("triage"))
                    sc = res.get("model_scores", {})
                    _out(
                        f"        {tc}{res.get('triage')}{RESET} | "
                        f"Severity: {BOLD}{res.get('severity_score')}{RESET} (cut-off {res.get('refer_cutoff')}) | "
                        f"Grade {res.get('estimated_grade')} | "
                        f"{DIM}B0={sc.get('b0')}, B3={sc.get('b3')} [{res.get('inference_ms')} ms]{RESET}"
                    )
                else:
                    _out(f"        {RED}{BOLD}ANOMALY{RESET} {RED}{res.get('error')}{RESET}")
            except Exception:
                pass
            return res

        wrapped_dr._pp_wrapped = True
        cls.predict_dr = wrapped_dr
        hooked.append("inference.ScreeningEngine.predict_dr")

    if hasattr(cls, "predict_skin") and not getattr(cls.predict_skin, "_pp_wrapped", False):
        orig_skin = cls.predict_skin

        @functools.wraps(orig_skin)
        def wrapped_skin(self, *args, **kwargs):
            _out(f"  {CYAN}[4/6]{RESET} {BOLD}inference.py{RESET:<21} 256px crop + ONNX 3-View TTA (skin_b0, 8 classes)...")
            res = orig_skin(self, *args, **kwargs)
            try:
                if res.get("valid_prediction", True):
                    tc = _triage_color(res.get("triage"))
                    risky_pct = float(res.get("risky_probability", 0)) * 100
                    cut_pct = float(res.get("refer_cutoff", 0.04066)) * 100
                    top = str(res.get("top_class", "?")).upper()
                    top_p = float(res.get("top_class_probability", 0)) * 100
                    _out(
                        f"        {tc}{res.get('triage')}{RESET} | "
                        f"Risky: {BOLD}{risky_pct:.1f}%{RESET} (cut-off {cut_pct:.2f}%) | "
                        f"Top: {top} ({top_p:.1f}%) {DIM}[{res.get('inference_ms')} ms]{RESET}"
                    )
                else:
                    _out(f"        {RED}{BOLD}ANOMALY{RESET} {RED}{res.get('error')}{RESET}")
            except Exception:
                pass
            return res

        wrapped_skin._pp_wrapped = True
        cls.predict_skin = wrapped_skin
        hooked.append("inference.ScreeningEngine.predict_skin")

    return hooked


def _wrap_gradcam():
    mod = sys.modules.get("gradcam")
    if not mod:
        return []
    hooked = []

    def _make_cam_wrapper(orig_fn, label):
        @functools.wraps(orig_fn)
        def wrapper(*args, **kwargs):
            _out(f"  {CYAN}[5/6]{RESET} {BOLD}gradcam.py{RESET:<21} Computing PyTorch gradients & attention heatmap...")
            t0 = time.perf_counter()
            res = orig_fn(*args, **kwargs)
            ms = (time.perf_counter() - t0) * 1000.0
            _out(f"        {GREEN}OK  Grad-CAM Built{RESET}    {DIM}Attention overlay ready [{ms:.0f} ms]{RESET}")
            return res

        wrapper._pp_wrapped = True
        return wrapper

    # Wrap top-level functions
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("_") or getattr(fn, "_pp_wrapped", False):
            continue
        if any(k in name.lower() for k in ("gradcam", "cam", "heatmap", "generate", "explain", "dr", "skin")):
            w = _make_cam_wrapper(fn, name)
            setattr(mod, name, w)
            _rebind_across_modules(fn, w, ["main"])
            hooked.append(f"gradcam.{name}")

    # Wrap methods on GradCAM engine classes
    for cname, cls in inspect.getmembers(mod, inspect.isclass):
        if cls.__module__ != mod.__name__:
            continue
        for mname, mfn in inspect.getmembers(cls, inspect.isfunction):
            if mname.startswith("_") or getattr(mfn, "_pp_wrapped", False):
                continue
            if any(k in mname.lower() for k in ("gradcam", "cam", "heatmap", "generate", "explain", "dr", "skin")):
                setattr(cls, mname, _make_cam_wrapper(mfn, f"{cname}.{mname}"))
                hooked.append(f"gradcam.{cname}.{mname}")

    return hooked


def _wrap_pdf():
    mod = sys.modules.get("pdf_report")
    if not mod or not hasattr(mod, "build_referral_pdf"):
        return []
    orig = mod.build_referral_pdf
    if getattr(orig, "_pp_wrapped", False):
        return []

    @functools.wraps(orig)
    def wrapped_pdf(*args, **kwargs):
        rec_id = kwargs.get("record_id", args[0] if len(args) > 0 else "?")
        res_dict = kwargs.get("result", args[4] if len(args) > 4 else {})
        track = str((res_dict or {}).get("scan_type", "")).upper()
        triage = str((res_dict or {}).get("triage", "")).upper()
        _out(f"  {MAGENTA}[PDF]{RESET} {BOLD}pdf_report.py{RESET:<21} Building 1-page A4 report for PP-{int(rec_id):04d} ({track} | {triage})...")
        t0 = time.perf_counter()
        pdf_bytes = orig(*args, **kwargs)
        ms = (time.perf_counter() - t0) * 1000.0
        kb = len(pdf_bytes) / 1024.0
        _out(f"        {GREEN}OK  PDF Ready{RESET}         {DIM}1-page A4 ({kb:.1f} KB) [{ms:.0f} ms]{RESET}")
        return pdf_bytes

    wrapped_pdf._pp_wrapped = True
    mod.build_referral_pdf = wrapped_pdf
    _rebind_across_modules(orig, wrapped_pdf, ["main"])
    return ["pdf_report.build_referral_pdf"]


class _LiveTraceMiddleware:
    """Pure ASGI middleware: zero body buffering, clean real-time request tracing."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            async def send_lifespan(message):
                if message.get("type") == "lifespan.startup.complete":
                    _silence_noisy_access_logs()
                    _print_banner()
                await send(message)

            await self.app(scope, receive, send_lifespan)
            return

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        _silence_noisy_access_logs()
        method = scope.get("method", "GET")
        path = scope.get("path", "")

        # Silence background polling endpoints cleanly
        is_screen   = method == "POST" and path.startswith("/screen/")
        is_report   = method == "GET"  and path.startswith("/report/")
        is_feedback = method == "POST" and path.startswith("/feedback/")

        if not (is_screen or is_report or is_feedback):
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        status_holder = {"code": 200}

        if is_screen:
            track = "RETINA (DR)" if path.endswith("/dr") else "SKIN LESION"
            _out(f"{DIM}{'-' * 74}{RESET}")
            _out(f"{BLUE}{BOLD}[{_now()}]  NEW UPLOAD  |  {track}  |  {method} {path}{RESET}")
            _out(f"{DIM}{'-' * 74}{RESET}")
            _out(f"  {CYAN}[1/6]{RESET} {BOLD}main.py{RESET:<21} Photo uploaded -> starting offline screening pipeline")
        elif is_report:
            _out(f"{MAGENTA}{BOLD}[{_now()}]  PDF EXPORT  |  {method} {path}{RESET}")
        elif is_feedback:
            _out(f"{YELLOW}{BOLD}[{_now()}]  ACTIVE LEARNING  |  {method} {path}{RESET}")

        async def send_wrapper(message):
            if message.get("type") == "http.response.start":
                status_holder["code"] = message.get("status", 200)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception as exc:
            _out(f"  {RED}{BOLD}[ERR]{RESET} {RED}Unhandled error: {exc}{RESET}\n")
            raise

        total_ms = (time.perf_counter() - t0) * 1000.0
        code = status_holder["code"]
        tag_c = GREEN if code < 400 else RED

        if is_screen:
            _out(f"  {CYAN}[6/6]{RESET} {BOLD}SQLite & API{RESET:<21} {tag_c}HTTP {code}{RESET} -> saved locally & returned to browser {DIM}[Total: {total_ms:.0f} ms]{RESET}\n")
        elif is_report:
            _out(f"        {tag_c}DONE{RESET}  Sent PDF to browser {DIM}[Total: {total_ms:.0f} ms]{RESET}\n")
        elif is_feedback:
            _out(f"        {tag_c}SAVED{RESET} feedback.py -> Doctor verification stored in SQLite {DIM}[{total_ms:.0f} ms]{RESET}\n")


def attach(app):
    """Attach clean real-time pipeline tracer to the FastAPI app."""
    if getattr(app, "_pp_trace_attached", False):
        return
    _enable_console()
    _silence_noisy_access_logs()
    _wrap_quality_gate()
    _wrap_inference()
    _wrap_gradcam()
    _wrap_pdf()
    app.add_middleware(_LiveTraceMiddleware)
    app._pp_trace_attached = True

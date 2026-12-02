#!/usr/bin/env python3
"""mi50-capgov: phase-aware power cap for the MI50 at 0000:0b:00.0. Must run as root (writes power1_cap).
225 W only while a watched llama-server or Strata on loopback is prefilling a long prompt; 140 W for
decode, idle, errors, exit, or junction at or above GOV_TJ_MAX_C. Unreachable ports count as idle.
Ports: GOV_PORTS (comma-separated) or legacy GOV_PORT. Optional GOV_AUTH_FILE holds a bearer token
for Strata (the token is never logged). Heartbeat: /run/mi50-power-cap-uw, so an unpatched mi50-fan.sh
that resets to 140 W once a minute is overwritten within POLL seconds."""
import glob, json, os, signal, sys, time, urllib.error, urllib.request

# PCI 0000:0b:00.0 is this machine. Adjust it for other machines.
PCI = "/sys/bus/pci/devices/0000:0b:00.0"
RUNF = "/run/mi50-power-cap-uw"
HIGH = int(os.environ.get("GOV_HIGH_W", "225"))
LOW = int(os.environ.get("GOV_LOW_W", "140"))
MIN_TOK = int(os.environ.get("GOV_MIN_TOK", "1024"))
TJ = int(os.environ.get("GOV_TJ_MAX_C", "90")) * 1000
POLL = float(os.environ.get("GOV_POLL", "0.1"))
LOG = os.environ.get("GOV_LOG", "/var/log/mi50-capgov.log")
# Default ports 8095,8097,8098 are this host. Set GOV_PORTS for other machines.
_raw = os.environ.get("GOV_PORTS") or os.environ.get("GOV_PORT", "8095,8097,8098")
PORTS = [int(x) for x in _raw.replace(" ", "").split(",") if x]
assert 100 <= LOW <= HIGH <= 225 and PORTS

def auth_header():
    p = os.environ.get("GOV_AUTH_FILE", "")
    if not p:
        return {}
    try:
        tok = open(p).read().strip()
    except OSError:
        return {}
    return {"Authorization": "Bearer " + tok} if tok else {}

AUTH = auth_header()  # loaded once; never logged

def hw(name):
    paths = sorted(glob.glob(PCI + "/hwmon/hwmon*/" + name))
    return paths[0] if paths else None

def log(m):
    try:
        open(LOG, "a").write(time.strftime("%F %T ") + m + "\n")
    except OSError:
        pass

def w(watts):
    cap, uw = hw("power1_cap"), str(watts * 1000000)
    try:
        if cap and open(cap).read().strip() != uw:
            open(cap, "w").write(uw)
        open(RUNF, "w").write(uw + "\n")
    except OSError as e:
        log("write error %s" % e)

def bye(*_):
    w(LOW)
    try:
        os.remove(RUNF)
    except OSError:
        pass
    log("exit, cap LOW")
    sys.exit(0)

signal.signal(signal.SIGTERM, bye)
signal.signal(signal.SIGINT, bye)

def get_json(url):
    req = urllib.request.Request(url, headers=AUTH)
    with urllib.request.urlopen(req, timeout=0.4) as r:
        if r.status != 200:
            return None
        return json.load(r)

def tokens_left(s):
    n = s.get("n_prompt_tokens")
    if n is None:
        n = s.get("prompt_tokens") or 0
    done = s.get("n_prompt_tokens_processed")
    if done is None:
        done = s.get("prompt_read") or 0
    cache = s.get("n_prompt_tokens_cache") or 0
    return int(n) - int(done) - int(cache)

def decoded_count(s):
    nt = s.get("next_token") or [{}]
    if isinstance(nt, list):
        nt = nt[0] if nt else {}
    if not isinstance(nt, dict):
        return None
    if "n_decoded" in nt:
        return int(nt["n_decoded"] or 0)
    if "generated" in s and s["generated"] is not None:
        return int(s["generated"])
    return None

def is_prefill(s, was_high):
    """True only when we can tell the slot is still in prefill of a long prompt."""
    state = s.get("state")
    if state in ("idle", "generating", "unloaded"):
        return False
    if state in ("reading", "prefill"):
        n = s.get("n_prompt_tokens") or s.get("prompt_tokens") or s.get("prompt_total") or 0
        return int(n) >= MIN_TOK or (was_high and int(n) > 0)
    if not s.get("is_processing"):
        return False
    nd = decoded_count(s)
    left = tokens_left(s)
    if nd is not None:
        return nd == 0 and (left >= MIN_TOK or (was_high and left > 0))
    if "n_prompt_tokens_processed" in s or "prompt_read" in s:
        return left >= MIN_TOK or (was_high and left > 0)
    # is_processing with no phase field (Strata /slots): do not boost; /metrics is used instead
    return False

def metrics_prefill(d, was_high):
    if not isinstance(d, dict):
        return False
    live = d.get("live") if isinstance(d.get("live"), dict) else d
    if live.get("state") in ("reading", "prefill"):
        n = live.get("prompt_total") or live.get("prompt_tokens") or 0
        return int(n) >= MIN_TOK or (was_high and int(n) > 0)
    for s in live.get("slots") or d.get("slots") or []:
        if is_prefill(s, was_high):
            return True
    return False

def port_prefill(port, was_high):
    try:
        slots = get_json("http://127.0.0.1:%d/slots" % port)
        if isinstance(slots, list) and any(is_prefill(s, was_high) for s in slots if isinstance(s, dict)):
            return True
    except Exception:
        pass
    try:
        met = get_json("http://127.0.0.1:%d/metrics" % port)
        if metrics_prefill(met, was_high):
            return True
    except Exception:
        pass
    return False  # down, 401, timeout, or idle

log("start HIGH=%s LOW=%s MIN_TOK=%s POLL=%s ports=%s auth=%s" % (
    HIGH, LOW, MIN_TOK, POLL, ",".join(map(str, PORTS)), "yes" if AUTH else "no"))
state = None
while True:
    want = HIGH if any(port_prefill(p, state == HIGH) for p in PORTS) else LOW
    try:
        t = hw("temp2_input")
        if want == HIGH and t and int(open(t).read()) >= TJ:
            want = LOW
    except Exception:
        want = LOW
    if want != state:
        log("cap -> %s W" % want)
        state = want
    w(want)
    time.sleep(POLL)

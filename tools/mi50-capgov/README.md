# MI50 prefill power-cap governor

`mi50-capgov.py` is a Python 3 daemon for one AMD Instinct MI50. It polls llama-server `/slots` on the loopback ports in `GOV_PORTS`, about every 0.1 s (`GOV_POLL`). While a request is in prompt processing (no tokens decoded yet, and at least `GOV_MIN_TOK` uncached prompt tokens left; default 1024), it raises the board power cap (`hwmon` `power1_cap`) to `GOV_HIGH_W` (225 W). It drops to `GOV_LOW_W` (140 W) for decode and idle. If the junction temperature reaches `GOV_TJ_MAX_C` (90 C), it drops to 140 W. It writes a heartbeat at `/run/mi50-power-cap-uw`. On stop it writes 140 W.

The daemon must run as root. Only root can write `power1_cap`.

`0000:0b:00.0` in `mi50-capgov.py` and `mi50-capgov.init` is this machine's PCI address. Change it on another machine. The ports in `mi50-capgov.default` are this host. Set `GOV_PORTS` in `/etc/default/mi50-capgov` to your llama-server port. One port: `GOV_PORTS=8097`. Several loopback ports: `GOV_PORTS=8097,8098`.

If a server needs a bearer token, set `GOV_AUTH_FILE` to a root-only file that holds the token. That file is not in this tree. The daemon does not log the token.

Stopping the service sets the board cap to 140 W.

## Install

From the repository root, as root:

```sh
cp tools/mi50-capgov/mi50-capgov.py /usr/local/sbin/mi50-capgov.py
cp tools/mi50-capgov/mi50-capgov.init /etc/init.d/mi50-capgov
cp tools/mi50-capgov/mi50-capgov.default /etc/default/mi50-capgov
update-rc.d mi50-capgov defaults
/etc/init.d/mi50-capgov start
/etc/init.d/mi50-capgov stop
/etc/init.d/mi50-capgov status
```

Keep `/usr/local/sbin/mi50-capgov.py` and `/etc/init.d/mi50-capgov` executable (mode 755). `/etc/default/mi50-capgov` is mode 644. `stop` writes 140 W after the daemon exits.

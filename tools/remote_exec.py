"""Run a command on the remote training host over SSH.

Usage:
    set REMOTE_PASS=...   (PowerShell: $env:REMOTE_PASS = '...')
    python tools/remote_exec.py "nvidia-smi"
    python tools/remote_exec.py --upload local1 remote1 local2 remote2
    python tools/remote_exec.py --download remote local
"""
import argparse
import os
import sys
import time

import paramiko

HOST = os.environ.get("REMOTE_HOST", "10.201.167.123")
PORT = int(os.environ.get("REMOTE_PORT", "22"))
USER = os.environ.get("REMOTE_USER", "root")


def get_client():
    pw = os.environ.get("REMOTE_PASS")
    if not pw:
        raise SystemExit("REMOTE_PASS env var is required")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, password=pw, timeout=20,
              banner_timeout=20, auth_timeout=20)
    return c


def run(client, cmd, timeout=None):
    chan = client.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out, err = [], []
    while True:
        if chan.recv_ready():
            out.append(chan.recv(65536).decode("utf-8", "replace"))
        if chan.recv_stderr_ready():
            err.append(chan.recv_stderr(65536).decode("utf-8", "replace"))
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
        if chan.closed:
            break
        time.sleep(0.01)
    status = chan.recv_exit_status()
    chan.close()
    return status, "".join(out), "".join(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="*")
    ap.add_argument("--upload", nargs=2, action="append", metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--download", nargs=2, action="append", metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--timeout", type=float, default=None)
    a = ap.parse_args()
    c = get_client()
    try:
        sftp = c.open_sftp()
        for local, remote in a.upload or []:
            sftp.put(local, remote)
            print(f"uploaded {local} -> {remote}")
        for remote, local in a.download or []:
            sftp.get(remote, local)
            print(f"downloaded {remote} -> {local}")
        sftp.close()
        cmd = " ".join(a.cmd) if a.cmd else None
        if cmd:
            st, out, err = run(c, cmd, a.timeout)
            sys.stdout.write(out)
            if err:
                sys.stderr.write(err)
            sys.exit(st)
    finally:
        c.close()


if __name__ == "__main__":
    main()

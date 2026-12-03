"""Restore a site (container set a or b) on the Docker host over SSH, then verify HTTP and browser login from here.

The host runs the local host/restore_site.py passed on stdin, so the host-resident copy needs no update.
Connection: host/host_restore_connection.json (ssh_target, ssh_port, identity_file, host_addr, optional audit_dir).
The file is per server and not in git; start from host/host_restore_connection.example.json.

  python experiments/webarena_sd/site_restore.py reddit --set b            # plan only (no change)
  python experiments/webarena_sd/site_restore.py reddit --set b --execute
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'host/restore_site.py'
CONFIG = HERE / 'host/host_restore_connection.json'
AUDIT_DIR = '/home/leejjae/webarena-prm/webarena_sd/restores'


def ssh_command():
    c = json.loads(CONFIG.read_text())
    target, port, identity = c['ssh_target'], int(c.get('ssh_port', 22)), c.get('identity_file')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.@-]*', target) or not 1 <= port <= 65535:
        raise SystemExit('Invalid SSH target/port')
    ssh = ['ssh', '-p', str(port), '-o', 'StrictHostKeyChecking=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    if identity:
        if not Path(identity).is_file():
            raise SystemExit(f'SSH identity file missing: {identity}')
        ssh += ['-i', identity, '-o', 'IdentitiesOnly=yes']
    return ssh + [target], c.get('host_addr', '172.17.0.1'), c.get('audit_dir', AUDIT_DIR)


def restore(site, site_set, execute, replace_any=True, log=print, drop_backup=False):
    ssh, host_addr, audit_dir = ssh_command()
    argv = ['python3', '-', site, '--set', site_set, '--host-addr', host_addr, '--audit-dir', audit_dir]
    if execute:
        argv += ['--execute'] + (['--replace-any'] if replace_any else []) + (['--drop-backup'] if drop_backup else [])
    log(f'[restore] {site} set {site_set} execute={execute}')
    proc = subprocess.run(ssh + [shlex.join(argv)], input=SCRIPT.read_text(), text=True, capture_output=True, timeout=2000)
    log(proc.stdout[-4000:])
    if proc.returncode != 0:
        raise RuntimeError(f'restore failed for {site}/{site_set}: rc={proc.returncode}\n{proc.stderr[-4000:]}')
    if execute:
        from common import site_urls
        url = site_urls(site_set)[site.upper()] + {'shopping': '/', 'shopping_admin': '', 'gitlab': '/users/sign_in', 'reddit': '/'}[site]
        with urllib.request.urlopen(url, timeout=30) as r:
            if r.status != 200:
                raise RuntimeError(f'{url} -> HTTP {r.status}')
        log(f'[restore] {url} -> 200')
        subprocess.run([sys.executable, str(HERE / 'check_login.py'), site, '--set', site_set], check=True, timeout=300)
    return proc.stdout


def main():
    p = argparse.ArgumentParser()
    p.add_argument('site', choices=('shopping', 'shopping_admin', 'gitlab', 'reddit'))
    p.add_argument('--set', dest='site_set', default='a', choices=('a', 'b', 'c'))
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    restore(args.site, args.site_set, args.execute)


if __name__ == '__main__':
    main()

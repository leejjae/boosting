#!/usr/bin/env python3
"""Restore one WebArena site on its Docker host from its baseline image. Default: print the plan only.

Extends agentprm/host/restore_site.py: shopping_admin, container sets (--set b = name suffix _b, port + 10000),
creation when the container does not exist yet, and --replace-any to replace a container that was created from a
snapshot image rather than the baseline (the old container is stopped and kept under a *_before_restore_* name).

  python3 restore_site.py gitlab --set b --execute --host-addr 172.17.0.1 --replace-any
"""
import argparse
import datetime
import fcntl
import json
import re
import signal
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

SITES = {  # site: (container, image, host port, internal port, shm, readiness path)
    'shopping': ('shopping', 'webarenaimages/shopping_final_0712', 7770, 80, '2g', '/'),
    'shopping_admin': ('shopping_admin', 'webarenaimages/shopping_admin_final_0719', 7780, 80, '2g', '/admin'),
    'gitlab': ('gitlab', 'webarenaimages/gitlab-populated-final', 8023, 8023, '2g', '/users/sign_in'),
    'reddit': ('forum', 'webarenaimages/postmill-populated-exposed-withimg', 9999, 80, '1g', '/'),
}
SET_OFFSET = {'a': 0, 'b': 10000, 'c': 20000}
MAGENTO = ('shopping', 'shopping_admin')


def spec(site, site_set):
    name, image, port, internal, shm, path = SITES[site]
    if site_set != 'a':
        name, port = f'{name}_{site_set}', port + SET_OFFSET[site_set]
    return name, image, port, internal, shm, path


def run(command, timeout=900):
    return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()


def wait_command(command, seconds=600):
    deadline = time.monotonic() + seconds
    while True:
        try:
            run(command, timeout=30)
            return
        except (subprocess.SubprocessError, OSError):
            if time.monotonic() >= deadline:
                raise RuntimeError('Readiness command timed out: ' + str(command[:4]))
            time.sleep(5)


def wait_http(url, seconds=900):
    deadline = time.monotonic() + seconds
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    consecutive = 0
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=10) as response:
                healthy = response.status == 200 and bool(response.read(1024))
            consecutive = consecutive + 1 if healthy else 0
            if consecutive >= 3:
                return
        except Exception:
            consecutive = 0
        time.sleep(5)
    raise RuntimeError('HTTP readiness timed out: ' + url)


def verify_restored(site, name, old, baseline, new_id):
    fresh = json.loads(run(['docker', 'inspect', name]))[0]
    if fresh['Id'] != new_id or fresh['Image'] != baseline['Id'] or not fresh['State']['Running']:
        raise RuntimeError('Restored container identity/state mismatch')
    old_storage = {m.get('Source') for m in (old or {}).get('Mounts', []) if m.get('Source')}
    if any(m.get('Type') == 'bind' or m.get('Source') in old_storage for m in fresh.get('Mounts', [])):
        raise RuntimeError('Restored container reuses prior storage')
    if site in MAGENTO:
        tables = ['customer_entity', 'catalog_product_entity', 'sales_order']
        sql = 'SELECT ' + ','.join('(SELECT COUNT(*) FROM ' + t + ')' for t in tables)
        cmd = ['docker', 'exec', name, 'mysql', '-N', '-B', '-u', 'magentouser', '-pMyPassword', 'magentodb', '-e', sql]
    else:
        tables = ['users', 'projects', 'issues'] if site == 'gitlab' else ['users', 'forums', 'submissions', 'comments']
        sql = 'SELECT ' + ','.join('(SELECT COUNT(*) FROM ' + t + ')' for t in tables)
        cmd = (['docker', 'exec', name, 'gitlab-psql', '-d', 'gitlabhq_production', '-At', '-c', sql] if site == 'gitlab' else
               ['docker', 'exec', '-u', 'postgres', name, 'psql', '-d', 'postmill', '-At', '-c', sql])
    values = run(cmd).splitlines()[-1].replace('|', ' ').split()
    counts = dict(zip(tables, map(int, values)))
    if len(values) != len(tables) or any(v <= 0 for v in counts.values()):
        raise RuntimeError('Restored DB core tables empty or unreadable')
    return {'fresh_image': True, 'isolated_storage': True, 'core_table_counts': counts,
            'scope': 'Fresh baseline image and nonempty core tables; not a row-by-row checksum of the entire database'}


def restore(site, site_set, host_addr, log_path, replace_any, drop_backup=False):
    name, image, port, internal, shm, path = spec(site, site_set)
    try:
        old = json.loads(run(['docker', 'inspect', name]))[0]
    except subprocess.CalledProcessError:
        old = None
    baseline = json.loads(run(['docker', 'image', 'inspect', image]))[0]
    if old is not None:
        if old['Image'] != baseline['Id'] and not replace_any:
            raise RuntimeError('Container image differs from the baseline; pass --replace-any to replace it (it is kept as a backup)')
        if any(m.get('Type') == 'bind' for m in old.get('Mounts', [])):
            raise RuntimeError('Custom bind mounts found; generic image reset is not appropriate')
        bindings = old['HostConfig'].get('PortBindings', {}).get(f'{internal}/tcp', [])
        if not any(x['HostPort'] == str(port) for x in bindings):
            raise RuntimeError('Unexpected site port mapping')
    token = uuid.uuid4().hex[:12]
    backup = f'{name}_before_restore_{token}'
    audit = {'site': site, 'set': site_set, 'container': name, 'port': port, 'baseline_image_id': baseline['Id'],
             'previous_container_id': old['Id'] if old else None, 'previous_image_id': old['Image'] if old else None,
             'backup_container': backup if old else None, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'host_addr': host_addr, 'status': 'starting'}
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = log_path.with_suffix('.tmp')
        temp.write_text(json.dumps(audit, indent=2) + '\n')
        temp.replace(log_path)
    save()
    renamed, new_id = False, None
    try:
        if old is not None:
            if old['State']['Running']:
                run(['docker', 'stop', '--time', '60', old['Id']])
            run(['docker', 'rename', old['Id'], backup])
            renamed = True
        command = ['docker', 'run', '--name', name, '--label', f'webarena.restore={token}', '-p', f'{port}:{internal}', f'--shm-size={shm}', '-d', baseline['Id']]
        if site == 'gitlab':
            command += ['/opt/gitlab/embedded/bin/runsvdir-start']
        new_id = run(command)
        audit['new_container_id'] = new_id
        save()
        if site in MAGENTO:
            mysql = ['docker', 'exec', name, 'mysql', '-u', 'magentouser', '-pMyPassword', 'magentodb']
            wait_command(mysql + ['-e', 'SELECT 1;'])
            run(['docker', 'exec', name, '/var/www/magento2/bin/magento', 'setup:store-config:set', f'--base-url=http://{host_addr}:{port}'])
            run(mysql + ['-e', f"UPDATE core_config_data SET value='http://{host_addr}:{port}/' WHERE path='web/secure/base_url';"])
            run(['docker', 'exec', name, '/var/www/magento2/bin/magento', 'cache:flush'])
        elif site == 'gitlab':
            wait_command(['docker', 'exec', name, 'gitlab-ctl', 'status'], seconds=600)
            run(['docker', 'exec', name, 'sed', '-i', f"s|^external_url.*|external_url 'http://{host_addr}:{port}'|", '/etc/gitlab/gitlab.rb'])
            if port != internal:  # nginx would otherwise listen on the external port inside the container, behind a mapping to `internal`
                run(['docker', 'exec', name, 'sh', '-c', f"grep -q \"^nginx\\['listen_port'\\]\" /etc/gitlab/gitlab.rb || echo \"nginx['listen_port'] = {internal}\" >> /etc/gitlab/gitlab.rb"])
            run(['docker', 'exec', name, 'gitlab-ctl', 'reconfigure'], timeout=900)
        wait_http(f'http://{host_addr}:{port}{path}')
        audit['verification'] = verify_restored(site, name, old, baseline, new_id)
        audit['status'] = 'complete'
        save()
        if drop_backup and old is not None:  # per-trial restores: the replaced container is the previous trial's site, not kept
            run(['docker', 'rm', '-f', old['Id']])
            audit['backup_container'] = None
            audit['backup_dropped'] = old['Id']
            save()
        print(json.dumps(audit, indent=2))
    except BaseException as exc:
        signal.alarm(0)
        audit['status'] = 'failed'
        audit['error'] = str(exc)
        try:
            if new_id is None:  # a failed docker run may create its container before returning an error
                candidates = run(['docker', 'ps', '-aq', '--filter', f'label=webarena.restore={token}']).splitlines()
                if len(candidates) > 1:
                    raise RuntimeError('Ambiguous restore container identity')
                if candidates:
                    new_id = candidates[0]
            if new_id:
                run(['docker', 'rm', '-f', new_id])
            if renamed:
                run(['docker', 'rename', old['Id'], name])
                if old['State']['Running']:
                    run(['docker', 'start', old['Id']])
            audit['rollback'] = 'previous container restored' if renamed else 'nothing to roll back'
        except BaseException as rollback:
            audit['rollback_error'] = str(rollback)
        save()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('site', choices=SITES)
    p.add_argument('--set', dest='site_set', default='a', choices=tuple(SET_OFFSET))
    p.add_argument('--execute', action='store_true')
    p.add_argument('--replace-any', action='store_true', help='replace the container even when its image is not the baseline')
    p.add_argument('--host-addr', default='172.17.0.1', help='Address used by experiment browsers')
    p.add_argument('--audit-dir', type=Path, default=Path('/var/tmp/webarena-restore'))
    p.add_argument('--drop-backup', action='store_true', help='remove the replaced container after a verified restore (per-trial restores)')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9.-]+', args.host_addr):
        p.error('host-addr must be an IPv4 address or hostname')
    name, image, port, internal, shm, path = spec(args.site, args.site_set)
    if not args.execute:
        print(json.dumps({'mode': 'plan_only', 'site': args.site, 'set': args.site_set, 'container': name, 'baseline_image': image, 'port': port,
                          'host_addr': args.host_addr, 'steps': ['verify image/mounts/ports', 'stop and retain old container (if any)',
                                                                 'create fresh baseline container', 'rewrite site URL', 'verify HTTP readiness',
                                                                 'rollback on failure']}, indent=2))
        return
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    with (args.audit_dir / f'{name}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')

        def interrupted(signum, frame):
            raise RuntimeError('Restore interrupted or exceeded the 1800-second deadline')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGALRM, interrupted)
        signal.alarm(1800)
        restore(args.site, args.site_set, args.host_addr, args.audit_dir / f'{name}_{stamp}_{uuid.uuid4().hex[:6]}.json', args.replace_any,
                args.drop_backup)


if __name__ == '__main__':
    main()

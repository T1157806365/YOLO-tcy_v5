#!/usr/bin/env python3
"""Install the exact-source patch; abort on unrecognized local modifications."""
import argparse, hashlib, json, shutil, datetime, os
from pathlib import Path

HERE=Path(__file__).resolve().parent
MANIFEST=json.loads((HERE/'manifest.json').read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def atomic_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+'.top1_2_tmp')
    shutil.copy2(src,tmp);os.replace(tmp,dst)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.')
    p.add_argument('--rollback',type=Path);p.add_argument('--check',action='store_true');args=p.parse_args();root=Path(args.root).resolve()
    if not (root/'aglp_jieou/acri.py').is_file():raise SystemExit(f'Not an aglp_jieou project: {root}')
    if args.rollback:
        backup=args.rollback.resolve(); record=json.loads((backup/'record.json').read_text())
        if Path(record['root'])!=root:raise SystemExit('Backup root does not match --root')
        for rel,old in record['files'].items():
            if rel not in MANIFEST or digest(root/rel)!=MANIFEST[rel]['after']:raise SystemExit(f'Rollback blocked by local edit: {rel}')
            if old is not None and digest(backup/rel)!=old:raise SystemExit(f'Backup hash mismatch: {rel}')
        for rel,old in record['files'].items():
            if old is not None:atomic_copy(backup/rel,root/rel)
            else:(root/rel).unlink()
        print('Rollback complete. Existing training results were not touched.');return
    changes={};bad=[]
    for rel,item in MANIFEST.items():
        if digest(HERE/'patch'/rel)!=item['after']:raise SystemExit(f'Corrupt package: {rel}')
        actual=digest(root/rel)
        if actual==item['after']:continue
        if actual not in item['before']:bad.append(rel)
        else:changes[rel]=actual
    if bad:raise SystemExit('Source mismatch; no files modified. Inspect or provide current files:\n'+'\n'.join(bad))
    if not changes:print('Patch already installed.');return
    print('Files to install:\n'+'\n'.join(changes))
    if args.check:print('Source verification passed. No changes made.');return
    backup=root/'.aglp_jieou_top1_2_backups'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');backup.mkdir(parents=True)
    for rel,old in changes.items():
        if old is not None:atomic_copy(root/rel,backup/rel)
    (backup/'record.json').write_text(json.dumps(dict(root=str(root),files=changes),indent=2))
    done=[]
    try:
        for rel in changes:atomic_copy(HERE/'patch'/rel,root/rel);done.append(rel)
    except BaseException:
        for rel in reversed(done):
            if changes[rel] is not None:atomic_copy(backup/rel,root/rel)
            else:(root/rel).unlink(missing_ok=True)
        raise
    print('Installed. Existing YAML files and all runs/logs are unchanged.');print(f'Backup: {backup}');print(f'Rollback: python {HERE/"install.py"} --root {root} --rollback {backup}')
if __name__=='__main__':main()

"""Explicit workspace creation; migrations are performed only under startup locks."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import core
import jobs
from resource_lock import exclusive
from workspace_backup import plain_path


def initialize(database, create=False):
    database = plain_path(database)
    if not database.exists() and not create:
        raise ValueError('数据库不存在；新建工作区必须显式使用--create。')
    if database.exists() and not database.is_file():
        raise ValueError('数据库路径不是普通文件。')
    if create:
        database.parent.mkdir(parents=True, exist_ok=True)
    core.DATABASE = database
    with exclusive(database.parent / 'server.lock'), exclusive(database.parent / 'worker.lock'), exclusive(database.parent / 'compute.lock'):
        jobs.init()
        with core.connect() as db:
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok' or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('工作区数据库校验失败。')
    return {'database': str(database), 'ready': True}


def main():
    parser = argparse.ArgumentParser(description='显式初始化/迁移本地工作区；服务和worker必须停止。')
    parser.add_argument('--database', type=Path, default=core.DATABASE)
    parser.add_argument('--create', action='store_true', help='允许新建不存在的数据库，已有数据保留')
    args = parser.parse_args()
    try:
        print(json.dumps(initialize(args.database, args.create), ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()

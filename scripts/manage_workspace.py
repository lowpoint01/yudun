"""Back up, verify, or restore a trusted local Yudun workspace without overwriting."""
from pathlib import Path
import argparse
import json
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from workspace_backup import backup, verify, restore


def main():
    parser = argparse.ArgumentParser(description='语盾本地工作区备份恢复；停止worker后备份，只恢复到新目录。')
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('backup', help='一致性备份数据库和已登记任务制品')
    create.add_argument('--database', type=Path, default=ROOT / 'workspace/review.sqlite3')
    create.add_argument('--destination', type=Path, required=True)
    check = commands.add_parser('verify', help='逐成员校验并核对数据库登记关系')
    check.add_argument('--backup', type=Path, required=True)
    check.add_argument('--sha256', help='独立记录的清单摘要；建议恢复时提供')
    recover = commands.add_parser('restore', help='恢复到不存在的新目录，不覆盖原库或自动重放任务')
    recover.add_argument('--backup', type=Path, required=True)
    recover.add_argument('--destination', type=Path, required=True)
    recover.add_argument('--sha256', help='独立记录的清单摘要')
    args = parser.parse_args()
    try:
        if args.command == 'backup':
            result = backup(args.database, args.destination)
        elif args.command == 'verify':
            result = verify(args.backup, args.sha256)
        else:
            result = restore(args.backup, args.destination, args.sha256)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps({'ok': True, **result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

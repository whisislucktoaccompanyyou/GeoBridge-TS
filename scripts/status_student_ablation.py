#!/usr/bin/env python3
"""Display training ETA without torch or GPU initialization."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


def duration(seconds):
    hours, rest = divmod(max(0, int(seconds)), 3600)
    return f'{hours}小时{rest//60:02d}分{rest%60:02d}秒'


def show(folder):
    path = Path(folder)/'status.json'
    if not path.exists():
        print('尚未开始或正在读取预热权重；日志：'+str(Path(folder)/'console.log'))
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    state = data['state']
    alive = True
    if state == 'running':
        try:
            os.kill(data['pid'], 0)
        except ProcessLookupError:
            alive = False
        except PermissionError:
            pass
    print('状态：'+({'running': '运行中' if alive else '进程已退出，请检查日志并用原命令续跑',
                    'complete': 'S0/S1/S2全部完成', 'failed': '失败或中断'}[state]))
    print(f'阶段：{data["phase"]}')
    if data.get('group'):
        print(f'当前组：{data["group"]} {data["step"]}/{data["group_steps"]}步')
    print(f'总进度：{data["done"]}/{data["total"]}步（{data["percent"]:.1f}%）')
    if state == 'running' and alive:
        remaining = max(0, (datetime.fromisoformat(data['estimated_finish'])-
                            datetime.now(ZoneInfo('Asia/Shanghai'))).total_seconds())
        print(f'已用（本次进程）：{duration(data["elapsed_seconds"])}；预计剩余：{duration(remaining)}')
        print('预计结束：'+datetime.fromisoformat(data['estimated_finish']).strftime('%Y-%m-%d %H:%M:%S')+'（北京时间）')
        print('每步秒数：'+'；'.join(f'{g} {v:.3f}秒'+(' 实测' if g in data['measured_groups'] else ' 暂估')
                                 for g, v in data['seconds_per_step'].items()))
        if not data['measured_groups']:
            print('准备阶段耗时另计；训练后自动校准预计完成时间。')
    if data.get('best_validation') is not None:
        print(f'最近一次最佳验证Dice：{data["best_validation"]:.4%}（第{data["best_step"]}步）')
    if state == 'failed':
        print('错误：'+data.get('error', '详见日志'))
    print('最后更新：'+data['time'])
    print('日志：'+str(Path(folder)/'console.log'))
    print('结果：'+str(Path(folder)/'结果说明.md'))


if __name__ == '__main__':
    default = Path(__file__).resolve().parents[1]/'runs/geobridge_ts/student_ablation_8k_20261215'
    show(sys.argv[1] if len(sys.argv) > 1 else default)

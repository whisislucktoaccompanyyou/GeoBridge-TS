#!/usr/bin/env python3
"""Read persisted progress without importing torch or touching the GPU."""
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


def show(folder):
    folder=Path(folder)
    progress=folder/'progress.json'
    status=folder/'status.json'
    if not status.exists():
        print(f'尚未开始或正在启动。日志：{folder}/console.log')
        return
    state=json.loads(status.read_text())
    data=json.loads(progress.read_text()) if progress.exists() else {}
    print('状态：'+{'running':'运行中','complete':'两种方法均已完成','failed':'失败'}.get(state['state'],state['state']))
    if state['state']=='failed': print('错误：'+state.get('error','详见日志'))
    if state['state']=='running':
        print(f"阶段：{data.get('phase','初始化')}  {data.get('done',0)}/{data.get('total','?')}（{data.get('percent',0)}%）")
        if data.get('estimated_finish'):
            finish=datetime.fromisoformat(data['estimated_finish'])
            now=datetime.now(ZoneInfo('Asia/Shanghai'))
            remaining=max(0,int((finish-now).total_seconds()))
            hours,rest=divmod(remaining,3600)
            print(f'预计剩余：{hours}小时{rest//60}分钟；预计结束：{finish:%Y-%m-%d %H:%M:%S}（北京时间，随实测更新）')
        print('最后更新：'+data.get('time','未知'))
    print('结果：'+state.get('results_dir',data.get('results_dir','详见 comparison_launch.json')))
    print(f'日志：{folder}/console.log')


if __name__=='__main__':
    show(sys.argv[1])

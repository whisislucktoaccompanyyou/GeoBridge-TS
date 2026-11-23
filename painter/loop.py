"""One-image tool loop. The model observes; the server only renders its coordinates."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configuration import load_config
from pseudo_labels.gateway import http_request, scrub_response
from painter.tools import VesselCanvas


PROMPT = """你将通过工具为所附眼底图绘制精确血管掩膜。原图路径和试验目录会在执行Python时通过环境变量 IMAGE_PATH、WORK_DIR 提供。
可以反复裁切、放大观察，并用Python按你确定的坐标精确描边、保存 mask.png。不要使用自动阈值、边缘检测、血管增强或分割模型代替你的视觉判断。
坐标使用原图像素，左上角为原点。无法可靠判断的位置不要绘制。完成后调用finish。"""

TOOLS = [
    {'type': 'function', 'name': 'view_region', 'description': '查看原图指定区域',
     'parameters': {'type': 'object', 'properties': {'region': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 4, 'maxItems': 4}}, 'required': ['region']}},
    {'type': 'function', 'name': 'paint', 'description': '把已确定的血管坐标画入掩膜',
     'parameters': {'type': 'object', 'properties': {'strokes': {'type': 'array'}}, 'required': ['strokes']}},
    {'type': 'function', 'name': 'preview', 'description': '查看当前掩膜与原图叠加',
     'parameters': {'type': 'object', 'properties': {'region': {'type': 'array', 'items': {'type': 'integer'}, 'minItems': 4, 'maxItems': 4}}, 'required': ['region']}},
    {'type': 'function', 'name': 'execute_python', 'description': '在试验目录执行Python，以裁切、精确描边并保存mask.png',
     'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}, 'required': ['code']}},
    {'type': 'function', 'name': 'finish', 'description': '确认当前图已完成', 'parameters': {'type': 'object', 'properties': {}}},
]


def tool_calls(response):
    calls = []
    for item in response.get('output', []):
        if item.get('type') == 'function_call':
            calls.append(item)
    return calls


def execute(canvas, call):
    arguments = json.loads(call.get('arguments') or '{}')
    name = call['name']
    if name == 'view_region':
        result = canvas.view(arguments['region'])
    elif name == 'paint':
        result = canvas.paint(arguments['strokes'])
    elif name == 'preview':
        result = canvas.preview(arguments['region'])
    elif name == 'execute_python':
        result = canvas.execute_python(arguments['code'])
    elif name == 'finish':
        result = canvas.finish()
    else:
        raise ValueError(f'不允许的工具: {name}')
    return result


def run_trial(cfg, image, output, max_turns):
    gateway = cfg['gateway']
    canvas = VesselCanvas(image, output)
    image_url = __import__('painter.tools', fromlist=['encode_png']).encode_png(canvas.source)
    sent = 0
    tool_outputs = []
    for turn in range(1, max_turns + 1):
        if sent >= gateway['max_requests']:
            raise RuntimeError('达到gateway.max_requests，已停止')
        content = [{'type': 'input_text', 'text': PROMPT}, {'type': 'input_image', 'image_url': image_url}]
        if tool_outputs:
            content.append({'type': 'input_text', 'text': json.dumps(tool_outputs, ensure_ascii=False)})
        body = {'model': gateway['model'], 'tools': TOOLS, 'input': [{'role': 'user', 'content': content}]}
        headers = {gateway['auth_header']: gateway['auth_prefix'] + gateway['api_key'], 'Content-Type': 'application/json'}
        status, _, blob = http_request(gateway['request_url'], 'POST', json.dumps(body).encode(), headers, gateway)
        sent += 1
        if status != 200:
            detail = blob.decode('utf-8', errors='replace')[:1000]
            raise RuntimeError(f'中转站HTTP {status}: {detail}')
        response = scrub_response(json.loads(blob), gateway['api_key'])
        folder = Path(output) / 'responses'
        folder.mkdir(exist_ok=True)
        (folder / f'{turn:03d}.json').write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding='utf-8')
        calls = tool_calls(response)
        if not calls:
            return dict(finished=False, reason='模型没有调用工具', turns=turn, requests=sent)
        for call in calls:
            result = execute(canvas, call)
            returned = {k: v for k, v in result.items() if k != 'image'}
            tool_outputs.append(dict(tool=call['name'], result=returned))
            if call['name'] == 'finish':
                return dict(finished=True, turns=turn, requests=sent, **result)
    return dict(finished=False, reason='达到单张轮数上限', turns=max_turns, requests=sent)


def main():
    parser = argparse.ArgumentParser(description='单张工具绘图试验，不进入训练清单')
    parser.add_argument('--config', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-turns', type=int, default=25)
    args = parser.parse_args()
    print(json.dumps(run_trial(load_config(args.config), args.image, args.output, args.max_turns), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

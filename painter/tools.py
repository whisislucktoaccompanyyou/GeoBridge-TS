"""Render only coordinates supplied by the model. Never infer vessels."""
import base64
import io
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def load_rgb(path):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    return image


def encode_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def require_box(value, width, height):
    if not isinstance(value, list) or len(value) != 4 or any(type(v) is not int for v in value):
        raise ValueError('region必须是[x,y,width,height]整数')
    x, y, box_width, box_height = value
    if min(box_width, box_height) < 1:
        raise ValueError('region尺寸必须为正')
    x, y = max(0, min(x, width - 1)), max(0, min(y, height - 1))
    box_width, box_height = min(box_width, width - x), min(box_height, height - y)
    return x, y, box_width, box_height


def require_points(points, width, height):
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError('至少需要两个点')
    result = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or any(type(v) is not int for v in point):
            raise ValueError('坐标必须是整数[x,y]')
        x, y = point
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError('坐标超出原图')
        result.append((x, y))
    return result


class VesselCanvas:
    def __init__(self, image_path, output_dir):
        self.image_path = str(Path(image_path).resolve())
        self.source = load_rgb(image_path)
        self.width, self.height = self.source.size
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.mask = Image.new('L', self.source.size, 0)
        self.turn = 0

    def view(self, region, max_side=768):
        x, y, width, height = require_box(region, self.width, self.height)
        crop = self.source.crop((x, y, x + width, y + height))
        scale = min(1, max_side / max(width, height))
        if scale != 1:
            crop = crop.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BOX)
        path = self.output / f'view_{self.turn:03d}.png'
        crop.save(path, format='PNG')
        return dict(image=encode_png(crop), region=[x, y, width, height], displayed_size=list(crop.size), coordinate_scale=scale)

    def paint(self, strokes):
        if not isinstance(strokes, list) or not strokes:
            raise ValueError('strokes必须是非空列表')
        draw = ImageDraw.Draw(self.mask)
        painted = 0
        for stroke in strokes:
            if not isinstance(stroke, dict):
                raise ValueError('stroke必须是对象')
            points = require_points(stroke.get('points'), self.width, self.height)
            kind = stroke.get('type', 'polyline')
            if kind == 'polyline':
                width = stroke.get('width', 1)
                if type(width) is not int or not 1 <= width <= 64:
                    raise ValueError('线宽必须是1到64的整数')
                draw.line(points, fill=255, width=width, joint='curve')
                painted += len(points)
            elif kind == 'polygon':
                if len(points) < 3:
                    raise ValueError('polygon至少三个点')
                draw.polygon(points, fill=255)
                painted += len(points)
            else:
                raise ValueError('stroke type仅支持polyline或polygon')
        self.turn += 1
        path = self.output / 'mask.png'
        self.mask.save(path, format='PNG')
        return dict(painted_points=painted, turn=self.turn, mask_path=str(path))

    def preview(self, region):
        x, y, width, height = require_box(region, self.width, self.height)
        image = np.asarray(self.source.crop((x, y, x + width, y + height))).copy()
        mask = np.asarray(self.mask.crop((x, y, x + width, y + height))) > 0
        image[mask] = (image[mask] * .5 + np.array([0, 255, 0]) * .5).astype(np.uint8)
        preview = Image.fromarray(image)
        path = self.output / f'preview_{self.turn:03d}.png'
        preview.save(path, format='PNG')
        return dict(image=encode_png(preview), region=[x, y, width, height])

    def execute_python(self, code):
        if not isinstance(code, str) or not code.strip():
            raise ValueError('code必须是非空字符串')
        if len(code.encode()) > 500000:
            raise ValueError('代码超过500KB')
        script = self.output / 'model_generated.py'
        script.write_text(code, encoding='utf-8')
        env = dict(os.environ, IMAGE_PATH=self.image_path, WORK_DIR=str(self.output))
        completed = subprocess.run([sys.executable, '-I', str(script)], cwd=self.output, env=env,
                                   capture_output=True, text=True, timeout=120)
        return dict(returncode=completed.returncode, stdout=completed.stdout[-4000:], stderr=completed.stderr[-4000:])

    def finish(self):
        array = np.asarray(self.mask)
        if not np.isin(array, [0, 255]).all():
            raise ValueError('掩膜不是二值图')
        path = self.output / 'mask.png'
        self.mask.save(path, format='PNG')
        return dict(width=self.width, height=self.height, foreground_pixels=int((array > 0).sum()), mask_path=str(path))

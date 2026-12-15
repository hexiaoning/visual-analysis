"""One-photo, offline research generator for inspecting plausible facial appearances.

Only a local model and the supplied photograph are used. Hypotheses and
correlations are exploratory. They cannot establish identity or completeness.
"""
import argparse
import base64
import hashlib
from html import escape
from pathlib import Path

import cv2
import numpy as np

from portrait_screen_hypotheses import _bytes, _check, blur, expose, replay


def luminance(image):
    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)


def normalize(y):
    band = blur(y, 2.)-blur(y, 16.)
    return _bytes(127.+48.*band/np.sqrt(blur(band*band, 9.)+24.))


def register(observation, prior):
    """Fit bounded smooth displacement at the scale supported by the observation."""
    _check(observation)
    _check(prior)
    a, b = normalize(luminance(observation)), normalize(luminance(prior))

    def half(x):
        return cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(half(a), half(b), None, .5, 3, 19, 3, 7, 1.5, 0)
    flow = blur(cv2.resize(flow, (512, 512))*2., 7.)
    flow *= np.minimum(1., 8./np.maximum(np.linalg.norm(flow, axis=2, keepdims=True), .01))
    yy, xx = np.indices(a.shape, dtype=np.float32)
    return cv2.remap(prior, xx+flow[:, :, 0], yy+flow[:, :, 1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


REGIONS = {"left": (193, 240, 54, 31), "right": (319, 240, 54, 31),
           "nose": (256, 309, 48, 38), "mouth": (256, 373, 75, 37)}


def band(image, scales):
    _check(image)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    a, b = scales
    return blur(y, a)-blur(y, b)


def agreement(a, b):
    def cosine(x, y):
        s, t = x-x.mean(), y-y.mean()
        return float(np.clip((s*t).sum()/max(1.e-6, np.sqrt((s*s).sum()*(t*t).sum())), -1., 1.))
    out = {}
    for name, (x, y, w, h) in REGIONS.items():
        sl = np.s_[y-h:y+h, x-w:x+w]
        out[name] = cosine(a[sl], b[sl])
    return out


def distance(a, b):
    # Permit two pixels of jitter when testing whether two restored faces differ.
    def one(left, right):
        values = {}
        for name, (x, y, w, h) in REGIONS.items():
            center = left[y-h:y+h, x-w:x+w]
            context = right[y-h-2:y+h+2, x-w-2:x+w+2]
            if min(center.std(), context.std()) < .5:
                values[name] = 0.
            else:
                sim = float(cv2.matchTemplate(context, center, cv2.TM_CCOEFF_NORMED).max())
                values[name] = max(0., 1.-sim)
        return values
    l, r = one(a, b), one(b, a)
    return {k: min(l[k], r[k]) for k in l}


def condition(crop):
    _check(crop)
    x = cv2.resize(crop, (60, 60), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(x, (5, 5), .78)
    signal = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    low = blur(signal, 26.)
    flat = (signal+28.)/(low+28.)
    mask = np.s_[205:398, 146:367]
    mid = np.median(signal[mask], axis=(0, 1))
    # Compare additive and multiplicative explanations of the lighting.
    base = np.maximum(0., signal-mid+np.float32([102, 119, 146]))
    local = np.float32([106, 128, 154])*np.clip(flat, .45, 1.45)
    return _bytes(.52*base+.48*local)


def recover(crop, aligned):
    signal = blur(crop.astype(np.float32), 4.)
    yy, xx = np.indices(signal.shape[:2], dtype=np.float32)
    area = np.clip((231.-np.hypot((xx-256)*1.17, yy-293))/70., 0., 1.)
    anchor = np.median(signal[area == 1.], axis=0)
    # Preserve the low-frequency source contrast and background without copying the screen grid.
    gain = np.clip(120./np.maximum(65., anchor), .72, 1.4)
    neutral = signal*gain
    adapted = neutral*.55+.45*(signal-anchor+np.float32([115, 130, 151]))
    blend = .70*area+.06
    z = aligned.astype(np.float32)
    low = blur(z, 4.)
    guide = blur(adapted, 3.)
    return _bytes(blend[:, :, None]*low+(1.-blend[:, :, None])*guide+(z-low)*(.6+.45*area[:, :, None]))


def trial(crop, generate):
    """Produce distinct lighting hypotheses with a fixed single-image generator."""
    observed = band(crop, (4., 16.))
    a = expose(crop, 48)
    b = condition(crop)
    for name, x, flip in (("tone", a, False), ("illumination", b, True),
                          ("mixed", cv2.addWeighted(a, .42, b, .58, 0.), False)):
        y = cv2.flip(generate(cv2.flip(x, 1)), 1) if flip else generate(x)
        aligned = register(crop, y)
        z = recover(crop, aligned)
        local = agreement(observed, band(aligned, (4., 16.)))
        _, stats = replay(crop, z)
        stats['local'] = local
        stats['mean'] = float(np.mean(list(local.values())))
        stats['min'] = min(local.values())
        stats['pre_detail'] = float(np.std(band(aligned, (.65, 2.2))[180:399, 134:376]))
        yield name, z, stats


def supported(stats):
    """Conservative screening rules, not a probability or an identity decision."""
    return (stats['mean'] >= .70 and stats['min'] >= .40
            and .95 <= stats['pre_detail'] <= 7.5
            and stats['correlation'] >= .80 and .95 <= stats['detail'] <= 7.5)


def choose(proposals):
    """Keep a second hypothesis only when local appearance differs after alignment."""
    ranked = sorted((row for row in proposals if supported(row[2])),
                    key=lambda r: r[2]['mean'], reverse=True)
    kept, gaps = [], {}
    for name, photo, stats in ranked:
        if kept:
            delta = distance(band(kept[0][1], (1.4, 7.)), band(photo, (1.4, 7.)))
            gaps[name] = delta
            if max(delta.values()) < .18 or np.mean(list(delta.values())) < .08:
                continue
        kept.append((name, photo, stats))
        if len(kept) == 2:
            break
    return kept, gaps

def _image(pic, label):
    ok, data = cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError("Could not encode report preview")
    return f'<img alt="{escape(label)}" src="data:image/jpeg;base64,{base64.b64encode(data).decode()}">'


def section(label, crop, kept, gaps):
    """Embed local previews only. Render the replay of each actual selected candidate."""
    parts = [f'<section><h2>{escape(label)}</h2><main>',
             '<article><h3>输入 · 对齐裁切</h3>', _image(crop, '输入'),
             '<p>由原图定位人脸并对齐。右侧生成图可能改变眼睑、牙齿、眼镜及肤色。</p></article>']
    if not kept:
        parts.append('<article><h3>没有通过筛选的候选</h3><p>此输入的支持证据不足。</p></article>')
    names = {"left": "图左眼", "right": "图右眼", "nose": "鼻部", "mouth": "嘴部"}
    for index, (name, pixels, stats) in enumerate(kept):
        simulated, scores = replay(crop, pixels)
        title = f'候选 {index+1} · AI 生成'
        parts += [f'<article><h3>{title}</h3>', _image(pixels, title),
                  f"<p>四区平均吻合度 <b>{stats['mean']:.3f}</b>　细节强度 <b>{scores['detail']:.2f}</b></p>",
                  '<div class="regions">']
        for key, region in names.items():
            parts.append(f"<span>{region} {stats['local'][key]:.3f}</span>")
        parts += ['</div>', f"<h4>模糊回放 · 结构相关 {scores['correlation']:.3f} · σ {scores['sigma']}</h4>",
                  _image(simulated, '模糊回放'), '</article>']
    parts.append('</main>')
    if len(kept) == 2:
        delta = gaps[kept[1][0]]
        region = max(delta, key=delta.get)
        parts.append(f'<p>两张候选差异最大的位置为{names[region]}，局部差异值 {delta[region]:.3f}。'
                     '差异可能由生成伪影造成。</p>')
    parts.append('</section>')
    return ''.join(parts)


def document(sections):
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>单图人像候选与模糊回放</title>
<style>body{background:#eff4fb;color:#17304d;font:16px/1.65 system-ui;margin:4vw auto;max-width:1450px;padding:0 3vw}
section{background:white;border-radius:18px;margin:2rem 0;padding:2vw}h1,h2,h3,h4{margin:.5em 0}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:1.3vw}img{width:100%;border-radius:9px;display:block}
b,h4{color:#175cac}.regions{display:grid;grid-template-columns:1fr 1fr;gap:4px;font-variant-numeric:tabular-nums}
span{background:#edf5fe;border-radius:5px;padding:5px}aside{border-left:4px solid #c17514;padding-left:14px}
@media(max-width:800px){main{display:block}article{margin-bottom:2rem}}</style>
<b>VISUAL ANALYSIS　 /　离线研究</b>
<h1>单图人像候选与模糊回放</h1><aside>生成假设仅供对照。没有清晰原片，无法确认真实外观。
分数衡量图像结构，不代表身份概率。候选顺序依据四区平均吻合度。</aside>
<p><strong>配对测试提醒</strong>　另取 13 张有原片的开发图，每张生成 3 个预测。39 个预测的细节边缘与原片的一致性均低于各自的模糊输入，0 张通过全部质量门槛。生成图即使看起来清晰、粗轮廓吻合，也可能改变五官。请勿据此确认身份。</p>""" + ''.join(sections) + """
<h2>如何看这些分数</h2>
<p>每张照片独立生成。固定模型在不同光照和镜像条件下给出三个预测。先做最多 8 像素的平滑局部配准，
在融合原图颜色前，对齐后比较双眼、鼻、嘴在 4 至 16 像素尺度间的灰度变化，报告相关系数，范围为 −1 至 1。
输出包含来自原图的低频颜色。回放对输出做高斯模糊和全局色调匹配，取 0 至 10 像素中结构相关最高的尺度。
回放受配准和混合影响，不能独立验证生成外观。</p>
<p>细节强度为面部 0.65 和 2.2 像素尺度之差的均方根，单位为灰度级，噪声也可能让它升高。
四区平均至少 0.70，最低至少 0.40，回放至少 0.80，生成和输出细节强度均在 0.95 至 7.5 之间才参与排序。
比较两图时允许局部平移 2 像素，差异取 1 减去最佳相关系数，双向取小值。
四区平均差异至少 0.08 且最大差异至少 0.18 才保留第二张。这些筛选阈值是实验设置，未经人眼校准。</p></html>"""


def report(sources, models, output):
    from portrait_screen_alignment import align_screen
    from restore_portrait_set import align, restore, session

    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    net = session(models / 'gfpgan-v1.4-fp32.onnx')
    sections = []
    for source in sources:
        photo = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), 1)
        if photo is None:
            raise ValueError(f"Cannot decode {source}")
        crop, _ = align_screen(photo, lambda view: align(view, models))
        rows = list(trial(crop, lambda x: restore(net, x)))
        kept, gaps = choose(rows)
        sections.append(section(source.name, crop, kept, gaps))
        for name, pixels, stats in kept:
            print(source.name, name, hashlib.sha256(pixels.tobytes()).hexdigest(),
                  stats["mean"], stats["detail"], flush=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(document(sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    report(args.images, args.models, args.output)

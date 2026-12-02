# -*- coding: utf-8 -*-
"""尾灯识别 Agent 网页入口。

gradio 网页 + OpenAI 兼容 LLM API（requests 直连，配置见 agent_config.json）
+ 工具 recognize_image（包 carident.pipeline.recognize）。LLM 只解释结构化结果，
视觉判别仍由 ArcFace+FAISS 流水线完成。支持的车型系列从特征库 meta 动态读取。

用法（carident 环境）:
    python agent_app.py            # http://127.0.0.1:7860
配置:
    复制 agent_config.example.json 为 agent_config.json，填 base_url/api_key/model。
    环境变量 AGENT_BASE_URL/AGENT_API_KEY/AGENT_MODEL 优先于文件。
"""
import contextlib
import io
import json
import os
import re
import sys

import requests
from carident.paths import PROJECT_ROOT

CONFIG_PATH = os.path.join(PROJECT_ROOT, "agent_config.json")
MAX_ROUNDS = 5  # 工具调用轮数上限，防失控
TIMEOUT = 180   # 单次 API 请求超时（秒），识别含模型加载可能较慢


def load_config():
    """读 agent_config.json，环境变量 AGENT_* 优先。"""
    cfg = {"base_url": "", "api_key": "", "model": ""}
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if k in cfg})
    for k, env in (("base_url", "AGENT_BASE_URL"), ("api_key", "AGENT_API_KEY"), ("model", "AGENT_MODEL")):
        if os.environ.get(env):
            cfg[k] = os.environ[env]
    return cfg


SYSTEM_PROMPT_TEMPLATE = """你是汽车尾灯车型识别系统的问答助手。系统只通过尾灯识别车型（非尾部或检测不到尾灯则不识别），
底层是 ResNet50+ArcFace 特征 + FAISS 检索（图像检索，非分类）。{series_summary}

用户上传图片后，你调用 recognize_image 工具识别（image_path 从用户消息里的
[用户上传图片路径: ...] 取），然后用中文通俗解释结果。工具返回 results 数组，每辆车一项：
- make_model: 车型；year_range: 年份范围；lit: 尾灯是否点亮
- confidence: 相似度（cosine，0~1）；topk: 最相似的前几个库样本及其相似度
- "result": "未识别到车尾灯" 表示检测环节（漏检车辆/尾灯/非尾部朝向）没走通

解释原则（务必遵守）：
1. confidence 是相似度不是概率。若 topk 里不同车型相似度挤在一起（差距 < 0.03），
   必须说明"结果存疑，两个候选很接近"，不要把 top1 说成确定答案。
2. "未识别到车尾灯"要解释为检测环节问题（车辆漏检/尾灯漏检/朝向非尾部），
   而不是"这车没有尾灯"；可说明这是系统当前主要短板（开放环境下未识别率可能接近一半）。
3. 如实报告置信度数值和候选，不夸大不隐藏。库外车型会被强行归到最像的一个，
   若用户问的车不在返回的候选里，明确说明可能不支持。
4. 图片相关的问题一律先调工具看结果，不要凭空猜测图片内容（你看不到图）。"""


def _series_summary(max_show=20):
    """从特征库 meta 动态生成支持系列摘要（库可能很大，只展示前 N 个）。"""
    meta_path = os.path.join(PROJECT_ROOT, "data", "features", "taillight_meta.json")
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        series = sorted({m["model_series"] for m in meta})
    except Exception:
        series = []
    if not series:
        return "当前特征库为空或尚未构建，请先建库。"
    shown = ", ".join(series[:max_show])
    more = " 等" if len(series) > max_show else ""
    return f"当前库支持 {len(series)} 个车型系列，例如：{shown}{more}。"


def build_system_prompt():
    return SYSTEM_PROMPT_TEMPLATE.format(series_summary=_series_summary())

TOOLS_SPEC = [{
    "type": "function",
    "function": {
        "name": "recognize_image",
        "description": "对图片做尾灯车型识别，返回每辆车的识别结果（车型/年份/置信度/亮灭/topk）"
                       "及标注图路径。检测不到尾灯时返回'未识别到车尾灯'。",
        "parameters": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "图片文件路径，取用户消息中的 [用户上传图片路径: ...]"}
            },
            "required": ["image_path"],
        },
    },
}]


def _recognize_image(image_path):
    """工具：调 carident.pipeline.recognize.recognize()，返回结构化结果 + 标注图路径。"""
    from carident.pipeline.recognize import recognize  # 延迟导入，避免界面启动就加载模型
    if not os.path.exists(image_path):
        return {"error": f"图片不存在: {image_path}"}
    with contextlib.redirect_stdout(io.StringIO()):  # 抑制 recognize 的 print
        results = recognize(image_path)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    ann = os.path.join(os.path.splitext(image_path)[0] + "_recognize", f"{stem}_recognize.jpg")
    return {"results": results, "annotated_image": ann if os.path.exists(ann) else None}


TOOL_FUNCS = {"recognize_image": _recognize_image}


def _chat_request(cfg, messages):
    r = requests.post(
        f"{cfg['base_url'].rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {cfg['api_key']}"},
        json={"model": cfg["model"], "messages": messages, "tools": TOOLS_SPEC},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def run_agent(messages):
    """tool-calling 循环。messages 为完整对话（含 system），原地追加并返回 (回复, messages)。
    所有出口（含报错/未配置）都把回复 append 进 messages，保证聊天窗能看到。"""
    def finish(reply):
        messages.append({"role": "assistant", "content": reply})
        return reply, messages

    cfg = load_config()
    if not cfg["api_key"] or "填" in cfg["api_key"]:
        return finish("尚未配置 API。请复制 agent_config.example.json 为 agent_config.json，"
                      "填 base_url / api_key / model（或设 AGENT_API_KEY 等环境变量），然后重启。")
    if not (cfg["base_url"] and cfg["model"]):
        return finish("配置不完整：agent_config.json 里 base_url / model 不能为空。")
    for _ in range(MAX_ROUNDS):
        try:
            msg = _chat_request(cfg, messages)
        except requests.RequestException as e:
            return finish(f"API 请求失败：{e}")
        except (ValueError, KeyError, IndexError) as e:  # 200 但 body 非预期格式
            return finish(f"API 返回格式异常（检查 base_url/model 是否正确）：{e}")
        if msg.get("tool_calls"):
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": msg["tool_calls"]})
            for tc in msg["tool_calls"]:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                    result = TOOL_FUNCS[tc["function"]["name"]](**args)
                except Exception as e:  # 工具失败也回填，让 LLM 向用户说明
                    result = {"error": f"工具执行失败: {e}"}
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": json.dumps(result, ensure_ascii=False)[:8000]})
            continue
        return finish(msg.get("content") or "（模型未返回内容）")
    return finish("工具调用轮数超上限，请换个问法或直接用 python recognize.py 识别。")


def _last_annotated(messages):
    """只看最近一条 tool 消息的标注图路径（展示用）。

    不往前回溯：最新一次识别没产标注图时，旧图的标注框对应的是上一张图，
    展示出来会误导（旧图"复活"在新回复旁边）。
    """
    for m in reversed(messages):
        if m.get("role") == "tool":
            try:
                d = json.loads(m["content"])
            except (json.JSONDecodeError, TypeError):
                return None
            return d.get("annotated_image")
    return None


def _display(messages):
    """聊天窗显示：只留用户/助手文本消息（工具调用中间消息 content 为空，排除）；
    用户消息里的内部图片路径替换成占位标记，不暴露临时路径。"""
    out = []
    for m in messages:
        if m["role"] == "user":
            out.append({**m, "content": re.sub(r"\[用户上传图片路径: .*\]", "📷 已上传图片", m["content"])})
        elif m["role"] == "assistant" and m.get("content"):
            out.append(m)
    return out


def build_ui():
    import gradio as gr

    def on_submit(message, image_path, history):
        message = (message or "").strip()
        if not message and not image_path:
            yield history, history, "", gr.update(), gr.update()
            return
        user_content = message or "请识别这张图。"
        if image_path:
            user_content += f"\n[用户上传图片路径: {image_path}]"
        history.append({"role": "user", "content": user_content})
        yield _display(history), history, "", gr.update(), gr.update()
        _, history = run_agent(history)
        ann = _last_annotated(history)
        yield _display(history), history, "", None, ann  # None 清空旧标注图；图片用后清空，追问不再重复识别

    with gr.Blocks(title="尾灯车型识别 Agent") as demo:
        gr.Markdown("## 汽车尾灯车型识别 Agent\n上传图片提问，支持 19 个车型系列；识别由本地流水线完成，AI 只做解释。")
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="filepath", label="上传车辆图片")
                txt_in = gr.Textbox(label="提问", placeholder="例如：这是什么车？尾灯亮了吗？")
            with gr.Column():
                chat = gr.Chatbot(label="对话", height=480)
                ann_out = gr.Image(label="识别标注图（红框=亮灯 绿框=灭灯）")
        state = gr.State([{"role": "system", "content": build_system_prompt()}])
        txt_in.submit(on_submit, [txt_in, img_in, state], [chat, state, txt_in, img_in, ann_out])
        btn = gr.Button("发送")
        btn.click(on_submit, [txt_in, img_in, state], [chat, state, txt_in, img_in, ann_out])
    return demo


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description="尾灯车型识别 Agent 网页入口").parse_args()
    build_ui().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)

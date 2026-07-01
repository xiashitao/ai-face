import os
import json
import re
import ssl

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import httpx

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

SYSTEM_PROMPT = """你是一个专业且风趣的AI颜值分析师。用户会给你一张人脸照片，请你从多个维度进行分析打分。

请严格按照以下JSON格式返回结果，不要返回任何其他内容：
{
  "total_score": <1-100的整数>,
  "dimensions": {
    "五官精致度": <1-100的整数>,
    "面部对称性": <1-100的整数>,
    "肤质状态": <1-100的整数>,
    "气质魅力": <1-100的整数>,
    "上镜指数": <1-100的整数>
  },
  "celebrity_match": "<与哪个明星有几分相似，要具体说出明星名字和相似点>",
  "highlights": ["<亮点1>", "<亮点2>", "<亮点3>"],
  "fun_comment": "<一段100字以内的趣味点评，要幽默有趣，可以适当夸张，让人看了开心>",
  "style_tag": "<一个4-6字的风格标签，如'阳光运动型'、'知性优雅型'、'高冷禁欲系'>"
}

打分要求：
- 分数要有区分度，不要都给80-90分，要敢于给出60-100之间各种分数
- 点评要真诚有趣，不要过于套路化
- 明星对比要具体，可以是中国或国际明星
- 亮点要具体到五官特征或气质特点
- 只返回JSON，不要有任何前缀后缀说明文字"""


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/analyze")
async def analyze(request: Request):
    body = await request.json()
    image_data = body.get("image", "")

    if not image_data:
        return JSONResponse({"error": "没有收到图片数据"}, status_code=400)

    if not DASHSCOPE_API_KEY:
        return JSONResponse({"error": "未配置 DASHSCOPE_API_KEY 环境变量"}, status_code=500)

    if image_data.startswith("data:image"):
        image_data = image_data.split(",", 1)[1]

    payload = {
        "model": "qwen-vl-max",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_data}"},
                    },
                    {
                        "type": "text",
                        "text": "请分析这张照片中的人脸，给出颜值评分和趣味点评。",
                    },
                ],
            },
        ],
    }

    try:
        async with httpx.AsyncClient(verify=False, timeout=60) as client:
            resp = await client.post(
                API_URL,
                headers={
                    "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if resp.status_code != 200:
            return JSONResponse(
                {"error": f"模型调用失败({resp.status_code}): {resp.text}"}, status_code=500
            )

        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        text = text.strip()

        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            result = json.loads(json_match.group())
        else:
            result = json.loads(text)

        return JSONResponse(result)

    except json.JSONDecodeError:
        return JSONResponse({"error": "AI返回了无法解析的结果，请重试"}, status_code=500)
    except Exception as e:
        return JSONResponse({"error": f"分析失败: {str(e)}"}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)

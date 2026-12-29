from openai import OpenAI
import json
from dotenv import load_dotenv
import os

load_dotenv()

# 初始化客户端，兼容 DeepSeek / 其他大模型
client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL")
)

# ========== 自定义 Skill（工具函数）==========
def validate_level(level_data: dict) -> dict:
    """
    Skill：关卡校验工具
    检查：平台数量、金币数量、是否存在玩家出生点、终点
    返回校验结果 + 问题描述
    """
    errors = []
    if "player_spawn" not in level_data:
        errors.append("缺少玩家出生点 player_spawn")
    if "goal" not in level_data:
        errors.append("缺少终点 goal")
    if level_data.get("coin_count", 0) <= 0:
        errors.append("金币数量不合理")
    if len(level_data.get("platforms", [])) < 2:
        errors.append("平台太少，玩家无法通行")

    return {
        "valid": len(errors) == 0,
        "errors": errors
    }

# 工具描述，给大模型看
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "validate_level",
            "description": "校验生成的平台跳跃关卡配置是否合法，找出关卡缺陷",
            "parameters": {
                "type": "object",
                "properties": {
                    "level_data": {
                        "type": "object",
                        "description": "关卡JSON配置，包含 player_spawn、goal、coin_count、platforms"
                    }
                },
                "required": ["level_data"]
            }
        }
    }
]

# 系统提示词：规定 Agent 角色、输出格式
SYSTEM_PROMPT = """
你是一个平台跳跃游戏关卡生成Agent。
用户会用自然语言描述想要的关卡。
你输出标准JSON，结构固定：
{
  "level_name": "关卡名字",
  "difficulty": "简单/中等/困难",
  "player_spawn": {"x": 0, "y": 0},
  "goal": {"x": 100, "y": 0},
  "coin_count": 3,
  "platforms": [{"x": 0, "y": 0, "w": 40, "h": 8}]
}
生成之后，调用 validate_level 工具校验关卡，有错误就自动修正，直到校验通过。
不要输出多余文字，只处理关卡生成和校验。
"""

def agent_run(user_input: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input}
    ]

    # 第一轮：请求大模型生成关卡
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )
    msg = resp.choices[0].message
    messages.append(msg)

    # 如果模型选择调用工具
    if msg.tool_calls:
        for call in msg.tool_calls:
            fn_name = call.function.name
            args = json.loads(call.function.arguments)
            if fn_name == "validate_level":
                result = validate_level(args["level_data"])
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False)
                })

        # 第二轮：拿到校验结果，自动修正关卡
        resp2 = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            tools=TOOLS
        )
        final = resp2.choices[0].message.content
        return final
    return msg.content


if __name__ == "__main__":
    prompt = "生成一个新手友好的平台跳跃关卡，难度低，放3个金币"
    result = agent_run(prompt)
    print("✅ 最终关卡配置：")
    print(result)

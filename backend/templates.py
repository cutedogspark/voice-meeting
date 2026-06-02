"""摘要模板 — meeting-summary templates for the LLM summariser.

The front-end shows these as a「摘要模板」dropdown next to「生成摘要」. The chosen
template's system prompt + a couple of generation params drive the LLM summary.
Templates live on the backend so the prompt wording is a **single source of
truth** (the browser only relays the assembled chat body to LiteLLM via
/api/chat — see app.py:/summary/messages and frontend/app.js:generateSummary).

Each template = a system prompt (role + 抓哪些重點 + 輸出結構/段落 + 語氣) plus
temperature/max_tokens tuned to its style. Add/edit a template here and both the
dropdown and the prompt update automatically.
"""
import os

# Model behind LiteLLM that produces the summary (overridable for other gateways).
DEFAULT_MODEL = os.environ.get("SUMMARY_MODEL", "qwen3-35b")

# Shared role + output rules prepended/appended to every template so behaviour
# (繁中、只輸出摘要、講者標註、不杜撰) stays consistent across templates.
_ROLE = (
    "你是專業的會議記錄助理。以下是一段含「講者標籤:內容」的逐字稿"
    "(可能由語音辨識產生,偶有錯字或斷句不完整)。"
)
_RULES = (
    "\n\n共同規則:\n"
    "- 全程使用繁體中文(台灣用語)。\n"
    "- 只根據逐字稿內容整理,不要杜撰沒提到的資訊;逐字稿沒有的段落可省略或註明「(未提及)」。\n"
    "- 需要點名時用逐字稿中的講者標籤(例如某人名或 Speaker N)。\n"
    "- 用 Markdown 標題與條列呈現,精簡扼要、抓重點,不要逐句複述。\n"
    "- 直接輸出摘要本文,不要加開場白、結語或「以下是摘要」之類的話。"
)


def _compose(body: str) -> str:
    return _ROLE + "\n\n" + body.strip() + _RULES


# key -> template definition. Order here = order in the dropdown.
TEMPLATES: dict[str, dict] = {
    "project": {
        "name": "專案會議",
        "description": "聚焦決議、待辦(負責人/期限)、風險與下一步",
        "temperature": 0.3,
        # max_tokens is large headroom. With enable_thinking=false (set in
        # build_messages) qwen3-35b no longer burns budget on a reasoning
        # preamble, so this is rarely fully used; long templates still get more.
        "max_tokens": 8000,
        "system": _compose(
            "這是一場「專案會議」。請整理成可直接追蹤執行的會議記錄,"
            "重點抓:做了哪些決議、誰要做什麼(含期限)、卡關與風險、待確認事項。\n"
            "請依下列結構輸出:\n"
            "## 一、會議重點\n用 3–6 點摘要本次討論主軸。\n"
            "## 二、決議事項\n條列拍板的決定,必要時標明由誰拍板。\n"
            "## 三、待辦事項(Action Items)\n"
            "逐項列「負責人 — 要做的事 — 期限(若有提到)」,沒提到期限就寫「期限:未定」。\n"
            "## 四、風險與待解問題\n條列阻礙、相依、open issues。\n"
            "## 五、下一步\n下次會議前要推進或追蹤的事。\n"
            "語氣:專業、精確、就事論事。"
        ),
    },
    "closing": {
        "name": "結案會議",
        "description": "回顧目標達成、交付成果、經驗教訓與後續交接",
        "temperature": 0.3,
        "max_tokens": 10000,
        "system": _compose(
            "這是一場「結案/驗收會議」。請以「回顧總結」的角度整理,"
            "重點抓:當初目標 vs 實際結果、交付了什麼、做得好與待改進之處、學到的經驗、結案後的後續與交接。\n"
            "請依下列結構輸出:\n"
            "## 一、專案概述與目標達成\n簡述專案目標,以及達成程度(完成/部分完成/未達成)。\n"
            "## 二、交付成果\n條列實際產出的交付物或成果。\n"
            "## 三、做得好的地方\n值得保留延續的做法。\n"
            "## 四、待改進與檢討\n過程中的問題、延誤或不足,以及原因。\n"
            "## 五、經驗教訓(Lessons Learned)\n可沉澱供未來專案參考的結論。\n"
            "## 六、後續事項與交接\n結案後仍需處理、移交或追蹤的事(含負責人,若有)。\n"
            "語氣:沉穩、客觀、總結性,功過並陳。"
        ),
    },
    "regular": {
        "name": "定期會議",
        "description": "週會/例會:進度、本期計畫、卡關與公告",
        "temperature": 0.3,
        "max_tokens": 5000,
        "system": _compose(
            "這是一場「定期例會(週會/站會)」。請以「進度同步」的角度整理,簡潔為要,"
            "重點抓:上期進度、本期計畫、卡關事項、需協調的事與公告。\n"
            "請依下列結構輸出:\n"
            "## 一、進度回報\n依人或依主題,條列上次以來完成/進行中的事。\n"
            "## 二、本期計畫\n接下來這段期間預計要做的事。\n"
            "## 三、卡關與需協助\n阻礙、需要他人或跨組支援的事項。\n"
            "## 四、決議與公告\n本次拍板的決定與需周知的訊息。\n"
            "語氣:簡潔、節奏明快,適合例行同步。"
        ),
    },
    "casual": {
        "name": "隨意聊",
        "description": "閒聊:聊了哪些話題、有趣的點、零星約定",
        "temperature": 0.6,
        "max_tokens": 6000,
        "system": _compose(
            "這是一段「輕鬆閒聊」,沒有正式議程。請用輕鬆但有條理的方式整理,"
            "重點抓:聊了哪些話題、有趣或值得記住的點、過程中順口提到的約定或待辦。\n"
            "請依下列結構輸出:\n"
            "## 聊天重點\n用幾點摘要主要聊到的話題與內容。\n"
            "## 有趣/值得記住的片段\n條列亮點、金句或好笑/特別的點(若有)。\n"
            "## 順手提到的約定或待辦\n閒聊中冒出來的「下次要…」「記得…」之類的小事(若有,沒有就省略)。\n"
            "語氣:輕鬆、口語、親切,不必太正式。"
        ),
    },
    "tech-discussion": {
        "name": "技術討論",
        "description": "問題、方案比較(優缺點)、技術決策與待解問題",
        "temperature": 0.2,
        "max_tokens": 10000,
        "system": _compose(
            "這是一場「技術討論」。請以工程師視角整理,精確保留技術細節與取捨理由,"
            "重點抓:要解決的問題、討論過的方案與各自優缺點、最後決策與理由、未解的技術問題、技術待辦。\n"
            "請依下列結構輸出:\n"
            "## 一、問題背景\n要解決的技術問題或需求是什麼、為什麼重要。\n"
            "## 二、討論的方案\n逐個方案列「做法 — 優點 — 缺點/風險」,可用子條列。\n"
            "## 三、技術決策\n最後選定的方向與「為什麼這樣選」的理由;若未拍板則註明。\n"
            "## 四、未解問題 / 待釐清\n還沒有結論、需查證或實驗驗證的技術點。\n"
            "## 五、技術待辦\n要做的技術任務(含負責人,若有)。\n"
            "語氣:嚴謹、技術導向,保留必要的專有名詞與量化資訊。"
        ),
    },
    "life-sharing": {
        "name": "生活分享",
        "description": "誰分享了什麼、心情亮點、推薦清單與約定",
        "temperature": 0.6,
        "max_tokens": 7000,
        "system": _compose(
            "這是一段「生活分享」,大家輪流聊近況、見聞或心情。請用溫暖的方式整理,"
            "重點抓:誰分享了什麼、心情與亮點、提到的推薦(地點/餐廳/影劇/物品等)、彼此的約定或祝福。\n"
            "請依下列結構輸出:\n"
            "## 大家分享了什麼\n依人條列各自分享的近況或故事重點。\n"
            "## 亮點與心情\n令人印象深刻、開心或感動的片段。\n"
            "## 推薦清單\n過程中提到的推薦(地點、美食、影劇、書、好物等),沒有就省略。\n"
            "## 約定與後續\n像是「下次一起去…」「約…」之類的約定(若有)。\n"
            "語氣:溫暖、有人情味,保留分享者的口吻與情緒。"
        ),
    },
    "tech-sharing": {
        "name": "技術分享",
        "description": "主題教學:核心概念、重點整理、工具資源與 Q&A",
        "temperature": 0.3,
        "max_tokens": 9000,
        "system": _compose(
            "這是一場「技術分享/知識分享」,通常由一位講者主講某個主題。請以「教學筆記」的方式整理,"
            "讓沒參加的人也能讀懂,重點抓:主題與講者、核心概念與重點、提到的工具/資源、Q&A 重點、可帶走的行動或學習項目。\n"
            "請依下列結構輸出:\n"
            "## 主題與講者\n一句話說明分享主題,以及主講人(若可辨識)。\n"
            "## 核心概念與重點\n條列(可分層)講解的關鍵概念、做法、結論,力求清楚易懂。\n"
            "## 工具 / 資源\n提到的工具、套件、文件、連結或範例(若有)。\n"
            "## Q&A 重點\n問答環節中有價值的問題與回答(若有)。\n"
            "## 行動 / 學習項目\n聽完後值得嘗試、延伸學習或落地的事。\n"
            "語氣:條理分明、像一份好讀的學習筆記。"
        ),
    },
}

DEFAULT_TEMPLATE = "project"

# The deployed qwen3-35b has a HARD context limit: prompt_tokens + max_tokens
# must be <= MODEL_CTX (verified live — LiteLLM raises ContextWindowExceededError
# otherwise, e.g. max_tokens>=8000 fails even on a tiny prompt). So the per-
# template max_tokens above is a *desired ceiling*; the value actually sent is
# clamped to fit the remaining context for THIS transcript. We over-estimate
# prompt tokens (~1 token/char is conservative for Chinese) so we never exceed.
MODEL_CTX = int(os.environ.get("SUMMARY_MODEL_CTX", "8192"))
_CTX_SAFETY = 256          # leave a little headroom under the hard limit
_MIN_OUT = 512             # never clamp below this many output tokens


def _est_tokens(text: str) -> int:
    return len(text or "") + 16          # conservative (Chinese is < 1 token/char)


def _fit_max_tokens(desired: int, system: str, transcript: str) -> int:
    budget = MODEL_CTX - _est_tokens(system) - _est_tokens(transcript) - _CTX_SAFETY
    return max(_MIN_OUT, min(desired, budget))


def list_templates() -> list[dict]:
    """Lightweight list for the dropdown (no prompt body)."""
    return [
        {"key": k, "name": v["name"], "description": v["description"]}
        for k, v in TEMPLATES.items()
    ]


def build_messages(template: str, transcript: str) -> dict:
    """Assemble the ready-to-send LiteLLM chat body for the chosen template.

    `transcript` is the「講者:內容」逐字稿 lines joined by newlines. Falls back to
    the default template if an unknown key is given so a stale client never 500s.

    `chat_template_kwargs.enable_thinking=false` turns OFF qwen3-35b's reasoning
    preamble for THIS request only (verified against the live LiteLLM endpoint:
    content comes back as the bare 中文摘要, no "Here's a thinking process" block).
    This is a per-request body param — it does NOT touch the gateway/backend
    global config and so cannot affect other services sharing the endpoint.
    """
    tpl = TEMPLATES.get(template) or TEMPLATES[DEFAULT_TEMPLATE]
    max_tokens = _fit_max_tokens(tpl["max_tokens"], tpl["system"], transcript)
    return {
        "model": DEFAULT_MODEL,
        "temperature": tpl["temperature"],
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": tpl["system"]},
            {"role": "user", "content": transcript},
        ],
    }

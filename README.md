# Voice Meeting — 即時多人會議轉錄 + 講者辨識

即時會議系統:**邊說邊轉文字、即時分辨講者、可動態命名、斷線可續/重開**,停止後自動產生繁體中文摘要並朗讀。全程使用 GB10 **地端模型**(資料不出境)。

支援兩種收音方式,可在同一場會議混用:

- **多人多麥克風(device 模式)**:每位參與者用自己的裝置加入同一場會議,各自一條**音軌**,講者直接就是本人名字(最準,免聲紋猜測)。
- **單一房間麥克風(room 模式)**:一支麥克風靠**聲紋**把不同人分成 Speaker 1 / 2 / 3(原始的單麥版本,完整保留)。

多條音軌會合併到**同一條會議時間軸**上,依時間先後交錯顯示誰講了什麼。透過**會議清單(大廳)**建立或加入會議。

- 對外網址(部署後):`https://<PUBLIC_DOMAIN>`
- 設計文件:[`docs/design.md`](docs/design.md)

---

## 1. 它做什麼(功能)

| 功能 | 說明 |
|---|---|
| 會議清單(大廳) | 列出進行中的會議,可建立新會議或加入既有會議;每人填自己的名字 |
| 多人多麥克風 | 每位參與者自己的裝置 = 一條音軌,講者標籤就是本人名字;多軌合併到同一時間軸 |
| 單麥聲紋分人 | 一支麥克風靠**聲紋**分成 Speaker 1 / 2 / 3(匿名,免事先登錄) |
| 持續轉錄 | 開始後邊說邊出字,**無時間上限**;可**暫停/繼續**,按「離開會議」才結束自己的音軌 |
| 即時字幕 | 收音當下就有逐字字幕浮現(串流 ASR),之後由 diarization 校正歸屬 |
| 動態命名 | room 模式可隨時把講者改名(Speaker 1 → Gary),**不中斷會議**,套用到該人所有片段 |
| 斷線可續 / 重開 | 網路斷線或重整後,用 `meeting_id` + `track` 接回同一場會議續錄;也可開新會議 |
| GPU / CPU 切換 | 介面可選 FunASR 跑在 GB10 GPU(預設,~7x 快)或 CPU |
| 摘要 + 朗讀 | 按「生成摘要」由 LLM 依講者整理繁中重點摘要,再用 TTS 念出來 |

---

## 2. 系統架構

```
┌────────────────────────┐  WS /ws/meeting?id=<會議>&track=<音軌>&name=&mode=device|room&device=cuda|cpu
│  瀏覽器 A(我的麥克風)   │  ───── 上行:音訊片段(16k PCM)、rename、set_speakers、finalize
│  瀏覽器 B(我的麥克風)   │  ◄──── 下行:即時字幕(caption)、合併逐字稿(transcript,含講者)
│  瀏覽器 C(房間麥克風)   │        GET /meetings:大廳會議清單
└──────────┬─────────────┘   (同一個 id = 同一場會議;每個瀏覽器一條 track)
           │ HTTPS / WSS
           ▼
┌────────────────────────┐   nginx(你的對外 HTTPS 主機)
│  nginx                  │   • 靜態網頁(<WEBROOT>)
│  • /ws/      → WS 代理   │   • /ws/       反代 → 會議後端 <BACKEND_HOST>:8014
│  • /meetings → 清單      │   • /meetings  反代 → 會議後端(大廳列表)
│  • /api/*    → LiteLLM   │   • /api/*     反代 → LiteLLM :4000(LLM 摘要 / TTS)
└──────────┬─────────────┘
           │ 私有網路 / VPN
           ▼
┌────────────────────────────────────────────┐   地端模型主機
│  會議後端(FastAPI + WebSocket, :8014)        │
│  • 一場會議 = 多條音軌(Meeting → Track)        │
│  • 每條音軌狀態存磁碟(audio.pcm + meta)→ 可續   │
│  • 每 ~6 秒對每條音軌跑 FunASR(GPU,可切 CPU)   │
│  • device 軌 preset=1(就是本人);room 軌靠聲紋  │
│  • merged():各軌依首音時刻對齊到同一時間軸合併    │
└──────────┬─────────────────────────────────┘
           │ FunASR 在 GPU(不搶 qwen 的記憶體);TTS 在 CPU
           ▼
   FunASR 管線:fsmn-VAD → paraformer-zh(ASR)→ CAM++(聲紋)→ ct-punc(標點)
                                   │ 簡體 → OpenCC s2twp → 繁體
           ┌───────────────────────┘
           ▼
   LLM 摘要 / TTS 朗讀 走 LiteLLM 統一出口(qwen3-35b / CosyVoice3)
```

**為什麼要有「會議後端」**:持續轉錄 + 多軌合併 + 分講者 + 命名 + 斷線可續,都需要**伺服器端保存會議狀態**(每條音軌的音訊、逐字稿、講者聲紋、命名、首音時刻)。純前端 + 代理做不到「多人接到同一場會議」與「重整後還能接回會議」。

**資料模型**:`Meeting`(`backend/meeting.py`)持有多個 `Track`(`backend/session.py`,沿用 `Session` 類名)。`device` 模式的音軌講者恆為該參與者名字;`room` 模式的音軌靠聲紋分人 + 時間重疊縫合保持編號穩定。`merged()` 以各軌「第一段音訊的牆鐘時刻」為基準對齊,合併成一條會議時間軸,device 軌標本人名字、room 軌標 `Speaker N`(或自訂名)。

---

## 3. 核心運作機制(邏輯)

### 3.0 雙路徑:即時字幕 vs 講者歸屬(關鍵)
為了「收音當下就有字幕」,系統用**兩條路徑**:
- **即時字幕(快,<1 秒)**:串流 ASR(FunASR `paraformer-zh-streaming`)逐 ~0.6 秒 chunk 吐增量文字 → 立刻推一行「即時字幕」。GB10 CPU 上每 chunk 僅 ~270ms,字幕邊說邊長。
- **講者歸屬(慢,~6 秒)**:diarization(下節)每 ~6 秒把該段語音歸到 Speaker N、定稿成帶講者標籤的逐字稿。定稿後即時字幕行清空,接著顯示下一段。
所以使用者**先看到文字(即時)**,幾秒內**該句被標上講者**(誰講的)。這是單麥克風即時會議字幕的標準做法。

### 3.1 持續錄音與串流
瀏覽器用 Web Audio 取**原始 PCM**(非 MediaRecorder 的 webm/opus,因為後端 soundfile 解不了),降頻成 16k mono,**每 ~0.5 秒**透過 WebSocket 送一幀到後端。後端把音訊 **append 到該 `meeting_id` 的磁碟檔**(斷線可續的基礎),同時把 0.6 秒 chunk 餵給串流 ASR 產生即時字幕。

### 3.2 每 10 秒重跑 diarization + 聲紋錨定(最關鍵)
後端對每個進行中的會議,**每 ~10 秒**做一次:
1. 對「目前累積的整段音訊」跑 FunASR(VAD 切片 → ASR 出字 → CAM++ 出每段**聲紋向量** → 標點)。
2. **聲紋錨定**:本輪每個講者群的聲紋,與 session 已保存的「**講者聲紋中心(centroid)**」算 cosine 相似度;
   - 相似度 > 門檻 → **沿用既有 Speaker 編號**(用 running mean 更新中心);
   - 否則 → 開新 Speaker。
   → 因此「Speaker 1」不會因為重跑而跳號;**講越久、聲紋中心越準、編號越穩**。
3. 每段套 OpenCC `s2twp`(簡→繁,視繁中開關)。
4. 套用命名表 → 把完整逐字稿推回瀏覽器。

> 即時分人的本質限制:會議初期樣本少,編號可能先變動再收斂;**同時重疊講話**難分;單麥克風聲音很像的人可能混。

### 3.3 動態命名(不中斷)
瀏覽器送 `{type:"rename", speaker_id, name}` → 後端只更新 session 的命名表並回推,**完全不影響**音訊累積與 diarization。改名即時、且回溯套用到該講者過去與未來所有片段。

### 3.4 斷線可續 / 重開
- `meeting_id` 存在瀏覽器 `localStorage` + 網址 hash。
- WebSocket 斷線 → 前端自動以**同一個 `meeting_id`** 重連;後端 session 一直在,回送目前逐字稿 + 講者 + 命名,音訊接續寫入。
- **斷線期間**的話語:MVP 接受空隙(離線不補錄),重連後從當下續錄。
- **新會議**:前端產生新 `meeting_id`(舊會議仍保留)。

### 3.5 停止 → 摘要 → 朗讀
按「停止」→ 後端做最後一次完整 diarization 定稿 → 前端把(含講者標籤的)逐字稿送 `/api/chat`(qwen3-35b,依講者整理繁中重點)→ 顯示摘要 → 送 `/api/tts`(CosyVoice3)→ 朗讀。

---

## 4. 資料流(一句話)
`麥克風 → 16k PCM →(WS)→ 會議後端累積音訊 → 每10s FunASR+聲紋錨定 → 逐字稿(講者+命名)→(停止)→ LLM 摘要 → TTS 朗讀`

---

## 5. 目錄結構
```
voice-meeting/
├── README.md                 # 本文件
├── docs/design.md            # 完整設計 spec
├── backend/                  # FastAPI + WebSocket 會議後端(GB10 執行)
│   ├── app.py                #   WS 端點 + session 管理 + 排程
│   ├── diarize.py            #   FunASR 管線封裝
│   ├── session.py            #   會議狀態(磁碟持久化)+ 聲紋錨定
│   └── requirements.txt
├── frontend/                 # 會議網頁(部署到 nginx <WEBROOT>)
│   ├── index.html · app.js · style.css
├── deploy/
│   ├── nginx-site.conf.example   # nginx 站台(含 /ws 代理,金鑰 placeholder)
│   └── start-meeting.sh                  # GB10 啟動會議後端(獨立 venv)
└── .gitignore
```

---

## 6. 模型 / 依賴
- **ASR + 講者**:FunASR(`paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++`),CPU 執行,GB10 獨立 venv `<VENV>`。
- **繁中**:OpenCC `s2twp`(簡→繁,含台灣詞彙)。
- **摘要 LLM**:`qwen3-35b`(經 LiteLLM)。
- **TTS**:`CosyVoice3`(經 LiteLLM)。
- 後端服務埠 `:8014`(綁 `127.0.0.1` 或私有位址);對外經 nginx(HTTPS/WSS)。

---

## 7. 設定與部署

**設定**:複製 `.env.example` 為 `.env`,填入你自己的值(後端/LiteLLM 主機、對外網域、LiteLLM 金鑰、資料與 venv 路徑等)。`.env` 已被 git 忽略,不會被提交;repo 內**不含**任何主機 IP、網域或金鑰。nginx 範本 `deploy/nginx-site.conf.example` 內的 `__PLACEHOLDERS__`(`__PUBLIC_DOMAIN__` / `__BACKEND_HOST__` / `__LITELLM_HOST__` / `__WEBROOT__` / `__LITELLM_KEY__`)請在**安裝後的副本**中替換,別把真實金鑰寫回 repo。

**部署**:
1. 後端:`cp .env.example .env` 並填值 → `bash deploy/start-meeting.sh` 啟動會議後端(`:8014`,FunASR 模型首次自動下載)。建議綁 `127.0.0.1` 或私有/VPN 位址,不要直接公開。
2. nginx:把 `deploy/nginx-site.conf.example` 複製到你的 nginx 站台目錄,替換 `__PLACEHOLDERS__`,前端三個檔放到 `<WEBROOT>`,`nginx -t && systemctl reload nginx`。
3. 網域:自備一個 HTTPS 子網域(DNS A 記錄 + Let's Encrypt 憑證即可)。

> ⚠️ 此 demo 預設**沒有登入 / 權限控管** —— 任何知道網址的人都能建立、加入、甚至「清理(刪除)」會議。正式對外請在 nginx 前加上認證(Basic Auth 或 API 金鑰)。

---

## 8. 限制(已知)
- 即時講者編號初期會校正再收斂;**重疊語音**難分;單麥克風聲音極相近者可能混。
- 斷線期間語音不補錄(gap;未來可加客戶端離線緩衝)。
- TTS 首次朗讀約 30–40 秒(CosyVoice 冷載入)。
- 匿名分人(不認特定身分);命名為使用者手動指定。

---

## 9. 現況
- 設計已核准(`docs/design.md`)。
- FunASR aarch64 可行性 de-risk 進行中 → 通過後依序實作 backend → frontend → 部署。

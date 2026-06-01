# 即時多人會議轉錄 + 講者辨識 — 設計文件

- 日期: 2026-05-31
- 接續: [語音摘要 demo](2026-05-31-voice-summary-demo-design.md)(本案把該 demo 升級為「即時會議」流程)
- 主機: 對外 nginx 主機 + 地端模型主機(會議後端,私有位址 `<BACKEND_HOST>`)
- 子網域: 沿用 `<PUBLIC_DOMAIN>`

---

## 1. 目標 / 需求(來自使用者)
即時多人會議轉錄,單一麥克風:
1. **持續轉錄**,邊說邊出字,直到使用者按「停止」(無時間上限)。
2. **即時分講者**(diarization,靠聲紋),匿名標 Speaker 1/2/3。
3. **動態命名**:介面上可隨時把講者命名(如 Speaker 1 → Gary),**不中斷會議**,套用到該講者過去與未來所有片段。
4. **斷線可續 / 重開**:網路中斷或重整後能**接回同一場會議**繼續;也能**開新會議**。

非目標:認出預先登錄的特定人(無需聲紋登錄庫);多麥克風;重疊語音精準分離。

---

## 2. 為什麼需要有狀態的會議後端
原 demo 是「瀏覽器編排 + nginx 代理、無後端」。但「持續轉錄 + 即時分講者 + 命名 + 斷線可續」需要**伺服器端保存會議狀態**(音訊、逐字稿、講者聲紋中心、命名),否則重整即失。因此新增一個有狀態的會議後端。

---

## 3. 架構
```
瀏覽器(會議 UI)
  │  WebSocket /ws/meeting?id=<meeting_id>
  │   ↑ 上行: 連續音訊片段(16k PCM)、控制訊息(rename / stop)
  │   ↓ 下行: 逐字稿更新(含講者+命名)、講者清單、狀態
  ▼
nginx(對外)  ── WS 代理 ──►  會議後端 @ 地端模型主機 (FastAPI, :8014, 私有網路)
                                   │  per-meeting session(存於磁碟)
                                   │  每 ~10s 對累積音訊跑 FunASR diarization
                                   ▼
                            FunASR(CPU): fsmn-VAD + SenseVoice(ASR) + CAM++(聲紋) + ct-punc
  (LLM 摘要 / TTS 仍走 /api/* → LiteLLM :4000)
```

### 為何 WebSocket
持續雙向(音訊上行、逐字稿下行、命名控制)+ 斷線重連,WS 最自然。nginx 需開 WS upgrade 代理到 `<BACKEND_HOST>:8014`。diarization 非 OpenAI 標準,**不走 LiteLLM**;LLM/TTS 仍走 LiteLLM 維持統一出口。

---

## 4. 會議後端(新服務 `control-plane/meeting_server/`,獨立 venv,GB10 CPU)

### 4.1 Session 狀態(per `meeting_id`,存磁碟以利斷線可續)
- `audio.pcm`:累積的 16k mono PCM(append-only;斷線重連後續寫)。
- `transcript`:`[{speaker_id, name, text, start, end}]`(最近一次 diarization 結果)。
- `speakers`:`{speaker_id: {centroid: float[], name: str}}`——**持久聲紋中心**(錨定用)。
- `status`:active / ended;`updated_at`。

### 4.2 每 ~10 秒的 diarization 工作(每個 active session)
1. 對累積音訊跑 FunASR 管線 → 本輪片段 `[{start,end,text,spk_local}]` + 每個 `spk_local` 的 CAM++ 聲紋。
2. **聲紋錨定**:本輪每個本地群的聲紋,與既有 `speakers` 的 centroid 算 cosine 相似度;>門檻 → 沿用該 `speaker_id`,否則新建。用 running mean 更新 centroid。→ **編號跨輪穩定**。
3. 套 OpenCC `s2twp`(視 `zh=tw`)到每段 text。
4. 套用命名 map → 推完整逐字稿給連線中的瀏覽器。

> 即時性本質:會議初期樣本少,編號可能先變動,聲紋中心收斂後趨穩(已告知使用者)。

### 4.3 WS 訊息協定
- 上行:`{type:"audio", pcm:<base64 int16>}`、`{type:"rename", speaker_id, name}`、`{type:"stop"}`。
- 下行:`{type:"transcript", segments:[...], speakers:[{id,name}]}`、`{type:"status", ...}`、`{type:"final", segments, summary?}`。
- **rename**:即時更新 session 命名 map、回推;**不影響**音訊累積與 diarization(不中斷)。

### 4.4 斷線可續 / 重開
- `meeting_id` 存於瀏覽器 `localStorage` + URL hash。
- 重連:帶同一 `meeting_id` → 後端回送目前 `transcript` + `speakers` + status,音訊接續 append。
- **斷線期間**的音訊:MVP **接受空隙**(離線時的話語不補錄);重連後從當下繼續。(客戶端離線緩衝為未來增強。)
- **新會議**:前端產生新 `meeting_id`(舊 session 仍留存供之後檢視)。
- Session 清理:磁碟 TTL(如 24h)+ 單場上限(時長/容量)防爆。

### 4.5 停止 → 摘要 → 朗讀
- `stop` → 後端做最後一次完整 diarization 定稿、標 `ended`。
- 前端把定稿(含講者標籤)送 `/api/chat`(qwen3-35b,system:「依講者整理繁體中文會議重點摘要」)→ 顯示;再送 `/api/tts`(cosyvoice3)→ 朗讀。

---

## 5. FunASR 管線(CPU)
- `funasr.AutoModel`,**主用 `paraformer-zh`**(FunASR 講者分離標準組合,`spk_model=cam++` 整合成熟)+ `vad_model=fsmn-vad` + `punc_model=ct-punc`,`generate(..., return_spk_res=True)` 取帶 `spk` 的句段 + 聲紋。SenseVoice 為備選(若其 spk 整合可行;否則 paraformer-zh)。
- 跑 CPU(`device="cpu"`),不搶 GB10 GPU。
- 模型經 ModelScope/HF 下載(首次冷啟動;預先下載)。
- aarch64 安裝需 de-risk(funasr + 依賴);失敗時回報並評估替代(CAM++ 自組管線)。

---

## 6. nginx / 部署
- 既有 `nginx-site.conf.example` 增加 WebSocket 代理:
  ```
  location /ws/ {
    proxy_pass http://<BACKEND_HOST>:8014;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Authorization "Bearer <KEY>";  # 後端驗
    proxy_read_timeout 3600s;  # 長會議
  }
  ```
- `/api/chat`、`/api/tts` 不變(LiteLLM)。`/api/asr` 可保留作簡易單句路徑。
- 會議後端以 `script/start-meeting.sh`(獨立 venv)啟動於 GB10 :8014。

---

## 7. 前端(會議 UI,改寫現有 demo 頁)
- 開始會議 → 產 `meeting_id`(存 localStorage+URL)→ 開 WS → Web Audio 取 16k PCM,每 ~1s 送一幀。
- 逐字稿區:每段前面顯示**講者 chip**;每位講者一個**可編輯名稱**欄(改名 → WS rename,即時生效、不停會議)。
- 連線狀態列;WS 斷線 → 自動以同 `meeting_id` 重連(顯示「重新連線中」)。
- 按鈕:**停止**(定稿→摘要→朗讀)、**新會議**(換 id)、繁中開關(zh=tw,預設開)。

---

## 8. 錯誤 / 邊界
- 麥克風被拒 / 非 HTTPS → 提示。
- WS 斷 → 自動重連(指數退避);後端 session 保留。
- diarization 一輪失敗 → 保留上一輪結果,下輪再試,不中斷會議。
- 重疊語音 / 初期不穩 → UI 標示「講者辨識持續校正中」。
- 後端 / GB10 不可達 → 明確錯誤。

---

## 9. 範圍與分階段(YAGNI)
**MVP(本期)**:WS 持續轉錄、每 10s diarization + 聲紋錨定編號、動態命名、斷線重連續會議 / 新會議、停止→摘要→朗讀、繁中。
**未來**:客戶端離線音訊緩衝(gap-less 續錄)、真正 online diarization、講者登錄命名庫、會議歷史檢視 / 匯出、納入 control-plane 生命週期管理。

---

## 10. 檔案
- `control-plane/meeting_server/app.py`(FastAPI + WS + session + FunASR 管線 + 聲紋錨定)
- `control-plane/meeting_server/diarize.py`(FunASR 封裝)、`session.py`(磁碟狀態)
- `script/start-meeting.sh`(獨立 venv 啟動)
- 前端改寫 `demo/voice-summary/`(會議 UI + WS 客戶端)
- `compose/nginx/nginx-site.conf.example`(加 /ws 代理)

---

## 11. 測試 / 驗收
- 後端單元:聲紋錨定(同聲紋→同 id、不同→新 id)、session 存取 round-trip、rename 套用。
- 整合(GB10):送一段含兩人輪流的音訊 → 出 Speaker 1/2 + 文字;rename 後標籤即時改;斷 WS 重連可取回逐字稿續錄。
- 端到端(瀏覽器,HTTPS):兩人對話 → 即時逐字稿分講者 → 命名 → 停止 → 繁中摘要 → 朗讀。
- diarization 準確度:用已知兩人音檔比對講者切分(非數字 KPI,觀察輪流場景正確率)。

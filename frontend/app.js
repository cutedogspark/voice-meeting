/* 多軌即時會議:大廳(會議清單/建立/加入)→ 會議(每人自己的麥克風一條音軌,
 * 或房間麥克風聲紋分人)。即時字幕(滑動視窗離線 ASR)+ 合併逐字稿(diarization),
 * 暫停/繼續、生成摘要(+TTS)。摘要/TTS 走 /api/* → LiteLLM。
 * 最下方「記錄」面板:逐筆記下每個階段的動作與時間。 */
"use strict";
const TARGET_SR = 16000, FLUSH_SAMPLES = 8000;
const COLORS = ["#5b8cff","#36d399","#fbbd23","#f87272","#a78bfa","#22d3ee","#fb923c","#4ade80","#e879f9","#2dd4bf"];
const $ = (id) => document.getElementById(id);
// lobby
const lobby=$("lobby"), nameInp=$("name"), modeSel=$("mode"), devSel=$("device"),
      newTitle=$("newTitle"), createBtn=$("createBtn"), refreshBtn=$("refreshBtn"), meetingList=$("meetingList"),
      liveSection=$("liveSection"), liveList=$("liveList");
// meeting
const meetingEl=$("meeting"), recBtn=$("recBtn"), recLabel=recBtn.querySelector(".label"),
      sumBtn=$("sumBtn"), resumBtn=$("resumBtn"), sumTmpl=$("sumTmpl"), leaveBtn=$("leaveBtn"), delMtgBtn=$("delMtgBtn"), spkWrap=$("spkWrap"), spkNum=$("spkNum"),
      connDot=$("connDot"), connEl=$("conn"), midEl=$("mid"), mtitle=$("mtitle"), timerEl=$("timer"),
      participantsEl=$("participants"), transcriptEl=$("transcript"), liveWrap=$("liveWrap"),
      summaryCard=$("summaryCard"), summaryEl=$("summary"), sumMeta=$("sumMeta"), speakBtn=$("speakBtn"), voiceSel=$("voiceSel"),
      ttsProg=$("ttsProg"), ttsProgText=$("ttsProgText"), player=$("player"), statusEl=$("status"),
      logEl=$("log");

let name="", mode="room", compute="cuda", meetingId="", trackId="", title="";
let ws=null, wantOpen=false, audioCtx, source, processor, stream;
let started=false, paused=false, srcSr=48000, sendBuf=[], sendLen=0;
let lastSegments=[], elapsed=0, tickTimer=null, liveLines={}, firstCaption=false, lastSegCount=0;
let summarizing=false;       // guard so generate / re-summarise don't overlap
let pendingResummarize=false; // a template switch arrived mid-run → re-run after
let summaryRunSeq=0;          // bumped per run so stale TTS playback can bail
let speaking=false;           // on-demand TTS synthesis in flight
const partEls=new Map();   // participant chip elements by key (incremental render)

function hashKey(k){ let h=0; for(let i=0;i<k.length;i++) h=(h*31+k.charCodeAt(i))|0; return COLORS[Math.abs(h)%COLORS.length]; }
function status(m,k=""){ statusEl.textContent=m; statusEl.className="status "+k; }
function fmt(s){ s=s|0; return String(s/60|0).padStart(2,"0")+":"+String(s%60).padStart(2,"0"); }
const capturing=()=>started&&!paused;
function genId(p){ return p+Date.now().toString(36)+Math.random().toString(36).slice(2,6); }
function esc(s){ return (s||"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }

// ---------------- activity log (動作與時間) ----------------
function nowStr(){ const d=new Date(); return [d.getHours(),d.getMinutes(),d.getSeconds()].map(n=>String(n).padStart(2,"0")).join(":"); }
function logEvent(msg){
  if(!logEl) return;
  const li=document.createElement("div"); li.className="logline";
  li.innerHTML='<span class="lt">'+nowStr()+'</span><span class="lm">'+esc(msg)+'</span>';
  logEl.appendChild(li); logEl.scrollTop=logEl.scrollHeight;
}

// ---------------- summary templates (摘要模板下拉) ----------------
// Source of truth is the backend (/summary/templates); this fallback only keeps
// the dropdown usable if that fetch fails. Keys must match backend/templates.py.
const TEMPLATE_FALLBACK=[
  {key:"project",name:"專案會議"},{key:"closing",name:"結案會議"},
  {key:"regular",name:"定期會議"},{key:"casual",name:"隨意聊"},
  {key:"tech-discussion",name:"技術討論"},{key:"life-sharing",name:"生活分享"},
  {key:"tech-sharing",name:"技術分享"},
];
const templateName={};   // key -> 中文名 (for the summary card heading)
function fillTemplates(list, def){
  sumTmpl.innerHTML="";
  list.forEach(t=>{ templateName[t.key]=t.name;
    const o=document.createElement("option"); o.value=t.key; o.textContent=t.name;
    if(t.description) o.title=t.description; sumTmpl.appendChild(o); });
  const has=(k)=>k && list.some(t=>t.key===k);
  // remember the user's last pick (like the name field); fall back to the
  // backend default if it's missing or no longer a valid template key.
  const saved=localStorage.getItem("vm_template");
  sumTmpl.value = has(saved) ? saved : (has(def) ? def : (list[0]&&list[0].key)||"");
}
async function loadTemplates(){
  try{
    const r=await fetch("/summary/templates"); const d=await r.json();
    if(d&&d.templates&&d.templates.length){ fillTemplates(d.templates, d.default); return; }
  }catch(_){ /* backend unreachable — fall back below */ }
  fillTemplates(TEMPLATE_FALLBACK, "project");
}

// ---------------- Lobby ----------------
let lobbyMeetings=[];                 // ALL meetings (sorted newest-first), paginated on render
let lobbyPage=1;                      // current page (1-based); kept across the 5s auto-refresh
const LOBBY_PAGE=20;                  // meetings per page

function fmtMeetTime(ts){
  if(!ts) return "";
  return new Date(ts*1000).toLocaleString("zh-TW",
    {year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hour12:false});
}

async function loadMeetings(){
  try{
    const r=await fetch("/meetings"); const d=await r.json();
    // sort the WHOLE list newest-first by the backend's reliable timestamp, THEN page.
    lobbyMeetings=(d.meetings||[]).slice()
      .sort((a,b)=>(b.started_at||b.created||0)-(a.started_at||a.created||0));
    renderLobby();
  }catch(e){ meetingList.innerHTML='<span class="muted">清單載入失敗。</span>'; }
}

// Build one meeting row (shared by the live section AND the full paginated list).
function makeMeetingRow(mt){
  const row=document.createElement("div"); row.className="mrow";
  const info=document.createElement("div");
  // live (someone recording now) takes priority over the 已結束 tag
  const tag = mt.live ? ' <span class="livetag"><span class="livedot2"></span>進行中</span>'
                      : (mt.ended ? ' <span class="endedtag">已結束 · 可檢視</span>' : '');
  const tstr=fmtMeetTime(mt.started_at||mt.created);
  info.innerHTML='<b>'+esc(mt.title)+'</b> <span class="muted">· '+(tstr?esc(tstr)+' · ':'')+mt.participants+' 人 '+(mt.names.length?'('+mt.names.map(esc).join("、")+')':'')+'</span>'+tag;
  const b=document.createElement("button"); b.className="ghost"; b.textContent="加入";
  b.onclick=()=>join(mt.id, mt.title);
  const del=document.createElement("button"); del.className="ghost danger"; del.textContent="清理";
  let armed=false, atimer;   // two-step confirm — 刪除會議+錄音不可復原
  del.onclick=()=>{
    if(!armed){ armed=true; del.textContent="確定刪除?"; del.classList.add("armed");
      atimer=setTimeout(()=>{armed=false;del.textContent="清理";del.classList.remove("armed");},3000); return; }
    clearTimeout(atimer); del.disabled=true; del.textContent="刪除中…";
    fetch("/meetings/"+encodeURIComponent(mt.id),{method:"DELETE"})
      .then(()=>loadMeetings())
      .catch(()=>{del.disabled=false;armed=false;del.textContent="清理";del.classList.remove("armed");});
  };
  const acts=document.createElement("div"); acts.className="mrow-acts"; acts.append(b,del);
  row.append(info,acts); return row;
}

// Top "進行中的會議" section: ALWAYS visible. Lists live meetings, or a low-key
// empty-state line when none (so users who refresh still see the section).
function renderLiveSection(){
  const live=lobbyMeetings.filter(m=>m.live);   // already sorted newest-first
  liveSection.hidden=false;
  liveList.innerHTML="";
  if(!live.length){ liveList.innerHTML='<span class="muted livesec-empty">目前沒有進行中的會議</span>'; return; }
  live.forEach(mt=>liveList.appendChild(makeMeetingRow(mt)));
}

function renderLobby(){
  renderLiveSection();                  // live专区 (top) — updates on every 5s refresh too
  const total=lobbyMeetings.length;
  if(!total){ meetingList.innerHTML='<span class="muted">目前沒有進行中的會議,建立一個吧。</span>'; return; }
  const pages=Math.max(1,Math.ceil(total/LOBBY_PAGE));
  if(lobbyPage>pages) lobbyPage=pages; if(lobbyPage<1) lobbyPage=1;   // clamp (e.g. after 清理)
  const start=(lobbyPage-1)*LOBBY_PAGE;
  meetingList.innerHTML="";
  // full list is unchanged (newest-first, 20/page); live meetings also appear
  // here — no dedup (a live meeting shows both in the top专区 and the full list).
  lobbyMeetings.slice(start,start+LOBBY_PAGE).forEach(mt=>meetingList.appendChild(makeMeetingRow(mt)));
  if(total>LOBBY_PAGE){                 // paging controls only when more than one page
    const pager=document.createElement("div"); pager.className="lobbypager";
    const prev=document.createElement("button"); prev.className="ghost"; prev.textContent="上一頁"; prev.disabled=lobbyPage<=1;
    prev.onclick=()=>{ lobbyPage--; renderLobby(); };
    const next=document.createElement("button"); next.className="ghost"; next.textContent="下一頁"; next.disabled=lobbyPage>=pages;
    next.onclick=()=>{ lobbyPage++; renderLobby(); };
    const lbl=document.createElement("span"); lbl.className="muted";
    lbl.textContent="第 "+lobbyPage+"/"+pages+" 頁 · 共 "+total+" 場";
    pager.append(prev,lbl,next); meetingList.appendChild(pager);
  }
}

function createMeeting(){
  const t=(newTitle.value||"").trim()||("會議 "+new Date().toLocaleString("zh-TW",{hour:"2-digit",minute:"2-digit"}));
  join(genId("m"), t);
}
function join(mid, t){
  name=(nameInp.value||"").trim()||"我"; mode=modeSel.value; compute=devSel.value;
  localStorage.setItem("vm_name",name);
  meetingId=mid; title=t; trackId=genId("t"); resetDelMtg();
  lobby.hidden=true; meetingEl.hidden=false; midEl.textContent=mid; mtitle.textContent=t;
  spkWrap.style.display = mode==="room" ? "" : "none";   // 人數只有房間模式有意義
  transcriptEl.innerHTML='<span class="muted">開始說話後即時出現…</span>'; summaryCard.hidden=true; lastSegments=[]; if(resumBtn) resumBtn.disabled=true;
  partEls.clear(); participantsEl.innerHTML='<span class="muted">尚無</span>';
  firstCaption=false; lastSegCount=0; if(logEl) logEl.innerHTML="";
  logEvent("加入會議「"+t+"」· "+(mode==="device"?"我的麥克風("+name+")":"房間麥克風")+" · "+(compute==="cuda"?"GPU(GB10-DGX)":"CPU"));
  // STANDBY: join connected (to receive the meeting transcript), but the mic is
  // NOT opened and nothing is recorded until the user presses 開始 (recClick ->
  // startCapture). Press 暫停 to stop recording, 離開會議 to end.
  started=false; paused=false; elapsed=0; timerEl.textContent="00:00";
  recBtn.classList.remove("recording"); recLabel.textContent="開始"; connDot.classList.remove("rec");
  status("已加入會議,待命中 — 按「開始」才開始收音與辨識。");
  logEvent("待命中(尚未收音);按「開始」啟動麥克風");
  connect();
}
function leave(){ logEvent("離開會議"); teardown(); meetingEl.hidden=true; lobby.hidden=false; loadMeetings(); status("已離開會議"); }

// In-meeting "刪除本會議": two-step confirm, then DELETE /meetings/{id}
// (removes the meeting from memory + its on-disk recording) and back to lobby.
let delMtgArmed=false, delMtgTimer;
function resetDelMtg(){ delMtgArmed=false; delMtgBtn.classList.remove("armed"); delMtgBtn.textContent="刪除本會議"; }
function deleteMeeting(){
  if(!delMtgArmed){ delMtgArmed=true; delMtgBtn.classList.add("armed"); delMtgBtn.textContent="確定刪除整場?";
    delMtgTimer=setTimeout(resetDelMtg,3000); return; }
  clearTimeout(delMtgTimer); delMtgBtn.disabled=true; delMtgBtn.textContent="刪除中…";
  const mid=meetingId;
  teardown();   // stop recording + close WS FIRST (wantOpen=false) so an in-flight
                // recording WS can't auto-reconnect and resurrect the just-deleted meeting.
  fetch("/meetings/"+encodeURIComponent(mid),{method:"DELETE"})
    .then(()=>{ logEvent("刪除會議「"+title+"」"); delMtgBtn.disabled=false; resetDelMtg();
      meetingEl.hidden=true; lobby.hidden=false; loadMeetings(); status("已刪除會議,回到大廳"); })
    .catch(()=>{ delMtgBtn.disabled=false; resetDelMtg(); status("刪除失敗,請重試"); });
}

// ---------------- WebSocket ----------------
function wsUrl(){
  const p=new URLSearchParams({id:meetingId, track:trackId, name, mode, device:compute, title});
  return (location.protocol==="https:"?"wss":"ws")+"://"+location.host+"/ws/meeting?"+p.toString();
}
function connect(){
  wantOpen=true; ws=new WebSocket(wsUrl()); ws.binaryType="arraybuffer";
  ws.onopen=()=>{ connDot.classList.add("on"); connEl.textContent="已連線"; connEl.className="conn on"; logEvent("WebSocket 已連線");
    if(mode==="room" && spkNum.value) wsSend({type:"set_speakers",track:trackId,n:+spkNum.value}); };
  ws.onclose=()=>{ connDot.classList.remove("on"); connEl.textContent="已斷線"; connEl.className="conn off";
    logEvent("WebSocket 斷線"+(wantOpen?",1.5 秒後重連…":"")); if(wantOpen) setTimeout(connect,1500); };
  ws.onmessage=(e)=>{ const m=JSON.parse(e.data);
    if(m.type==="caption"){ if(!firstCaption){firstCaption=true; logEvent("首次即時字幕出現");} showLive(m.key,m.label,m.text); return; }
    clearLive(); render(m); };
}
function wsSend(o){ if(ws&&ws.readyState===1) ws.send(JSON.stringify(o)); }

// ---------------- render ----------------
function showLive(key,label,text){
  let el=liveLines[key];
  if(!el){ el=document.createElement("div"); el.className="liveline"; el.innerHTML='<span class="livedot"></span><span class="lv-l"></span><span class="lv-t"></span>'; liveWrap.appendChild(el); liveLines[key]=el; }
  el.querySelector(".lv-l").textContent=label; el.querySelector(".lv-l").style.color=hashKey(key);
  el.querySelector(".lv-t").textContent=text;
}
function clearLive(){ liveWrap.innerHTML=""; liveLines={}; }

function render(m){
  if(m.title) mtitle.textContent=m.title;
  if(m.segments){ lastSegments=m.segments; renderTranscript(m.segments); if(m.segments.length) sumBtn.disabled=false; updateResumState();
    if(m.segments.length>lastSegCount){ logEvent("逐字稿更新:共 "+m.segments.length+" 段"); lastSegCount=m.segments.length; } }
  renderParticipants(m);
}
// Incremental render so the ~6s transcript refresh never destroys a name input
// you're typing into. Existing chips are updated in place; an input that is
// currently focused (being edited) keeps its half-typed value untouched.
function renderParticipants(m){
  const map=new Map();
  (m.participants||[]).forEach(p=>{ if(p.mode==="device") map.set(p.track,{key:p.track,label:p.name,edit:false}); });
  (m.segments||[]).forEach(s=>{ if(!map.has(s.key)) map.set(s.key,{key:s.key,label:s.label,edit:s.key.includes(":")}); });
  if(!map.size){ if(partEls.size){ partEls.clear(); participantsEl.innerHTML='<span class="muted">尚無</span>'; } return; }
  const ph=participantsEl.querySelector(".muted"); if(ph) ph.remove();
  for(const [k,rec] of partEls){ if(!map.has(k)){ rec.wrap.remove(); partEls.delete(k); } }  // drop stale
  for(const it of map.values()){
    let rec=partEls.get(it.key);
    if(!rec){
      const w=document.createElement("div"); w.className="spk";
      const sw=document.createElement("span"); sw.className="swatch"; sw.style.background=hashKey(it.key);
      if(it.edit){
        const inp=document.createElement("input"); inp.value=it.label;
        inp.addEventListener("change",()=>{ const v=inp.value.trim(); if(v){ const [tk,sid]=it.key.split(":"); wsSend({type:"rename",track:tk,speaker_id:+sid,name:v}); logEvent("講者改名 → "+v); }});
        w.append(sw,inp); rec={wrap:w,input:inp};
      } else { const t=document.createElement("span"); t.textContent=it.label; w.append(sw,t); rec={wrap:w,label:t}; }
      participantsEl.appendChild(w); partEls.set(it.key,rec);
    } else if(rec.input){
      if(document.activeElement!==rec.input) rec.input.value=it.label;   // don't clobber active edit
    } else if(rec.label){ rec.label.textContent=it.label; }
  }
}
function renderTranscript(segs){
  if(!segs.length) return;
  transcriptEl.innerHTML="";
  segs.forEach(s=>{ const row=document.createElement("div"); row.className="seg";
    const chip=document.createElement("span"); chip.className="chip"; chip.style.background=hashKey(s.key); chip.textContent=s.label;
    const t=document.createElement("span"); t.className="t"; t.textContent=s.text;
    row.append(chip,t); transcriptEl.appendChild(row); });
  transcriptEl.scrollTop=transcriptEl.scrollHeight;
}

// ---------------- audio ----------------
function downsample(buf,inSr,outSr){ if(outSr>=inSr)return buf; const r=inSr/outSr,n=Math.floor(buf.length/r),o=new Float32Array(n);
  for(let i=0;i<n;i++){ const a=Math.floor(i*r),b=Math.min(buf.length,Math.floor((i+1)*r)); let s=0,c=0; for(let j=a;j<b;j++){s+=buf[j];c++;} o[i]=c?s/c:0; } return o; }
function flush(){ if(!sendLen||!ws||ws.readyState!==1){ sendBuf=[]; sendLen=0; return; }
  const pcm=new Int16Array(sendLen); let o=0; for(const c of sendBuf){pcm.set(c,o);o+=c.length;} ws.send(pcm.buffer); sendBuf=[]; sendLen=0; }

async function startCapture(){
  if(!window.isSecureContext){ status("需 HTTPS(或 localhost)才能用麥克風。","err"); logEvent("錯誤:非安全環境,無法取用麥克風"); return; }
  logEvent("要求麥克風授權…");
  try{ stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true}}); }
  catch(e){ status("無法取得麥克風:"+e.message,"err"); logEvent("麥克風取得失敗:"+e.message); return; }
  audioCtx=new (window.AudioContext||window.webkitAudioContext)();
  if(audioCtx.state!=="running"){ try{ await audioCtx.resume(); }catch(_){} }
  srcSr=audioCtx.sampleRate; source=audioCtx.createMediaStreamSource(stream); processor=audioCtx.createScriptProcessor(4096,1,1);
  processor.onaudioprocess=(e)=>{ if(!capturing())return;
    const ds=downsample(e.inputBuffer.getChannelData(0),srcSr,TARGET_SR);
    const i16=new Int16Array(ds.length); for(let i=0;i<ds.length;i++){const v=Math.max(-1,Math.min(1,ds[i]));i16[i]=v<0?v*0x8000:v*0x7fff;}
    sendBuf.push(i16); sendLen+=i16.length; if(sendLen>=FLUSH_SAMPLES) flush(); };
  source.connect(processor); processor.connect(audioCtx.destination);
  started=true; paused=false; elapsed=0;
  recBtn.classList.add("recording"); recLabel.textContent="暫停"; connDot.classList.add("rec");
  logEvent("麥克風已啟用("+Math.round(srcSr/1000)+"kHz→16kHz),開始收音");
  status("會議進行中,請開始說話…");
  if(!ws || ws.readyState>1) connect();   // normally already connected on join (standby)
  clearInterval(tickTimer); tickTimer=setInterval(()=>{ if(capturing()){elapsed+=0.5; timerEl.textContent=fmt(elapsed);} },500);
}
function recClick(){ if(!started){ startCapture(); return; }
  if(!paused){ paused=true; flush(); recLabel.textContent="繼續"; connDot.classList.remove("rec"); status("已暫停"); logEvent("暫停會議"); }
  else { paused=false; recLabel.textContent="暫停"; connDot.classList.add("rec"); status("會議進行中…"); logEvent("繼續會議"); } }
function teardown(){ started=false; paused=false; wantOpen=false; clearInterval(tickTimer);
  try{source.disconnect();processor.disconnect();}catch(_){}
  if(stream)stream.getTracks().forEach(t=>t.stop()); if(audioCtx)audioCtx.close(); if(ws)ws.close();
  connDot.classList.remove("rec","on"); recBtn.classList.remove("recording"); recLabel.textContent="開始"; clearLive(); timerEl.textContent="00:00"; sumBtn.disabled=true; if(resumBtn) resumBtn.disabled=true; }

// ---------------- summary + TTS ----------------
// Generic fallback prompt — only used if the backend template endpoint is
// unreachable, so summary never fully breaks. Normal path uses the chosen
// template assembled by the backend (single source of truth).
function fallbackBody(lines){
  // modest budget: this degraded path doesn't clamp to the model's 8192 ctx,
  // so keep it low enough to stay under prompt+max_tokens for normal meetings.
  return {model:"qwen3-35b",temperature:0.3,max_tokens:2000,
    chat_template_kwargs:{enable_thinking:false},   // keep qwen3 thinking off here too
    messages:[{role:"system",content:"你是會議記錄助理。根據以下含講者標籤的逐字稿,整理成繁體中文會議重點摘要(條列),必要時標明哪位講者,精簡扼要,只輸出摘要。"},{role:"user",content:lines}]};
}
async function buildSummaryBody(tmpl, lines){
  try{
    const r=await fetch("/summary/messages",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({template:tmpl,transcript:lines})});
    if(r.ok){ const b=await r.json(); if(b&&b.messages) return b; }
  }catch(_){ /* fall through to generic prompt */ }
  logEvent("模板服務無回應,改用通用摘要模板");
  return fallbackBody(lines);
}
// transcript lines currently held by the client; this IS the finalized 逐字稿
// once finalize has run, so re-summarising reuses it without re-recording.
function transcriptLines(){ return (lastSegments||[]).map(s=>s.label+"："+s.text).join("\n"); }
// enable 「重新摘要」 whenever there's a transcript to summarise.
function updateResumState(){ if(resumBtn) resumBtn.disabled = summarizing || !(lastSegments && lastSegments.length); }

// ON-DEMAND TTS. CosyVoice runs on the GB10 GPU (fp16, ~0.12s/char); synthesis
// still takes a few seconds and autoplay after an async wait was getting blocked,
// so we DON'T auto-speak. The user presses
// 「🔊 朗讀摘要」; play() then happens off that real click (the page has user
// activation → autoplay is permitted). A 300s timeout (≈ the nginx /api/tts cap)
// suits the on-demand wait; `summaryRunSeq` discards audio if the summary changed
// underneath us. Failure surfaces an error but never touches the summary text.
const SPEAK_LABEL="🔊 朗讀摘要";
function setSpeakReady(ready){
  if(!speakBtn) return;
  speakBtn.textContent=SPEAK_LABEL;
  speakBtn.disabled = !ready || speaking;
}
// player bar is "armed" only once a real blob is loaded; dim+disable otherwise
// so users don't press a controls bar that can't play yet.
function setPlayerReady(on){ if(player) player.classList.toggle("dim", !on); }
// indeterminate synth progress: a sliding bar + elapsed seconds and a rough ETA
// (chars × ~0.15s/char on GPU — labelled as an estimate; TTS gives no real %).
let _ttsTick=null;
function ttsProgressStart(text){
  if(!ttsProg) return;
  const eta=Math.max(2, Math.round((text||"").length * 0.15));
  const t0=Date.now();
  const upd=()=>{ const s=(Date.now()-t0)/1000;
    ttsProgText.textContent="合成語音中(GPU)… "+s.toFixed(0)+"s / 約 "+eta+"s(估計)"; };
  upd(); clearInterval(_ttsTick); _ttsTick=setInterval(upd,500);
  ttsProg.hidden=false;
}
function ttsProgressStop(){ clearInterval(_ttsTick); _ttsTick=null; if(ttsProg) ttsProg.hidden=true; }
function resetAudio(){            // drop any previous/stale audio on a new summary
  try{ player.pause(); player.removeAttribute("src"); player.load(); }catch(_){}
  ttsProgressStop(); setPlayerReady(false);   // back to: no progress + dimmed bar
}
async function speakCurrentSummary(){
  const text=(summaryEl.textContent||"").trim();
  if(speaking || !text || text.startsWith("(")) return;
  const seq=summaryRunSeq;                       // bound to the summary on screen now
  speaking=true; speakBtn.disabled=true; speakBtn.textContent="🔊 合成中…";
  status("合成語音中(GPU)…","busy"); logEvent("朗讀摘要:送出語音合成(cosyvoice3)…");
  setPlayerReady(false); ttsProgressStart(text);   // dim play-bar + show indeterminate progress
  const t0=Date.now();
  try{
    const ctl=new AbortController(); const to=setTimeout(()=>ctl.abort(), 300000);
    const tr=await fetch("/api/tts",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({model:"cosyvoice3",voice:(voiceSel&&voiceSel.value)||"female",input:text,response_format:"wav"}),signal:ctl.signal});
    clearTimeout(to);
    if(!tr.ok) throw new Error("TTS "+tr.status);
    const blob=await tr.blob();
    if(seq!==summaryRunSeq){ logEvent("摘要已更新,捨棄這次語音"); return; }   // superseded
    player.src=URL.createObjectURL(blob);
    setPlayerReady(true);                            // blob loaded -> play-bar usable
    logEvent("語音合成完成,耗時 "+((Date.now()-t0)/1000).toFixed(1)+" 秒");
    try{ await player.play(); status("正在朗讀摘要。"); }
    catch(_){ status("語音已就緒,請按播放列收聽。"); logEvent("自動播放被擋,改由播放列手動播放"); }
  }catch(e){ const msg=(e.name==="AbortError"?"逾時(合成過久)":e.message);
    status("朗讀失敗:"+msg,"err"); logEvent("朗讀失敗:"+msg); }
  finally{ speaking=false; if(seq===summaryRunSeq){ ttsProgressStop(); setSpeakReady(true); } }
}

// Core: take a template + transcript lines, get the summary, update the card.
// The summarizing guard covers ONLY the LLM step so a template switch can
// re-summarise as soon as the text is ready — TTS is fired off separately.
async function runSummary(tmpl, lines){
  const tmplLabel=templateName[tmpl]||tmpl;
  const myseq=++summaryRunSeq;     // invalidates any in-flight TTS for an older summary
  summarizing=true; sumBtn.disabled=true; if(resumBtn) resumBtn.disabled=true;
  setSpeakReady(false); resetAudio();   // new summary -> reset 朗讀 state + drop old audio
  summaryCard.hidden=false; summaryEl.textContent="(產生中…)";
  if(sumMeta) sumMeta.textContent="qwen3-35b · "+tmplLabel;
  status("整理會議摘要中…","busy");
  let ok=false;
  try{
    const body=await buildSummaryBody(tmpl, lines);
    logEvent("送出 LLM 摘要(qwen3-35b,模板:"+tmplLabel+")…"); const t0=Date.now();
    const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    if(!r.ok) throw new Error("LLM "+r.status);
    const d=await r.json(); summaryEl.textContent=(d.choices?.[0]?.message?.content||"").trim();
    logEvent("摘要完成,耗時 "+((Date.now()-t0)/1000).toFixed(1)+" 秒"); status("摘要完成。"); ok=true;
  }catch(e){ status("摘要失敗:"+e.message,"err"); logEvent("摘要失敗:"+e.message); }
  finally{
    summarizing=false; sumBtn.disabled=false; updateResumState();
    // a template switch arrived mid-run → re-summarise now (it will re-reset speak).
    if(pendingResummarize){ pendingResummarize=false;
      if(!summaryCard.hidden && lastSegments && lastSegments.length){ resummarize(); return; } }
    // on-demand: enable 「朗讀摘要」 but DON'T auto-synthesise/auto-play.
    if(ok) setSpeakReady(true);
  }
}

// 「生成摘要」: finalize the transcript first, then summarise with the chosen template.
async function generateSummary(){
  if(summarizing) return;
  wsSend({type:"finalize"}); status("整理會議摘要中…","busy"); sumBtn.disabled=true;
  const tmpl=sumTmpl.value||"project", tmplLabel=templateName[tmpl]||tmpl;
  logEvent("生成摘要(模板:"+tmplLabel+"):送出 finalize,定稿逐字稿…");
  await new Promise(r=>setTimeout(r,1500));
  const lines=transcriptLines();
  if(!lines){ status("目前沒有可摘要的逐字稿。","err"); logEvent("無逐字稿可摘要"); sumBtn.disabled=false; updateResumState(); return; }
  await runSummary(tmpl, lines);
}

// 「重新摘要」: reuse the already-finalized transcript with the currently selected
// template — no re-recording, no re-finalize. Also triggered when the template
// dropdown changes while a summary is already on screen.
async function resummarize(){
  if(summarizing) return;
  const lines=transcriptLines();
  if(!lines){ status("目前沒有可重新摘要的逐字稿,請先生成摘要。","err"); return; }
  const tmpl=sumTmpl.value||"project";
  logEvent("重新摘要(模板:"+(templateName[tmpl]||tmpl)+",沿用同一份逐字稿)");
  await runSummary(tmpl, lines);
}

// ---------------- wire ----------------
createBtn.addEventListener("click",createMeeting);
refreshBtn.addEventListener("click",loadMeetings);
recBtn.addEventListener("click",recClick);
sumBtn.addEventListener("click",generateSummary);
resumBtn.addEventListener("click",resummarize);
if(speakBtn) speakBtn.addEventListener("click",speakCurrentSummary);
if(voiceSel){
  const sv=localStorage.getItem("vm_voice");           // remember last picked timbre
  if(sv && [...voiceSel.options].some(o=>o.value===sv)) voiceSel.value=sv;
  voiceSel.addEventListener("change",()=>{ localStorage.setItem("vm_voice",voiceSel.value); logEvent("朗讀音色 → "+voiceSel.value); });
}
sumTmpl.addEventListener("change",()=>{
  localStorage.setItem("vm_template",sumTmpl.value);
  logEvent("摘要模板 → "+(templateName[sumTmpl.value]||sumTmpl.value));
  // already produced a summary + still have the transcript → re-summarise with
  // the new template. If a run is in flight (e.g. TTS still synthesising),
  // queue it so the switch still takes effect once the current run finishes.
  if(summaryCard.hidden || !(lastSegments && lastSegments.length)) return;
  if(summarizing){ pendingResummarize=true; status("將在目前摘要完成後,改用新模板重新摘要…","busy"); return; }
  resummarize();
});
leaveBtn.addEventListener("click",leave);
delMtgBtn.addEventListener("click",deleteMeeting);
// reset the two-step delete confirm when leaving the meeting view
leaveBtn.addEventListener("click",resetDelMtg);
spkNum.addEventListener("change",()=>{ const n=spkNum.value?+spkNum.value:null; wsSend({type:"set_speakers",track:trackId,n}); logEvent("設定人數 = "+(n||"自動")); });
nameInp.value=localStorage.getItem("vm_name")||"";
loadTemplates();
loadMeetings();
setInterval(()=>{ if(lobby.hidden===false) loadMeetings(); }, 5000);  // refresh lobby list while waiting

'use strict';
const $ = id => document.getElementById(id);
let packages = [], pack, index = 0, draft = {reviewer:'', entries:{}, positions:{}}, draftKey;
let context, playing, generation = 0, bufferKey, buffer, sourceURL;
const note = (text, error = false) => { $('status').textContent = text; $('status').classList.toggle('error', error); };
const item = () => pack.items[index];
const key = row => pack.id + '/' + row.candidate_id;
const entry = row => draft.entries[key(row)] || {};
const ready = e => Boolean(e.usage && e.overlap && e.listened);

function persist() {
  draft.reviewer = $('reviewer').value;
  try { localStorage.setItem(draftKey, JSON.stringify(draft)); $('draft-status').textContent = '草稿已自动保存；可随时离开，回到同一地址继续。'; }
  catch { $('draft-status').textContent = '浏览器未能保存草稿，请先保存到本机或下载备份再离开。'; }
}
function collect() {
  if (!pack) return;
  draft.entries[key(item())] = {
    usage: document.querySelector('input[name=usage]:checked')?.value || '',
    overlap: document.querySelector('input[name=overlap]:checked')?.value || '',
    start: $('start').value, end: $('end').value, scope: $('scope').value,
    sound_identity: $('sound').value, notes: $('notes').value, listened: $('listened').checked
  };
  persist(); progress(); draw();
}
function progress() {
  const count = pack.items.filter(row => ready(entry(row))).length;
  $('progress-text').textContent = `已作答 ${count} / ${pack.items.length}`;
  $('progress').max = pack.items.length; $('progress').value = count;
}
function stop() {
  generation++;
  $('audio').pause();
  if (playing) { playing.stop(); playing = null; }
}
function render() {
  stop();
  const row = item(), e = entry(row), chars = Array.from(row.text), offset = Number(row.character_offset);
  $('heading').textContent = `第 ${index + 1} 条`;
  $('hint').textContent = row.character ? `请判断标出的「${row.character}」。` : '请找一处明确的普通语音；若没有或拿不准，选“不确定”并留言。';
  $('transcript').replaceChildren();
  if (row.character && Number.isInteger(offset) && offset >= 0) {
    $('transcript').append(document.createTextNode(chars.slice(0, offset).join('')));
    const mark = document.createElement('mark'); mark.textContent = chars.slice(offset, offset + Array.from(row.character).length).join('');
    $('transcript').append(mark, document.createTextNode(chars.slice(offset + Array.from(row.character).length).join('')));
  } else $('transcript').textContent = row.text;
  $('audio').src = row.audio_url;
  $('position').textContent = '播放位置 0.000 秒';
  for (const name of ['usage','overlap']) for (const control of document.querySelectorAll(`input[name=${name}]`)) control.checked = control.value === e[name];
  for (const name of ['start','end','scope','notes']) $(name).value = e[name] || '';
  $('sound').value = e.sound_identity || ''; $('listened').checked = Boolean(e.listened);
  $('start').max = $('end').max = row.frames / row.sample_rate;
  $('previous').disabled = index === 0; $('next').disabled = index === pack.items.length - 1;
  $('jump').max = pack.items.length; $('jump').value = index + 1;
  draft.positions[pack.id] = index; persist(); progress(); draw(); note('');
  if ($('boundary-panel').open) loadBuffer().then(draw).catch(e => note(e.message, true));
}
async function loadBuffer() {
  const row = item(), url = row.audio_url;
  if (bufferKey === url) return buffer;
  const response = await fetch(url);
  if (!response.ok) throw new Error('音频加载失败，请稍后重新播放。');
  const raw = await response.arrayBuffer();
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', raw)), b => b.toString(16).padStart(2,'0')).join('');
  if (hash !== row.audio_sha256) throw new Error('音频版本不符，请停止复核并告知我。');
  const decoder = new OfflineAudioContext(1, row.frames, row.sample_rate);
  const result = await decoder.decodeAudioData(raw);
  if (result.length !== row.frames || result.sampleRate !== row.sample_rate || result.numberOfChannels !== 1) throw new Error('音频格式不符。');
  if (item().audio_url === url) { bufferKey = url; buffer = result; }
  return result;
}
function bounds() {
  const row = item();
  if ($('start').value === '' || $('end').value === '') throw new Error('请先填写起点和终点。');
  const a = Math.round(Number($('start').value) * row.sample_rate), b = Math.round(Number($('end').value) * row.sample_rate);
  if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || a >= b || b > row.frames) throw new Error('请检查起止位置：终点需晚于起点，且不能超出片段。');
  return [a,b];
}
async function playPart(part) {
  const row = item(), [a,b] = bounds(), pad = Math.round(.8 * row.sample_rate);
  const range = {target:[a,b], before:[Math.max(0,a-pad),a], after:[b,Math.min(row.frames,b+pad)]}[part];
  if (range[0] === range[1]) throw new Error('这一侧没有音频。');
  stop(); const token = generation;
  context ||= new AudioContext(); await context.resume();
  const decoded = await loadBuffer();
  if (token !== generation) return;
  const source = context.createBufferSource(); source.buffer = decoded; source.connect(context.destination); playing = source;
  source.onended = () => { if (playing === source) playing = null; };
  source.start(0, range[0] / row.sample_rate, (range[1] - range[0]) / row.sample_rate);
  note(`正在播放${{target:'所选范围',before:'目标前',after:'目标后'}[part]}。`);
}
function draw() {
  const canvas = $('wave'), ctx = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
  ctx.clearRect(0,0,w,h);
  if (!pack || bufferKey !== item().audio_url) { ctx.fillStyle='#526b64'; ctx.font='20px system-ui'; ctx.fillText('打开此栏后加载波形',20,75); return; }
  const row = item(), pcm = buffer.getChannelData(0), duration = row.frames / row.sample_rate;
  const a = Number($('start').value), b = Number($('end').value);
  if ($('start').value !== '' && $('end').value !== '' && b > a) { ctx.fillStyle='#d8eddf'; ctx.fillRect(a/duration*w,0,(b-a)/duration*w,h); }
  ctx.strokeStyle='#357b68'; ctx.beginPath();
  for(let x=0;x<w;x++) { let low=0, high=0; for(let j=Math.floor(x/w*pcm.length);j<Math.floor((x+1)/w*pcm.length);j++){low=Math.min(low,pcm[j]);high=Math.max(high,pcm[j]);} ctx.moveTo(x,h/2+low*h*.48);ctx.lineTo(x,h/2+high*h*.48); }
  ctx.stroke();ctx.strokeStyle='#b97c10';ctx.beginPath();const x=$('audio').currentTime/duration*w;ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();
}
function payload() {
  collect();
  if (!draft.reviewer.trim()) throw new Error('请先在顶部填写你的代号。');
  const groups = []; let unfinished = 0;
  for (const p of packages) {
    const updates = [];
    for (const row of p.items) {
      const e = draft.entries[p.id+'/'+row.candidate_id]; if (!e) continue;
      if (!ready(e)) { if (Object.values(e).some(Boolean)) unfinished++; continue; }
      let a = null, b = null;
      if (e.start !== '' || e.end !== '') {
        a = Math.round(Number(e.start)*row.sample_rate); b = Math.round(Number(e.end)*row.sample_rate);
        if (e.start === '' || e.end === '' || !Number.isInteger(a) || !Number.isInteger(b) || a < 0 || a >= b || b > row.frames) throw new Error(`「${p.title}」第${p.items.indexOf(row)+1}条起止位置不完整或越界，请修正或点“暂不标范围”。`);
        if (!e.scope) throw new Error(`「${p.title}」第${p.items.indexOf(row)+1}条需选择“所选范围是”。`);
      }
      updates.push({candidate_id:row.candidate_id,usage:e.usage,overlap:e.overlap,listened:true,start_sample:a,end_sample:b,scope:e.scope,sound_identity:e.sound_identity,notes:e.notes});
    }
    if (updates.length) groups.push({id:p.id,package_sha256:p.package_sha256,updates});
  }
  if (!groups.length) throw new Error('请先完成至少一条：用法、重叠情况，并勾选“我已听过”。范围可以稍后补。');
  return {body:{schema:'hearlo-joint-listening-v1',reviewer:draft.reviewer,confirmed:true,packages:groups}, unfinished};
}
function download(value) {
  if (sourceURL) URL.revokeObjectURL(sourceURL);
  sourceURL = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
  const link = document.createElement('a'); link.href=sourceURL; link.download='hearlo-joint-feedback-'+new Date().toISOString().replaceAll(':','-')+'.json';link.click();
}
async function init() {
  const response = await fetch('/api/packages'); if (!response.ok) throw new Error('材料加载失败。');
  packages = (await response.json()).packages;
  draftKey = 'hearlo-joint-listening-v1-' + packages.map(p=>p.package_sha256).join('-');
  const saved = localStorage.getItem(draftKey); if (saved) draft = JSON.parse(saved);
  $('reviewer').value = draft.reviewer;
  for (const p of packages) { const option=document.createElement('option');option.value=p.id;option.textContent=p.title;$('package').append(option); }
  pack = packages[0]; index = Math.min(draft.positions[pack.id] || 0, pack.items.length-1);
  $('card').hidden=false;$('package').disabled=false;$('save').disabled=false;$('download').disabled=false;
  render();
}
document.querySelectorAll('#card input:not(#jump),#card select,#card textarea').forEach(el=>el.addEventListener('input',()=>{stop();collect();}));
$('reviewer').addEventListener('input',persist);
$('package').onchange=()=>{collect();pack=packages.find(p=>p.id===$('package').value);index=draft.positions[pack.id]||0;render();};
$('previous').onclick=()=>{collect();if(index>0){index--;render();}};
$('next').onclick=()=>{collect();if(index<pack.items.length-1){index++;render();}};
$('next-pending').onclick=()=>{collect();for(let n=1;n<=pack.items.length;n++){const j=(index+n)%pack.items.length;if(!ready(entry(pack.items[j]))){index=j;render();return;}}note('本包均已作答，可保存反馈。');};
$('jump').onchange=()=>{collect();const n=Number($('jump').value);if(Number.isInteger(n)&&n>=1&&n<=pack.items.length){index=n-1;render();}else $('jump').value=index+1;};
$('boundary-panel').ontoggle=()=>{if($('boundary-panel').open)loadBuffer().then(draw).catch(e=>note(e.message,true));};
$('wave').onclick=event=>{stop();const rect=$('wave').getBoundingClientRect();$('audio').currentTime=Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width))*item().frames/item().sample_rate;draw();};
$('audio').ontimeupdate=()=>{$('position').textContent=`播放位置 ${$('audio').currentTime.toFixed(3)} 秒`;if($('boundary-panel').open)draw();};
$('audio').onplay=()=>{generation++;if(playing){playing.stop();playing=null;}};
$('audio').onerror=()=>note('原声加载失败，请检查本地服务是否仍在运行。',true);
for(const name of ['start','end'])$('mark-'+name).onclick=()=>{stop();$(name).value=$('audio').currentTime.toFixed(3);collect();};
for(const part of ['target','before','after'])$('play-'+part).onclick=()=>playPart(part).catch(e=>note(e.message,true));
$('stop').onclick=stop;
$('clear-bounds').onclick=()=>{stop();$('start').value='';$('end').value='';$('scope').value='';collect();};
$('save').onclick=async()=>{
  try{const {body,unfinished}=payload();$('save').disabled=true;const response=await fetch('/api/feedback',{method:'POST',headers:{'Content-Type':'application/json','X-Hearlo-Review':'1'},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw new Error(result.error);note(`已保存 ${result.count} 条反馈到本机。你只需告诉我“已保存”即可。${unfinished?`另有 ${unfinished} 条未完成，仍在草稿中。`:''}`);}
  catch(e){note(e.message,true);}finally{$('save').disabled=false;}
};
$('download').onclick=()=>{try{const {body}=payload();download(body);note('JSON备份已生成。若未保存到本机，请把备份文件交给我。');}catch(e){note(e.message,true);}};
init().catch(e=>note('页面未能加载：'+e.message,true));

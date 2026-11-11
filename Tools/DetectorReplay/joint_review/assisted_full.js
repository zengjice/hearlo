'use strict';
const $=id=>document.getElementById(id);
let data,draft={reviewer:'',entries:{},index:null,revision:0},draftKey,index=0,context,playing,generation=0;
let activeBuffer=null,view=[0,1],dragEdge=null;
const cache=new Map();
const current=()=>data.items[index];
const state=()=>reviewState(current(),draft.entries,data.saved_answers);
function note(message,error=false){$('status').textContent=message;$('status').className=error?'error':'';}
function stop(){generation++;$('audio').pause();if(playing){playing.stop();playing=null;}}
function persist(){
  draft.index=index;
  try{localStorage.setItem(draftKey,JSON.stringify(draft));$('draft-status').textContent='草稿已自动保存；点“保存”后同步到本机，换浏览器也可恢复已保存意见。';}
  catch{$('draft-status').textContent='浏览器草稿保存失败，请尽快点上方“保存全部已确认内容”。';}
}
function entries(){return data.items.map(i=>reviewState(i,draft.entries,data.saved_answers));}
function updateStats(){
  const states=entries(),answered=states.filter(reviewAnswered).length,problems=states.filter(s=>reviewAnswered(s)&&reviewProblem(s)).length;
  $('stats').textContent=`共 ${states.length} 条 · 已回答 ${answered} · 待回答 ${states.length-answered} · 需调整／不确定 ${problems}`;
  $('progress').max=states.length;$('progress').value=answered;
}
function matches(i){
  const item=data.items[i],s=reviewState(item,draft.entries,data.saved_answers),filter=$('filter').value,q=$('search').value.trim();
  if(q&&!(`${item.original_index||i+1} ${item.target_text_hint} ${item.text}`).includes(q))return false;
  return filter==='all'||filter==='pending'&&!reviewAnswered(s)||filter==='priority'&&item.review_priority&&!reviewAnswered(s)||filter==='answered'&&reviewAnswered(s)||
    filter==='problems'&&reviewProblem(s)&&reviewAnswered(s)||filter==='unresolved'&&item.proposed_samples===null;
}
function chooseNext(direction=1){
  for(let n=1;n<=data.items.length;n++){const j=(index+direction*n+data.items.length)%data.items.length;if(matches(j)){index=j;return;}}
}
function edit(patch){
  draft.entries[reviewKey(current())]=reviewEdit(state(),patch,++draft.revision);
  persist();updateStats();updateRange();
}
function updateRange(){
  const s=state(),item=current(),range=s.selected_samples;
  if(range&&(range[0]<view[0]||range[1]>view[1])){const pad=Math.round(.8*item.sample_rate);view=[Math.max(0,range[0]-pad),Math.min(item.frames,range[1]+pad)];}
  $('range-label').textContent=range?`当前选区：${(range[0]/item.sample_rate).toFixed(3)}–${(range[1]/item.sample_rate).toFixed(3)}秒`:'本条没有可用目标范围。';
  const tail=item.tail_extension,extended=tail?.delta_ms>0;
  $('tail-note').hidden=!extended;
  $('tail-note').textContent=extended?`尾部建议：终点自动延长 ${tail.delta_ms}ms。${JSON.stringify(range)===JSON.stringify(item.proposed_samples)?'请试听后确认。':'当前保留你选择的范围，可恢复机器建议。'}`:'';
  $('original-range').hidden=!extended;
  $('confirm-no-overlap').textContent=item.requires_mixed_confirmation&&s.language_mix!=='no'?'已听，含中英且无重叠，确认':'已听，无重叠并确认';
  $('range-warning').hidden=item.proposed_samples!==null;
  $('range-warning').textContent='机器未能确定目标位置。可先标记需要调整／不确定；若要自行微调，展开下栏，从原句范围开始。原句范围不会自动当成目标答案。';
  const valid=reviewValidRange(range,item.frames);
  for(const name of ['play-target','play-before','play-after','confirm','confirm-no-overlap'])$(name).disabled=!valid;
  $('item-status').textContent=reviewAnswered(s)?(s.verdict==='accept'?'已有确认意见':'已标记疑问'):'机器初标，待确认';
  draw();
}
async function decoded(item){
  const key=reviewKey(item);
  if(!cache.has(key)){
    const pending=(async()=>{
      const response=await fetch(item.audio_url);if(!response.ok)throw new Error('原声读取失败。');
      const raw=await response.arrayBuffer();
      if(item.audio_sha256){const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),n=>n.toString(16).padStart(2,'0')).join('');if(hash!==item.audio_sha256)throw new Error('原声摘要不符，请停止本条复核。');}
      const decoder=new OfflineAudioContext(1,item.frames,item.sample_rate),buffer=await decoder.decodeAudioData(raw);
      if(buffer.length!==item.frames||buffer.sampleRate!==item.sample_rate||buffer.numberOfChannels!==1)throw new Error('音频格式不符。');
      return buffer;
    })();cache.set(key,pending);if(cache.size>3)cache.delete(cache.keys().next().value);
    pending.catch(()=>{if(cache.get(key)===pending)cache.delete(key);});
  }
  return cache.get(key);
}
function render(){
  stop();activeBuffer=null;
  if(!matches(index)){const found=data.items.findIndex((_,i)=>i>=index&&matches(i));index=found>=0?found:data.items.findIndex((_,i)=>matches(i));}
  if(index<0){index=0;$('card').hidden=true;$('empty').hidden=false;updateStats();persist();return;}
  $('card').hidden=false;$('empty').hidden=true;
  const item=current(),s=state(),chars=Array.from(item.text),offset=item.target_offset,width=Array.from(item.target_text_hint).length;
  $('heading').textContent=`原编号 ${item.original_index||index+1} / ${data.items.length} · ${item.target_text_hint}`;
  $('text').replaceChildren();const mark=document.createElement('mark');mark.textContent=chars.slice(offset,offset+width).join('');
  $('text').append(document.createTextNode(chars.slice(0,offset).join('')),mark,document.createTextNode(chars.slice(offset+width).join('')));
  $('basis').textContent='文字初判：'+(item.suggestion_basis||'用途建议待听音确认');
  $('usage').value=s.usage;$('overlap').value=s.overlap;$('sound').value=s.sound_identity||'';$('notes').value=s.notes||'';
  $('mixed-label').hidden=!item.requires_mixed_confirmation;$('mixed').value=s.language_mix;
  $('usage').disabled=item.human_usage!==null&&!item.allow_usage_revision;
  $('overlap').disabled=item.human_overlap!==null&&!item.allow_usage_revision;
  $('audio').src=item.audio_url;$('jump').value=index+1;$('jump').max=data.items.length;
  const range=s.selected_samples||item.preview_samples||[0,item.frames],padding=Math.round(item.sample_rate*.8);
  view=[Math.max(0,range[0]-padding),Math.min(item.frames,range[1]+padding)];
  updateStats();updateRange();persist();
  const key=reviewKey(item);
  decoded(item).then(buffer=>{if(reviewKey(current())===key){activeBuffer=buffer;draw();}}).catch(e=>note(e.message,true));
}
async function play(part){
  const item=current(),range=state().selected_samples;
  if(!reviewValidRange(range,item.frames))throw new Error('请先选择合法范围。');
  const [a,b]=range,pad=Math.round(.8*item.sample_rate),[lo,hi]={target:[a,b],before:[Math.max(0,a-pad),a],after:[b,Math.min(item.frames,b+pad)]}[part];
  if(lo===hi)throw new Error('这一侧没有音频。');
  stop();const token=generation;context ||=new AudioContext();await context.resume();const buffer=await decoded(item);if(token!==generation)return;
  const source=context.createBufferSource();source.buffer=buffer;source.connect(context.destination);playing=source;
  source.onended=()=>{if(playing===source)playing=null;};source.start(0,lo/item.sample_rate,(hi-lo)/item.sample_rate);
  note('正在播放'+{target:'当前范围',before:'选区前',after:'选区后'}[part]+'。');
}
function draw(){
  const canvas=$('wave'),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
  ctx.clearRect(0,0,w,h);if(!data||!activeBuffer)return;
  const pcm=activeBuffer.getChannelData(0),range=state().selected_samples,span=view[1]-view[0];
  const x=n=>(n-view[0])/span*w;
  if(range){ctx.fillStyle='#d8eddf';ctx.fillRect(x(range[0]),0,x(range[1])-x(range[0]),h);}
  ctx.strokeStyle='#357b68';ctx.beginPath();
  for(let i=0;i<w;i++){let low=0,high=0;for(let j=Math.floor(view[0]+i/w*span);j<Math.min(pcm.length,Math.floor(view[0]+(i+1)/w*span));j++){low=Math.min(low,pcm[j]);high=Math.max(high,pcm[j]);}ctx.moveTo(i,h/2+low*h*.45);ctx.lineTo(i,h/2+high*h*.45);}ctx.stroke();
  if(range){ctx.fillStyle='#b97c10';for(const n of range)ctx.fillRect(x(n)-3,0,6,h);}
}
function setRange(range,save=true){
  const item=current();if(!reviewValidRange(range,item.frames))return;
  draft.entries[reviewKey(item)]=reviewEdit(state(),{selected_samples:range},++draft.revision);
  updateStats();updateRange();if(save)persist();
}
function confirm(verdict,noOverlap=false){
  try{stop();draft.entries[reviewKey(current())]=reviewConfirm(state(),current(),verdict,++draft.revision,noOverlap);persist();chooseNext();render();note('本条已记入草稿；可继续复核，再一次保存。');}
  catch(e){note(e.message,true);}
}
async function save(){
  try{
    if(!draft.reviewer.trim())throw new Error('请先填写复核者代号。');
    const updates=reviewUpdates(data.items,draft.entries,data.saved_answers);
    if(!updates.length)throw new Error('没有新的已确认内容；之前保存的意见仍保留。');
    const revisions=new Map(updates.map(u=>[u.package_id+'/'+u.candidate_id,draft.entries[u.package_id+'/'+u.candidate_id]._rev]));
    $('save').disabled=true;
    const response=await fetch('/api/assisted-feedback',{method:'POST',headers:{'Content-Type':'application/json','X-Hearlo-Review':'1'},
      body:JSON.stringify({schema:'hearlo-assisted-boundary-v1',package_sha256:data.package_sha256,reviewer:draft.reviewer,confirmed:true,updates})});
    const result=await response.json();if(!response.ok)throw new Error(result.error);
    for(const row of result.feedback.updates){const key=row.package_id+'/'+row.candidate_id;data.saved_answers[key]={...row,reviewer:result.feedback.reviewer,recorded_at:result.feedback.recorded_at};if(draft.entries[key]?._rev===revisions.get(key))delete draft.entries[key];}
    persist();render();note(`已保存 ${result.count} 条意见到本机。可继续下一条；已保存内容不会丢失。`);
  }catch(e){note(e.message,true);}finally{$('save').disabled=false;}
}
async function init(){
  const response=await fetch('/api/assisted-package'+location.search);if(!response.ok)throw new Error((await response.json()).error||'初标材料读取失败。');
  data=await response.json();data.saved_answers ||= {};
  draftKey='hearlo-assisted-full-v1-'+data.package_sha256;
  const previous=data.previous_package_sha256?localStorage.getItem('hearlo-assisted-full-v1-'+data.previous_package_sha256):null;
  draft=reviewRestoreDraft(localStorage.getItem(draftKey),previous);
  draft.entries ||= {};draft.revision ||= 0;
  $('reviewer').value=draft.reviewer;index=draft.index??0;
  $('priority-filter').hidden=!data.priority_review;
  if(data.priority_review&&data.items.some(i=>i.review_priority&&!reviewAnswered(reviewState(i,draft.entries,data.saved_answers))))$('filter').value='priority';
  $('intro').textContent=data.review_intro||`全部 ${data.items.length} 条已集中到这里。${data.previous_package_sha256?'未保存人工意见的条目已检查尾部延长；已保存确认和旧版草稿保留。':''}先听音，建议正确就确认；有问题拖动范围两端或用±20ms微调。机器用途来自文字、重叠待你确认。`;
  $('save').disabled=false;render();
}
$('reviewer').oninput=()=>{draft.reviewer=$('reviewer').value;persist();};
for(const [id,field] of [['usage','usage'],['overlap','overlap'],['sound','sound_identity']])$(id).onchange=()=>{stop();edit({[field]:$(id).value});};
$('mixed').onchange=()=>{stop();edit({language_mix:$('mixed').value});};
$('notes').oninput=()=>edit({notes:$('notes').value});
$('filter').onchange=render;$('search').oninput=render;
$('previous').onclick=()=>{chooseNext(-1);render();};$('next').onclick=()=>{chooseNext();render();};
$('jump').onchange=()=>{const n=Number($('jump').value);if(Number.isInteger(n)&&n>=1&&n<=data.items.length){$('filter').value='all';$('search').value='';index=n-1;render();}};
$('audio').onplay=()=>{generation++;if(playing){playing.stop();playing=null;}};
for(const part of ['target','before','after'])$('play-'+part).onclick=()=>play(part).catch(e=>note(e.message,true));
$('stop').onclick=stop;$('confirm').onclick=()=>confirm('accept');$('confirm-no-overlap').onclick=()=>confirm('accept',true);
$('needs-adjust').onclick=()=>confirm('adjust');$('uncertain').onclick=()=>confirm('uncertain');$('save').onclick=save;
document.querySelectorAll('[data-edge]').forEach(button=>button.onclick=()=>{stop();const range=state().selected_samples?.slice();if(!range)return;const edge=Number(button.dataset.edge),delta=Number(button.dataset.delta)*Math.round(.02*current().sample_rate);range[edge]=edge===0?Math.max(0,Math.min(range[1]-1,range[0]+delta)):Math.min(current().frames,Math.max(range[0]+1,range[1]+delta));setRange(range);});
$('reset-range').onclick=()=>{stop();edit({selected_samples:current().proposed_samples?.slice()||null});};
$('original-range').onclick=()=>{stop();edit({selected_samples:current().original_proposed_samples?.slice()||null});};
$('manual-range').onclick=()=>{stop();const range=current().preview_samples||[0,current().frames];setRange(range.slice());};
$('adjust').ontoggle=draw;
$('wave').onpointerdown=event=>{const range=state().selected_samples;if(!range)return;stop();const rect=$('wave').getBoundingClientRect(),sample=view[0]+(event.clientX-rect.left)/rect.width*(view[1]-view[0]);dragEdge=Math.abs(sample-range[0])<=Math.abs(sample-range[1])?0:1;$('wave').setPointerCapture(event.pointerId);};
$('wave').onpointermove=event=>{if(dragEdge===null)return;const rect=$('wave').getBoundingClientRect(),sample=Math.round(view[0]+Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width))*(view[1]-view[0])),range=state().selected_samples.slice();range[dragEdge]=dragEdge===0?Math.min(range[1]-1,sample):Math.max(range[0]+1,sample);setRange(range,false);};
$('wave').onpointerup=$('wave').onpointercancel=()=>{dragEdge=null;persist();};
window.addEventListener('pagehide',stop);init().catch(e=>note(e.message,true));

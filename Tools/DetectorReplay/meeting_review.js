'use strict';
const $=id=>document.getElementById(id), names={weaken:'弱化',keep:'保留',unknown:'不确定'};
let pack,states=[],index=0,selected=null,view=[0,1],buffer,context,playing,playToken=0;
let key,dirty={},revision=0,adding=false,drag=null;
const segment=()=>pack.segments[index], state=()=>states[index];
const active=()=>state().annotations.find(a=>a.id===selected);
const boundaryReview=()=>pack?.role==='diagnostic_boundary_reference_only';
function message(text,error=false){$('status').textContent=text;$('status').className=error?'error':'';}
function stop(){++playToken;if(playing){playing.stop();playing=null;}}
function persist(){
  try{localStorage.setItem(key,JSON.stringify({index,dirty,revision}));$('draft-status').textContent=Object.keys(dirty).length?'有未提交修改；浏览器草稿已保留。':'没有未保存修改。';}
  catch{message('浏览器草稿保存失败，请及时点保存到本机。',true);}
}
function touch(){dirty[segment().id]={state:structuredClone(state()),revision:++revision};persist();stats();}
function edit(annotations){
  const next=meetingEdit(state(),annotations);meetingValidate(next,segment());states[index]=next;
  $('listened').checked=false;touch();
}
function stats(){
  const complete=states.filter(x=>x.coverage==='complete').length,partial=states.filter(x=>x.coverage==='partial').length;
  $('stats').textContent=`共 ${states.length} 段 · 检查完整 ${complete} · 只确认范围 ${partial} · 待检查 ${states.length-complete-partial}`;
  const nav=$('segments');nav.replaceChildren();
  states.forEach((s,i)=>{const b=document.createElement('button');b.textContent=`${i+1}${s.coverage==='complete'?' ✓':s.coverage==='partial'?' ◐':''}`;b.className=i===index?'current':'';b.onclick=()=>navigate(i);nav.append(b);});
  if(pack){$('coverage').textContent=(boundaryReview()?{unreviewed:'这一处还没确认。彩色框可拖动修改。',partial:'已确认这些范围；请保存到本机。',complete:'这一段已确认。'}:{unreviewed:'本段待确认：机器建议和未确认修改暂不进入训练标签。',partial:'已确认所标范围；其余声音保持不确定。',complete:'已检查完整；未圈出内容为保留，明确不确定范围仍跳过。'})[state().coverage];}
}
function navigate(i){stop();index=Math.max(0,Math.min(states.length-1,i));selected=null;adding=false;render();persist();}
function render(){
  const s=segment();view=[s.start,s.end];$('heading').textContent=`第 ${index+1} / ${states.length} 段 · ${(s.start/pack.source_rate).toFixed(3)}–${(s.end/pack.source_rate).toFixed(3)} 秒`;
  $('segment-note').value=state().note||'';$('listened').checked=state().listened===true;
  $('previous').disabled=index===0;$('next').disabled=index===states.length-1;
  if(!active())selected=state().annotations[0]?.id||null;
  stats();renderRanges();draw();
}
function renderRanges(){
  $('ranges').replaceChildren();$('empty').hidden=state().annotations.length!==0;
  for(const a of [...state().annotations].sort((a,b)=>a.start-b.start)){
    const row=document.createElement('div');row.className='range-row'+(a.id===selected?' active':'');
    const info=document.createElement('div');info.className='row';
    const time=document.createElement('strong');time.textContent=`${(a.start/pack.source_rate).toFixed(3)}–${(a.end/pack.source_rate).toFixed(3)} 秒`;
    const pill=document.createElement('span');pill.className='pill '+a.label;pill.textContent=names[a.label];
    const note=document.createElement('span');note.className='muted';note.textContent=a.prior_content_confirmed?'已有人工内容确认':a.origin==='cloud_coarse_proposal'?'粗略位置建议':a.origin==='user'?'手动标记':'模型位置建议';
    const choose=()=>{stop();selected=a.id;renderRanges();draw();};
    const controls=document.createElement('div');controls.className='row';
    const listen=document.createElement('button');listen.className='primary range-play';listen.textContent=boundaryReview()?'② 只听彩色框内':'▶ 只听这段';listen.disabled=!buffer;
    listen.onclick=()=>{choose();play(a.start,a.end);};
    const nearby=document.createElement('button');nearby.className='range-context';nearby.textContent='听前后文';nearby.disabled=!buffer;
    nearby.onclick=()=>{choose();play(Math.max(0,a.start-pack.source_rate),Math.min(pack.source_frames,a.end+pack.source_rate));};
    const adjust=document.createElement('button');adjust.textContent='调整范围／标签';adjust.onclick=()=>{choose();$('wave').scrollIntoView({block:'start',behavior:'smooth'});};
    info.append(time,pill,note);controls.append(listen,nearby,adjust);row.append(info,controls);$('ranges').append(row);
  }
  updateEditor();
}
function updateEditor(){
  const a=active();$('editor').hidden=!a;$('mode').textContent=adding?'正在新增：在波形上拖动选择，完成后可改标签。':'';
  $('play-before').disabled=!buffer||!a||a.start===0;
  $('play-target').disabled=!buffer||!a;
  $('play-after').disabled=!buffer||!a||a.end===pack.source_frames;
  $('partition-times').textContent=a?`前文 ${(Math.max(0,a.start-pack.source_rate)/pack.source_rate).toFixed(3)}–${(a.start/pack.source_rate).toFixed(3)}s ｜ 选中 ${(a.start/pack.source_rate).toFixed(3)}–${(a.end/pack.source_rate).toFixed(3)}s ｜ 后文 ${(a.end/pack.source_rate).toFixed(3)}–${(Math.min(pack.source_frames,a.end+pack.source_rate)/pack.source_rate).toFixed(3)}s`:'先选择波形中的一个范围。';
  if(!a)return;
  $('label').value=a.label;$('start').value=(a.start/pack.source_rate).toFixed(3);$('end').value=(a.end/pack.source_rate).toFixed(3);$('range-note').value=a.note||'';
  $('origin').textContent=a.prior_content_confirmed?'此处已有你的内容确认。范围有问题可微调；修改后需重新确认本段。':'这只是建议范围。请听音决定标签与边界，不确定可以保留为跳过。';
}
async function play(lo,hi){
  try{
    if(!buffer)throw Error('音频仍在加载，请稍候。');
    if(hi<=lo)throw Error('该侧没有可播放的声音。');
    stop();const token=playToken;context ||=new AudioContext();await context.resume();if(token!==playToken)return;
    const source=context.createBufferSource();source.buffer=buffer;source.connect(context.destination);playing=source;
    source.onended=()=>{if(playing===source)playing=null;};source.start(0,lo/pack.source_rate,(hi-lo)/pack.source_rate);
    message(`播放 ${(lo/pack.source_rate).toFixed(2)}–${(hi/pack.source_rate).toFixed(2)} 秒原声。`);
  }catch(error){message(error.message,true);}
}
function draw(){
  const canvas=$('wave'),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
  ctx.clearRect(0,0,w,h);if(!pack)return;
  const width=view[1]-view[0],px=n=>(n-view[0])/width*w;
  const colors={weaken:'#d8eede',keep:'#dae9fc',unknown:'#ffedc5'};
  for(const a of state().annotations){ctx.fillStyle=colors[a.label];ctx.fillRect(px(a.start),0,px(a.end)-px(a.start),h);}
  if(drag?.type==='new'){ctx.fillStyle='#d8eede88';ctx.fillRect(px(Math.min(drag.start,drag.current)),0,Math.abs(px(drag.current)-px(drag.start)),h);}
  if(buffer){
    const channels=Array.from({length:buffer.numberOfChannels},(_,i)=>buffer.getChannelData(i));ctx.strokeStyle='#3f6476';ctx.beginPath();
    for(let i=0;i<w;i++){let min=0,max=0;const a=Math.floor(view[0]+i/w*width),b=Math.min(buffer.length,Math.ceil(view[0]+(i+1)/w*width));
      for(let j=a;j<b;j++)for(const data of channels){min=Math.min(min,data[j]);max=Math.max(max,data[j]);}
      ctx.moveTo(i,h/2-min*h*.46);ctx.lineTo(i,h/2-max*h*.46);
    }ctx.stroke();
  }
  const a=active();if(a){ctx.fillStyle='#a87513';for(const edge of [a.start,a.end])ctx.fillRect(px(edge)-3,0,6,h);}
  $('time-axis').replaceChildren();for(let i=0;i<=4;i++){const t=document.createElement('span');t.style.flex='1';t.textContent=((view[0]+width*i/4)/pack.source_rate).toFixed(2)+'s';$('time-axis').append(t);}
}
function changeSelected(patch){
  try{
    stop();const a=active();if(!a)return;
    edit(state().annotations.map(x=>x.id===selected?{...x,...patch,prior_content_confirmed:false}:x));renderRanges();draw();
  }catch(error){message(error.message,true);updateEditor();}
}
function confirm(coverage){
  try{stop();states[index]=meetingConfirm(state(),segment(),coverage,$('listened').checked);touch();stats();message('本段已确认在草稿中，请点底部保存到本机。');}
  catch(error){message(error.message,true);}
}
async function save(){
  const captured=structuredClone(dirty),ids=Object.keys(captured);
  if(!ids.length){message('没有未保存修改。');return;}
  $('save').disabled=true;
  try{
    const updates=ids.map(id=>captured[id].state);updates.forEach(row=>meetingValidate(row,pack.segments.find(s=>s.id===row.id)));
    const payload={schema:'hearlo-continuous-annotation-feedback-v1',package_sha256:pack.package_sha256,recorded_at:new Date().toISOString(),
      confirmation_method:'Explicit per-segment listening confirmation; unreviewed drafts remain unknown',updates,training_gate:false};
    const response=await fetch('/api/feedback/meeting',{method:'POST',headers:{'Content-Type':'application/json','X-Hearlo-Review':'1'},body:JSON.stringify(payload)});
    const result=await response.json();if(!response.ok||!result.saved)throw Error(result.error||'保存失败，草稿仍保留。');
    const restored=await fetch('/api/meeting-state');const latest=await restored.json();if(!restored.ok)throw Error(latest.error||'已保存，但重新读取失败；草稿仍保留。');
    for(const id of ids)if(dirty[id]?.revision===captured[id].revision)delete dirty[id];
    states=pack.segments.map(s=>dirty[s.id]?.state||meetingInitial(s,latest.saved[s.id]));persist();render();
    message(`已保存 ${ids.length} 段到本机。可以关闭页面，稍后继续。`);
  }catch(error){message(error.message,true);}finally{$('save').disabled=false;}
}
async function init(){
  const response=await fetch('/api/meeting-state');const data=await response.json();if(!response.ok)throw Error(data.error);
  pack=data.package;key='hearlo-meeting-training-'+pack.package_sha256;
  $('review-title').textContent=pack.review_title||`会议采样标注 · 原录音 ${(pack.source_frames/pack.source_rate).toFixed(2)} 秒`;
  if(pack.review_intro)$('review-intro').textContent=pack.review_intro;
  $('review-source').textContent=`本页 ${pack.segments.length} 段；已有 ${pack.initial_prior_content_count||0} 条人工内容确认，其余为待核对建议。先停止 Hearlo 接入。本页不录音、不上传，直接保存到本机。`;
  if(pack.usage_intro)$('review-usage').textContent=pack.usage_intro;
  if(boundaryReview()){
    $('review-intro').textContent='这页请你指出填充音的准确范围，帮助判断哪里留了残音、哪里夹了正常字。共3处，可以先做第1处。';
    $('boundary-help').hidden=false;
    $('play-core').textContent='① 听整句原声';
    $('range-help').textContent='先听原声，再用波形下方的“只听前文 / 只听选中范围 / 只听后文”分别检查两端。“听前后文”用于连起来听。';
    $('label').options[0].textContent='这是要处理的呃／额';
    $('label').options[1].textContent='这是正常内容，应保留';
    $('label').options[2].textContent='我不确定';
    $('complete').hidden=true;
    $('partial').textContent='确认以上范围';$('partial').classList.add('primary');
    $('save').textContent='保存到本机';
    $('confirmation-hint').textContent='微调后点“确认以上范围”，最后点“保存到本机”。可以只做一处就保存；其他声音不会自动被标为正常。';
  }
  let restored={};try{restored=JSON.parse(localStorage.getItem(key)||'{}');}catch{}
  dirty=restored.dirty||{};revision=restored.revision||0;index=Math.max(0,Math.min(pack.segments.length-1,restored.index||0));
  states=pack.segments.map(s=>dirty[s.id]?.state||meetingInitial(s,data.saved[s.id]));states.forEach((s,i)=>meetingValidate(s,pack.segments[i]));
  $('card').hidden=false;$('save').disabled=false;render();persist();
  const audioResponse=await fetch('/recording.wav');if(!audioResponse.ok)throw Error('原声读取失败。');const bytes=await audioResponse.arrayBuffer();
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');if(hash!==pack.audio_sha256)throw Error('原声摘要不符。');
  buffer=await new OfflineAudioContext(pack.channels,pack.source_frames,pack.source_rate).decodeAudioData(bytes);
  if(buffer.length!==pack.source_frames||buffer.sampleRate!==pack.source_rate||buffer.numberOfChannels!==pack.channels)throw Error('音频采样坐标不符。');
  renderRanges();draw();message('原声已校验，可点击每条建议旁的“只听这段”。');
}
$('play-core').onclick=()=>play(segment().start,segment().end);$('play-context').onclick=()=>play(segment().context_start,segment().context_end);$('stop').onclick=stop;
$('play-target').onclick=()=>{const a=active();if(a)play(a.start,a.end);};
$('play-before').onclick=()=>{const a=active();if(a)play(Math.max(0,a.start-pack.source_rate),a.start);};
$('play-after').onclick=()=>{const a=active();if(a)play(a.end,Math.min(pack.source_frames,a.end+pack.source_rate));};
$('label').onchange=()=>changeSelected({label:$('label').value});
$('range-note').oninput=()=>{const a=active();if(a){a.note=$('range-note').value;touch();}};
$('segment-note').oninput=()=>{state().note=$('segment-note').value;touch();};
function applyRangeInputs(){changeSelected({start:Math.round(Number($('start').value)*pack.source_rate),end:Math.round(Number($('end').value)*pack.source_rate)});}
$('apply-range').onclick=applyRangeInputs;
$('start').onchange=applyRangeInputs;$('end').onchange=applyRangeInputs;
document.querySelectorAll('[data-edge]').forEach(b=>b.onclick=()=>{const a=active();if(a)changeSelected({[b.dataset.edge]:a[b.dataset.edge]+Number(b.dataset.delta)*Math.round(.02*pack.source_rate)});});
$('delete').onclick=()=>{if(!active())return;stop();edit(state().annotations.filter(a=>a.id!==selected));selected=null;renderRanges();draw();};
$('add').onclick=()=>{stop();adding=!adding;updateEditor();};
$('zoom').onclick=()=>{const a=active();if(a){view=[Math.max(segment().start,a.start-pack.source_rate*.5),Math.min(segment().end,a.end+pack.source_rate*.5)];draw();}};
$('reset-view').onclick=()=>{view=[segment().start,segment().end];draw();};
$('complete').onclick=()=>confirm('complete');$('partial').onclick=()=>confirm('partial');$('save').onclick=save;
$('previous').onclick=()=>navigate(index-1);$('next').onclick=()=>navigate(index+1);
function sampleAt(event){const r=$('wave').getBoundingClientRect();return Math.round(view[0]+Math.max(0,Math.min(1,(event.clientX-r.left)/r.width))*(view[1]-view[0]));}
$('wave').onpointerdown=event=>{
  if(!buffer)return;stop();const n=sampleAt(event);$('wave').setPointerCapture(event.pointerId);
  if(adding){drag={type:'new',start:n,current:n};draw();return;}
  const a=active(),width=$('wave').getBoundingClientRect().width,tolerance=(view[1]-view[0])*12/width;
  if(a&&Math.min(Math.abs(n-a.start),Math.abs(n-a.end))<=tolerance){drag={type:'edge',edge:Math.abs(n-a.start)<=Math.abs(n-a.end)?'start':'end'};return;}
  const hit=state().annotations.find(a=>a.start<=n&&n<=a.end);if(hit){selected=hit.id;renderRanges();draw();}
};
$('wave').onpointermove=event=>{
  if(!drag)return;const n=sampleAt(event);
  if(drag.type==='new'){drag.current=n;draw();return;}
  const a=active();if(!a)return;const proposed={...a,[drag.edge]:n,prior_content_confirmed:false};
  const annotations=state().annotations.map(x=>x.id===selected?proposed:x);
  try{meetingValidate({...state(),annotations},segment());states[index]=meetingEdit(state(),annotations);$('listened').checked=false;updateEditor();draw();}catch{}
};
$('wave').onpointerup=event=>{
  if(!drag)return;
  try{
    if(drag.type==='new'){
      const a=Math.min(drag.start,sampleAt(event)),b=Math.max(drag.start,sampleAt(event));
      if(b-a<Math.round(.02*pack.source_rate))throw Error('新增范围至少20ms；可放大波形后再拖动。');
      const item={id:'manual-'+crypto.randomUUID(),start:a,end:b,label:'weaken',origin:'user',note:'',prior_content_confirmed:false};
      edit([...state().annotations,item]);selected=item.id;adding=false;
    }else touch();
  }catch(error){message(error.message,true);}finally{drag=null;renderRanges();stats();draw();}
};
$('wave').onpointercancel=()=>{if(drag?.type==='edge')touch();drag=null;renderRanges();stats();draw();};
init().catch(error=>{$('load-error').textContent=error.message;message('加载失败，请保留草稿并告知错误。',true);});

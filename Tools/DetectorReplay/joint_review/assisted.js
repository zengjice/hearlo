'use strict';
let data, draft = {reviewer:'',entries:{}}, draftKey, context, playing, generation = 0;
const $ = id => document.getElementById(id);
const identity = item => item.package_id + '/' + item.candidate_id;
const cache = new Map();
function note(text,error=false){$('status').textContent=text;$('status').className=error?'error':'';}
function stop(){generation++;document.querySelectorAll('audio').forEach(a=>a.pause());if(playing){playing.stop();playing=null;}}
function persist(){try{localStorage.setItem(draftKey,JSON.stringify(draft));$('draft').textContent='草稿已保存。只提交已回答并确认听过的条目。';}catch{$('draft').textContent='草稿保存失败，请尽快点“保存反馈到本机”。';}}
async function decoded(item){
  if(cache.has(identity(item)))return cache.get(identity(item));
  const response=await fetch(item.audio_url);if(!response.ok)throw new Error('音频加载失败。');
  const decoder=new OfflineAudioContext(1,item.frames,item.sample_rate);
  const audio=await decoder.decodeAudioData(await response.arrayBuffer());
  if(audio.length!==item.frames||audio.sampleRate!==item.sample_rate||audio.numberOfChannels!==1)throw new Error('音频格式不符。');
  cache.set(identity(item),audio);return audio;
}
async function play(item,part){
  stop();const token=generation,[a,b]=item.proposed_samples,pad=Math.round(.8*item.sample_rate);
  const [lo,hi]={target:[a,b],before:[Math.max(0,a-pad),a],after:[b,Math.min(item.frames,b+pad)]}[part];
  if(lo===hi)throw new Error('这一侧没有音频。');
  context ||= new AudioContext();await context.resume();const buffer=await decoded(item);if(token!==generation)return;
  const source=context.createBufferSource();source.buffer=buffer;source.connect(context.destination);playing=source;
  source.onended=()=>{if(playing===source)playing=null;};source.start(0,lo/item.sample_rate,(hi-lo)/item.sample_rate);
  note('正在播放'+{target:'建议范围',before:'目标前',after:'目标后'}[part]+'。');
}
function card(item,index){
  const e=draft.entries[identity(item)] ||= {},section=document.createElement('section');
  const heading=document.createElement('h2');heading.textContent=`第 ${index+1} 条 · ${item.target_text_hint}`;section.append(heading);
  const text=document.createElement('p'),chars=Array.from(item.text),offset=item.target_offset,mark=document.createElement('mark');
  const width=Array.from(item.target_text_hint).length;
  mark.textContent=chars.slice(offset,offset+width).join('');text.append(document.createTextNode(chars.slice(0,offset).join('')),mark,document.createTextNode(chars.slice(offset+width).join('')));section.append(text);
  if(item.human_usage===null||item.human_overlap===null){
    const names={filler:'犹豫填充',semantic:'有意义的内容',backchannel:'回应／应答',non_target:'普通语音／其他声音',uncertain:'不确定'};
    const hint=document.createElement('p');hint.className='muted';hint.textContent=`机器用途建议：${names[item.suggested_usage]||'不确定'}（仅依据文字，待听音确认）`;section.append(hint);
    for(const [field,title,options] of [['usage','听音后，用法是',[['','请选择'],...Object.entries(names)]],['overlap','有其他人同时说话吗',[['','请选择'],['no','无重叠'],['yes','有重叠'],['uncertain','不确定']]]]){
      const label=document.createElement('label');label.textContent=title+' ';const select=document.createElement('select');select.dataset.field=field;
      for(const [value,title] of options){const option=document.createElement('option');option.value=value;option.textContent=title;select.append(option);}select.value=e[field]||'';select.onchange=()=>{e[field]=select.value;persist();};label.append(select);section.append(label);
    }
  }
  const audio=document.createElement('audio');audio.controls=true;audio.preload='metadata';audio.src=item.audio_url;
  audio.onplay=()=>{generation++;if(playing){playing.stop();playing=null;}document.querySelectorAll('audio').forEach(a=>{if(a!==audio)a.pause();});};section.append(audio);
  const range=document.createElement('p');range.className='muted';range.textContent=`机器建议：${(item.proposed_samples[0]/item.sample_rate).toFixed(3)}–${(item.proposed_samples[1]/item.sample_rate).toFixed(3)}秒（未人工确认）`;section.append(range);
  for(const [part,label] of [['target','听建议范围'],['before','听目标前'],['after','听目标后']]){const button=document.createElement('button');button.textContent=label;button.onclick=()=>play(item,part).catch(e=>note(e.message,true));section.append(button);}
  const choices=document.createElement('div');choices.className='choices';
  for(const [value,label] of [['accept','合适'],['adjust','需要调整'],['uncertain','不确定']]){const wrap=document.createElement('label'),radio=document.createElement('input');radio.type='radio';radio.name='verdict-'+index;radio.value=value;radio.checked=e.verdict===value;radio.onchange=()=>{e.verdict=value;persist();};wrap.append(radio,document.createTextNode(label));choices.append(wrap);}section.append(choices);
  const soundLabel=document.createElement('label');soundLabel.textContent='实际听到的声音 ';const sound=document.createElement('select');
  for(const [value,label] of [['','暂不判断'],['e','呃／额'],['en','嗯'],['um','um'],['uh','uh'],['er','er'],['erm','erm'],['other','其他'],['uncertain','不确定']]){const option=document.createElement('option');option.value=value;option.textContent=label;sound.append(option);}sound.value=e.sound_identity||'';sound.onchange=()=>{e.sound_identity=sound.value;persist();};soundLabel.append(sound);section.append(soundLabel);
  const notes=document.createElement('textarea');notes.rows=2;notes.maxLength=4000;notes.placeholder='可选：例如夹入下一个字、尾部残留';notes.value=e.notes||'';notes.oninput=()=>{e.notes=notes.value;persist();};section.append(notes);
  const heard=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.checked=Boolean(e.listened);check.onchange=()=>{e.listened=check.checked;persist();};heard.append(check,document.createTextNode('我已听过原声、建议范围和前后，以上是我的判断。'));section.append(heard);return section;
}
async function init(){
  const response=await fetch('/api/assisted-package'+location.search);if(!response.ok)throw new Error('初标材料尚未准备好。');data=await response.json();
  $('intro').textContent=data.items.some(i=>i.human_usage===null||i.human_overlap===null)?'本批已给出用途初判和范围建议。请听音确认或更正用法、重叠，再选切分合适／需调整／不确定；不用输入秒数。':'已保存的用法／重叠不用重做。听原声、建议范围及前后，只选合适／需调整／不确定，不用输入秒数。';
  draftKey='hearlo-assisted-boundary-v1-'+data.package_sha256;const saved=localStorage.getItem(draftKey);if(saved)draft=JSON.parse(saved);
  $('reviewer').value=draft.reviewer;$('reviewer').oninput=()=>{draft.reviewer=$('reviewer').value;persist();};
  data.items.forEach((item,index)=>$('cards').append(card(item,index)));$('save').disabled=false;persist();
}
$('save').onclick=async()=>{
  try{if(!draft.reviewer.trim())throw new Error('请先填写复核者代号。');const updates=data.items.filter(i=>{const e=draft.entries[identity(i)];return e?.verdict&&e.listened;}).map(i=>({package_id:i.package_id,candidate_id:i.candidate_id,...draft.entries[identity(i)]}));if(!updates.length)throw new Error('请先回答一条并确认听过。');
    $('save').disabled=true;const response=await fetch('/api/assisted-feedback',{method:'POST',headers:{'Content-Type':'application/json','X-Hearlo-Review':'1'},body:JSON.stringify({schema:'hearlo-assisted-boundary-v1',package_sha256:data.package_sha256,reviewer:draft.reviewer,confirmed:true,updates})});const result=await response.json();if(!response.ok)throw new Error(result.error);note(`已保存 ${result.count} 条切分反馈。原用法反馈未修改。`);
  }catch(e){note(e.message,true);}finally{$('save').disabled=false;}
};
window.addEventListener('pagehide',stop);init().catch(e=>note(e.message,true));

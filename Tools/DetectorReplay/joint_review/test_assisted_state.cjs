const test=require('node:test');
const assert=require('node:assert/strict');
const s=require('./assisted_state.js');
const item={package_id:'fixture',candidate_id:'only',frames:16000,proposed_samples:[1600,3200],
  human_usage:null,human_overlap:null,suggested_usage:'filler',suggested_sound_identity:'e'};

test('machine hints do not preconfirm listening, overlap or range',()=>{
  const state=s.reviewInitial(item);
  assert.equal(state.usage,'filler');assert.equal(state.overlap,'uncertain');
  assert.equal(s.reviewAnswered(state),false);assert.deepEqual(s.reviewUpdates([item],{}),[]);
});
test('prior human opinion keeps unknown sound unknown and is not signed again',()=>{
  const prior={...item,existing_review:{verdict:'accept',listened:true,sound_identity:'',
    original_human_usage:'filler',original_human_overlap:'no',boundary_samples:[1280,3520],reviewer:'prior'}};
  const state=s.reviewInitial(prior);
  assert.equal(s.reviewAnswered(state),true);assert.equal(state.sound_identity,'');
  assert.deepEqual(state.selected_samples,[1280,3520]);assert.deepEqual(s.reviewUpdates([prior],{}),[]);
});
test('boundary or classification edits invalidate old confirmation',()=>{
  const accepted=s.reviewConfirm(s.reviewInitial(item),item,'accept',1,true);
  const edited=s.reviewEdit(accepted,{selected_samples:[1280,3520]},2);
  assert.equal(edited.listened,false);assert.equal(edited._reviewed_here,false);
  assert.equal(s.reviewAnswered(edited),false);
  assert.deepEqual(s.reviewUpdates([item],{[s.reviewKey(item)]:edited}),[]);
});
test('microadjusted confirmation sends exact new samples',()=>{
  const edited=s.reviewEdit(s.reviewInitial(item),{selected_samples:[1280,3520]},1);
  const accepted=s.reviewConfirm(edited,item,'accept',2,true);
  const rows=s.reviewUpdates([item],{[s.reviewKey(item)]:accepted});
  assert.equal(rows.length,1);assert.deepEqual(rows[0].selected_samples,[1280,3520]);
  assert.equal(rows[0].overlap,'no');assert.deepEqual(item.proposed_samples,[1600,3200]);
});
test('unresolved proposals never silently accept the publisher utterance',()=>{
  const missing={...item,proposed_samples:null,preview_samples:[0,16000]},state=s.reviewInitial(missing);
  assert.equal(state.selected_samples,null);
  assert.throws(()=>s.reviewConfirm(state,missing,'accept',1),/尚未定位/);
  const answer=s.reviewConfirm(state,missing,'uncertain',2);
  assert.equal(s.reviewUpdates([missing],{[s.reviewKey(missing)]:answer})[0].selected_samples,null);
});
test('partial batches serialize only newly confirmed items',()=>{
  const second={...item,candidate_id:'second'},third={...item,candidate_id:'third'};
  const local={[s.reviewKey(item)]:s.reviewConfirm(s.reviewInitial(item),item,'accept',1)};
  local[s.reviewKey(second)]=s.reviewEdit(s.reviewInitial(second),{notes:'unsent'},2);
  assert.deepEqual(s.reviewUpdates([item,second,third],local).map(r=>r.candidate_id),['only']);
});
test('server saved opinions restore selections and can be corrected',()=>{
  const saved={[s.reviewKey(item)]:{verdict:'accept',listened:true,selected_samples:[1280,3520],
    sound_identity:'',reviewed_usage:'semantic',reviewed_overlap:'yes'}};
  const state=s.reviewState(item,{},saved);
  assert.equal(state.usage,'semantic');assert.equal(state.overlap,'yes');
  assert.equal(state.sound_identity,'');assert.deepEqual(state.selected_samples,[1280,3520]);
  assert.deepEqual(s.reviewUpdates([item],{},saved),[]);
});
test('invalid sample ranges cannot be confirmed',()=>{
  for(const range of [[0,16001],[-1,3200],[3200,1600],[1.5,3200],[true,3200]]){
    assert.equal(s.reviewValidRange(range,item.frames),false);
    assert.throws(()=>s.reviewConfirm({...s.reviewInitial(item),selected_samples:range},item,'accept',1));
  }
});
test('new tail suggestion never overrides a saved human selection',()=>{
  const extended={...item,proposed_samples:[1600,4800],original_proposed_samples:[1600,3200]};
  const prior={[s.reviewKey(item)]:{selected_samples:[1600,3520],verdict:'accept',listened:true,sound_identity:''}};
  assert.deepEqual(s.reviewState(extended,{},prior).selected_samples,[1600,3520]);
  assert.equal(s.reviewState(extended,{},prior).sound_identity,'');
  assert.deepEqual(s.reviewUpdates([extended],{},prior),[]);
});
test('old draft ranges and confirmation survive migration exactly',()=>{
  const old={reviewer:'TEST',entries:{[s.reviewKey(item)]:s.reviewConfirm(s.reviewEdit(s.reviewInitial(item),{selected_samples:[1600,3520]},1),item,'accept',2)},index:4,revision:2};
  const bytes=JSON.stringify(old),migrated=s.reviewRestoreDraft(null,bytes);
  const extended={...item,proposed_samples:[1600,4800]};
  assert.deepEqual(migrated,old);
  assert.deepEqual(s.reviewState(extended,migrated.entries,{}).selected_samples,[1600,3520]);
  assert.deepEqual(s.reviewUpdates([extended],migrated.entries,{})[0].selected_samples,[1600,3520]);
  migrated.entries[s.reviewKey(item)].selected_samples[1]=3600;
  assert.equal(old.entries[s.reviewKey(item)].selected_samples[1],3520);
  assert.equal(JSON.parse(bytes).entries[s.reviewKey(item)].selected_samples[1],3520);
});
test('new version draft takes priority over old version draft',()=>{
  const current={reviewer:'NEW',entries:{},index:5,revision:3};
  assert.deepEqual(s.reviewRestoreDraft(JSON.stringify(current),JSON.stringify({reviewer:'OLD'})),current);
});
test('fresh extended suggestions remain unanswered',()=>{
  const extended={...item,proposed_samples:[1600,4800]};
  const state=s.reviewInitial(extended);
  assert.deepEqual(state.selected_samples,[1600,4800]);assert.equal(state.listened,false);
  assert.equal(s.reviewAnswered(state),false);assert.deepEqual(s.reviewUpdates([extended],{}),[]);
});
test('mixed-language status starts unknown and only explicit shortcut confirms it',()=>{
  const mixed={...item,requires_mixed_confirmation:true};
  const initial=s.reviewInitial(mixed);
  assert.equal(initial.language_mix,'uncertain');
  const plain=s.reviewConfirm(initial,mixed,'accept',1);
  assert.equal(plain.language_mix,'uncertain');
  const explicit=s.reviewConfirm(initial,mixed,'accept',2,true);
  assert.equal(explicit.language_mix,'yes');
  const row=s.reviewUpdates([mixed],{[s.reviewKey(mixed)]:explicit})[0];
  assert.equal(row.language_mix,'yes');assert.equal(row.overlap,'no');
  assert.equal(s.reviewInitial(mixed,{verdict:'accept',listened:true,reviewed_language_mix:'no'}).language_mix,'no');
  assert.equal(s.reviewConfirm({...initial,language_mix:'no'},mixed,'accept',3,true).language_mix,'no');
});

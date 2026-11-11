'use strict';
function reviewKey(item){return item.package_id+'/'+item.candidate_id;}
function reviewRestoreDraft(currentText,previousText){
  return currentText?JSON.parse(currentText):previousText?JSON.parse(previousText):{reviewer:'',entries:{},index:null,revision:0};
}
function reviewValidRange(range,frames){return Array.isArray(range)&&range.length===2&&range.every(Number.isInteger)&&0<=range[0]&&range[0]<range[1]&&range[1]<=frames;}
function reviewInitial(item,saved){
  const prior=saved||item.existing_review;
  const state={usage:item.human_usage||item.suggested_usage||'uncertain',overlap:item.human_overlap||'uncertain',
    sound_identity:item.suggested_sound_identity||'',selected_samples:item.proposed_samples?item.proposed_samples.slice():null,
    notes:'',verdict:'',listened:false,language_mix:'uncertain',_reviewed_here:false,_rev:0};
  if(prior){
    state.usage=prior.reviewed_usage||prior.original_human_usage||state.usage;
    state.overlap=prior.reviewed_overlap||prior.original_human_overlap||state.overlap;
    state.sound_identity=prior.sound_identity||'';
    state.selected_samples=(prior.selected_samples||prior.boundary_samples||prior.machine_proposed_samples||item.proposed_samples)?.slice()||null;
    state.notes=prior.notes||'';state.verdict=prior.verdict;state.listened=Boolean(prior.listened);
    state._prior_reviewer=prior.reviewer||'';
    state.language_mix=prior.reviewed_language_mix||'uncertain';
  }
  return state;
}
function reviewState(item,entries,saved){return {...reviewInitial(item,saved?.[reviewKey(item)]),...(entries[reviewKey(item)]||{})};}
function reviewAnswered(state){return Boolean(state.listened&&state.verdict);}
function reviewProblem(state){return state.verdict==='adjust'||state.verdict==='uncertain'||state.usage==='uncertain'||state.overlap==='uncertain';}
function reviewEdit(state,patch,revision){return {...state,...patch,verdict:'',listened:false,_reviewed_here:false,_rev:revision};}
function reviewConfirm(state,item,verdict,revision,noOverlap=false){
  if(verdict==='accept'&&!reviewValidRange(state.selected_samples,item.frames))throw new Error('本条尚未定位，请先选择范围，或标为需要调整／不确定。');
  return {...state,overlap:noOverlap?'no':state.overlap,
    language_mix:noOverlap&&item.requires_mixed_confirmation&&state.language_mix!=='no'?'yes':state.language_mix,
    verdict,listened:true,_reviewed_here:true,_rev:revision};
}
function reviewUpdates(items,entries,saved){
  return items.flatMap(item=>{
    const local=entries[reviewKey(item)];if(!local?._reviewed_here||!local.listened||!local.verdict)return [];
    const s=reviewState(item,entries,saved);
    if(s.verdict==='accept'&&!reviewValidRange(s.selected_samples,item.frames))throw new Error('有已确认条目的范围不合法，请检查。');
    return [{package_id:item.package_id,candidate_id:item.candidate_id,usage:s.usage,overlap:s.overlap,
      sound_identity:s.sound_identity||'',verdict:s.verdict,listened:true,notes:s.notes||'',
      selected_samples:s.selected_samples?s.selected_samples.slice():null,
      ...(item.requires_mixed_confirmation?{language_mix:s.language_mix}: {})}];
  });
}
if(typeof module!=='undefined')module.exports={reviewKey,reviewRestoreDraft,reviewValidRange,reviewInitial,reviewState,reviewAnswered,reviewProblem,reviewEdit,reviewConfirm,reviewUpdates};

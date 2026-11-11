'use strict';
function meetingInitial(segment, saved) {
  return saved ? structuredClone(saved) : {id: segment.id, coverage: 'unreviewed', listened: false,
    annotations: structuredClone(segment.annotations), note: ''};
}
function meetingEdit(state, annotations) {
  return {...state, annotations: structuredClone(annotations), coverage: 'unreviewed', listened: false};
}
function meetingValidate(state, segment) {
  let end = segment.start;
  const ids = new Set();
  for (const item of [...state.annotations].sort((a,b) => a.start-b.start)) {
    if (!Number.isInteger(item.start) || !Number.isInteger(item.end) || item.start < end ||
        item.end <= item.start || item.end > segment.end || ids.has(item.id) ||
        !['weaken','keep','unknown'].includes(item.label)) throw Error('范围必须在本段内，且不能重叠。');
    ids.add(item.id); end=item.end;
  }
  return true;
}
function meetingConfirm(state, segment, coverage, listened) {
  if (!listened) throw Error('请先听音，并勾选已核对。');
  if (!['partial','complete'].includes(coverage)) throw Error('检查范围不正确。');
  meetingValidate(state, segment);
  return {...state, coverage, listened: true};
}
if (typeof module !== 'undefined') module.exports={meetingInitial,meetingEdit,meetingValidate,meetingConfirm};
